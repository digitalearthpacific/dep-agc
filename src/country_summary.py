"""Calculate dashboard country totals from a complete set of AGC tiles."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, isnan
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.parse import urlsplit

import boto3
import numpy as np
from dep_tools.grids import PACIFIC_EPSG, PACIFIC_GRID_10
from dep_tools.namers import GenericItemPath
from filelock import FileLock
from odc.geo.geobox import GeoBox, GeoboxTiles
from odc.stac import load
from pyproj import Transformer
from pystac_client import Client
from pystac_client.exceptions import APIError
from pystac_client.stac_api_io import StacApiIO
import rasterio
from rasterio.enums import MaskFlags
from rasterio.features import geometry_mask
import shapely
from shapely.geometry import Polygon
import typer

from src.print_tasks import country_tiles
from src.utils import STATUS_ASSUMED_ZERO, STATUS_NODATA, read_adm0

COLLECTION = 'dep_s2_agc'
ASSET_DTYPES = {'carbon': 'float32', 'status': 'uint8'}
CLASSIFIED = (4, STATUS_ASSUMED_ZERO)
BLOCK_SIZE = 512
# Same central meridian and easting as PDC Mercator, with equal-area northings.
TO_EQUAL_AREA = Transformer.from_crs(
    PACIFIC_EPSG, '+proj=cea +lat_ts=0 +lon_0=150 +datum=WGS84 +units=m', always_xy=True,
)


def polygons(geometry):
    """Keep polygonal parts, including any holes in the original boundary."""
    if geometry.geom_type == 'GeometryCollection':
        return shapely.union_all([polygons(part) for part in geometry.geoms])
    return geometry if geometry.geom_type in ('Polygon', 'MultiPolygon') else Polygon()


def physical_area(geometry):
    """Return WGS84 equal-area hectares, retaining native-grid edge segments."""
    dense = shapely.segmentize(geometry, max_segment_length=10)
    equal_area = shapely.transform(dense, TO_EQUAL_AREA.transform, interleaved=False)
    return shapely.area(equal_area) / 10_000


def pixel_areas(boundary, block):
    """Return in-boundary hectares per native pixel, including partial edge pixels."""
    window_box = shapely.box(*block.boundingbox.bbox)
    if not boundary.intersects(window_box):
        return None
    affine, shape = block.transform, tuple(block.shape)
    top_edges = affine.f + np.arange(shape[0] + 1) * affine.e
    _, northings = TO_EQUAL_AREA.transform(np.zeros_like(top_edges), top_edges)
    row_areas = np.broadcast_to((-np.diff(northings) * affine.a / 10_000)[:, None], shape)
    if boundary.covers(window_box):
        return row_areas

    clipped = polygons(boundary.intersection(window_box))
    if clipped.is_empty:
        return None
    inside = geometry_mask([clipped], shape, affine, invert=True)
    areas = np.where(inside, row_areas, 0.0)
    # Test every boundary pixel, including thin coastal slivers missed by its centre.
    edges = geometry_mask([clipped.boundary], shape, affine, all_touched=True, invert=True)
    rows, cols = np.nonzero(edges)
    left = affine.c + cols * affine.a
    pixels = shapely.box(left, top_edges[rows + 1], left + affine.a, top_edges[rows])
    areas[rows, cols] = physical_area(shapely.intersection(clipped, pixels))
    return areas


def catalogue_tiles(stac_url, tile_ids, year, release):
    namer = GenericItemPath(sensor='s2', dataset_id='agc', version=release, time=year)
    indexes = [tuple(map(int, tile_id.split('_'))) for tile_id in tile_ids]
    expected = {namer.basename(index): index for index in indexes}

    try:
        client = Client.open(stac_url, stac_io=StacApiIO(timeout=(10, 30), max_retries=0))
        collection = client.get_collection(COLLECTION)
    except APIError as exc:
        raise ValueError(f'Could not access STAC collection {COLLECTION} at {stac_url}: {exc}') from exc
    if collection is None or collection.id != COLLECTION:
        raise ValueError(f'STAC collection {COLLECTION} is unavailable at {stac_url}')

    tiles = {}
    for item in client.search(collections=[COLLECTION], ids=list(expected)).items():
        if item.collection_id != COLLECTION or item.id not in expected:
            raise ValueError(f'Unexpected STAC Item: {item.id} in collection {item.collection_id}')
        index = expected[item.id]
        if index in tiles:
            raise ValueError(f'Duplicate STAC Item: {item.id}')
        for name in ASSET_DTYPES:
            asset = item.assets.get(name)
            href = asset.get_absolute_href() if asset else None
            if not href or not urlsplit(href).path.endswith('/' + namer.path(index, name)):
                raise ValueError(f'Missing or unexpected {name} asset for {item.id} in release {release}')
        tiles[index] = item

    missing = [name for name, index in expected.items() if index not in tiles]
    if missing:
        raise ValueError(f'Missing {len(missing)} expected STAC Items: {", ".join(sorted(missing))}')
    return tiles


def sum_pairs(pairs):
    """Sum classified hectares and stock independently."""
    return tuple(map(fsum, zip(*pairs))) or (0.0, 0.0)


def check_tile_assets(tile, item):
    """Validate COG headers before ODC loads the rasters."""
    for name, dtype in ASSET_DTYPES.items():
        with rasterio.open(item.assets[name].get_absolute_href()) as raster:
            if GeoBox.from_rio(raster) != tile or raster.dtypes != (dtype,):
                raise ValueError(f'Raster does not match the native AGC grid and encoding: {raster.name}')
            nodata = raster.nodata
            valid_nodata = nodata is not None and (isnan(nodata) if name == 'carbon' else nodata == STATUS_NODATA)
            # ODC may ignore explicit masks. Only accept the published NoData-derived mask.
            if not valid_nodata or raster.mask_flag_enums[0] != [MaskFlags.nodata]:
                raise ValueError(f'Unexpected AGC NoData or TIFF mask: {raster.name}')


def summarize_tile(index, item, boundary):
    tile = PACIFIC_GRID_10.tile_geobox(index)
    tile_boundary = polygons(boundary.intersection(shapely.box(*tile.boundingbox.bbox)))
    shapely.prepare(tile_boundary)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_PAM_ENABLED='NO',
                      GDAL_HTTP_CONNECTTIMEOUT='10', GDAL_HTTP_TIMEOUT='60'):
        check_tile_assets(tile, item)
        if tile_boundary.is_empty:
            return 0.0, 0.0

        blocks = []
        grid = GeoboxTiles(tile, (BLOCK_SIZE, BLOCK_SIZE))
        chunks = dict.fromkeys(tile.dimensions, BLOCK_SIZE) | {'time': 1}
        stac_cfg = {COLLECTION: {'assets': {
            name: {'data_type': dtype, 'nodata': 'nan' if name == 'carbon' else STATUS_NODATA}
            for name, dtype in ASSET_DTYPES.items()
        }}}
        with load([item], bands=list(ASSET_DTYPES), geobox=tile, chunks=chunks, groupby='id',
                  resampling='nearest', use_overviews=False, fail_on_error=True, stac_cfg=stac_cfg) as data:
            carbon, status = data['carbon'].data, data['status'].data
            for block in np.ndindex(tuple(grid.shape)):
                areas = pixel_areas(tile_boundary, grid[block])
                if areas is None:
                    continue
                roi = grid.roi[block]
                # Tile workers already run in parallel. Compute just this chunk in the worker's GDAL environment.
                classes = status[0, *roi].compute(scheduler='synchronous')
                valid = np.isin(classes, CLASSIFIED) & (areas > 0)
                if not valid.any():
                    continue
                density = carbon[0, *roi].compute(scheduler='synchronous')
                valid &= np.isfinite(density)
                values, weights = density[valid], areas[valid]
                if np.any(values < 0):
                    raise ValueError(f'Negative classified carbon in {item.assets["carbon"].href}')
                blocks.append((weights.sum(dtype=np.float64), (weights * values).sum(dtype=np.float64)))
    return sum_pairs(blocks)


def metrics(polygon_area, assessed, stock):
    if not all(map(isfinite, (polygon_area, assessed, stock))):
        raise ValueError('Total area, assessed area and estimated carbon stock must be finite')
    if polygon_area <= 0 or assessed < 0 or stock < 0:
        raise ValueError('Expected positive total area and nonnegative assessed area and estimated carbon stock')
    if assessed > polygon_area and not isclose(assessed, polygon_area, rel_tol=1e-8):
        raise ValueError('Assessed area exceeds total area')
    assessed = min(assessed, polygon_area)
    return {
        'total_area_ha': polygon_area,
        'assessed_area_ha': assessed,
        'coverage_percent': min(100.0, 100 * assessed / polygon_area),
        'mean_carbon_density_tC_ha': stock / assessed if assessed else None,
        'estimated_carbon_stock_tC': stock if assessed else None,
    }


def summarize_country(country, tiles, workers):
    regions = read_adm0(country)
    geometry = regions.loc[regions['GID_0'] == country].to_crs(PACIFIC_EPSG).geometry
    outline = polygons(geometry.make_valid().union_all())
    if outline.is_empty or not outline.is_valid:
        raise ValueError(f'Invalid or empty ADM0 boundary for {country}')
    polygon_area = float(physical_area(outline))
    indexes, items = zip(*sorted(tiles.items()))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        totals = pool.map(partial(summarize_tile, boundary=outline), indexes, items)
        return metrics(polygon_area, *sum_pairs(totals))


def merged_totals(data, year, release, results):
    for country, summary in results.items():
        data.setdefault(country, {}).setdefault(year, {})[release] = summary
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def update_totals(path, year, release, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_name(f'.{path.name}.lock')), TemporaryDirectory(dir=path.parent) as directory:
        data = json.loads(path.read_bytes()) if path.exists() else {}
        temporary = Path(directory) / path.name
        temporary.write_bytes(merged_totals(data, year, release, results))
        temporary.replace(path)


def read_published_totals(client, bucket, key):
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except client.exceptions.NoSuchKey:
        return {}, {'IfNoneMatch': '*'}
    with response['Body'] as body:
        return json.load(body), {'IfMatch': response['ETag']}


def main(
    country: Annotated[str, typer.Option(help='Comma-separated GADM country codes or ALL')],
    year: Annotated[int, typer.Option(min=1, max=9999)],
    release: Annotated[str, typer.Option(help='Dashboard release key, such as 0-1-3')],
    stac_url: Annotated[str, typer.Option(help='AGC STAC API base URL')],
    output: Annotated[Path | None, typer.Option(help='Local JSON file (default: country_totals.json)')] = None,
    workers: Annotated[int, typer.Option(min=1, help='Number of concurrent tile readers')] = 4,
    manifest_sha256: Annotated[str | None, typer.Option(help='Expected hash of the country-to-tile mapping')] = None,
    output_bucket: Annotated[str | None, typer.Option(help='Publish the complete release to this S3 bucket')] = None,
) -> None:
    """Calculate annual AGC totals for one or more countries."""
    if not re.fullmatch(r'[A-Z]{3}(,[A-Z]{3})*', country.upper()):
        raise typer.BadParameter('Expected comma-separated country codes or ALL')
    if not re.fullmatch(r'[0-9]+(?:-[0-9]+){2}', release):
        raise typer.BadParameter('Expected a release key such as 0-1-3')
    if output_bucket is not None and (not output_bucket or output is not None):
        raise typer.BadParameter('Provide a bucket name with --output-bucket instead of --output')

    groups = country_tiles(year, country)
    if not groups or not all(groups.values()):
        raise ValueError('Expected GeoMAD tiles for every requested country')
    if manifest_sha256 is not None:
        encoded = json.dumps(groups, sort_keys=True, separators=(',', ':')).encode()
        if sha256(encoded).hexdigest() != manifest_sha256:
            raise ValueError('Country tile assignments do not match --manifest-sha256')

    if output_bucket:
        key = f'{COLLECTION}/dashboard_stats/{release}/country_totals.json'
        client = boto3.Session().client('s3')
        data, condition = read_published_totals(client, output_bucket, key)

    year_text = f'{year:04d}'
    results = {}
    for code, tile_ids in groups.items():
        tiles = catalogue_tiles(stac_url, tile_ids, year_text, release)
        results[code] = summarize_country(code, tiles, workers)

    if output_bucket:
        client.put_object(Bucket=output_bucket, Key=key, Body=merged_totals(data, year_text, release, results),
                          ContentType='application/json', **condition)
        typer.echo(f's3://{output_bucket}/{key}')
    else:
        output = output or Path('country_totals.json')
        update_totals(output, year_text, release, results)
        typer.echo(str(output))


if __name__ == '__main__':
    typer.run(main)
