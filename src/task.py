"""Process annual Pacific tiles and deliver them to S3."""

import json
from math import isnan

from dep_tools.stac_utils import set_stac_properties
import rasterio
from shapely import orient_polygons
from shapely.geometry import box, mapping
from shapely.ops import unary_union

from src.utils import (
    GEOMAD_COLLECTION, NDVI_CUTOFF, STATUS_ASSUMED_ZERO, STATUS_NODATA, SUPPORTED_VERSION, check_geomad_sources,
)


UNITS = {'carbon': 't C/ha', 'status': '1'}
STATUS = {0: 'excluded water', 1: 'unavailable inputs', 4: 'modelled (including genuine zero)',
          5: 'unknown classification', STATUS_ASSUMED_ZERO: 'NDVI-assumed zero'}
CLASSIFICATION_SCHEMA = 'https://stac-extensions.github.io/classification/v1.0.0/schema.json'
# Static processing extension fields, written to every STAC Item as processing:<key>.
PROCESSING = {
    'facility': 'Digital Earth Pacific',
    'lineage': (
        'Aboveground carbon density from vegetation height, predicted by a deep learning model from the '
        f'red, green and blue bands of the DEP Sentinel-2 annual GeoMAD ({GEOMAD_COLLECTION} {SUPPORTED_VERSION}) '
        'and converted with the height-to-carbon equation of Asner et al. (2016). Estimates are limited to '
        f'ESA WorldCover 2021 land classes, and land with NDVI below {NDVI_CUTOFF:g} is assigned zero. '
        'Pixels outside WorldCover coverage are NoData.'
    ),
}


def run_tile(plan, year, *, searcher, loader, worldcover, processor, writer, stac_creator, stac_writer,
             model_uri, model_sha256):
    """Load imagery, run the processor, and deliver one tile for a validated year."""
    tile = plan['tile']
    tile_index = tuple(map(int, plan['tile_id'].split('_')))
    target = plan['buffered_tile']
    # Find this year's GeoMAD imagery for the tile and the area around it.
    items = searcher.search(target)
    sources = tile_sources(plan, year, items)
    # Read the remote rasters without looking for extra files beside them.
    with rasterio.Env(GDAL_PAM_ENABLED='NO', PROJ_NETWORK='OFF', GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                      GDAL_HTTP_CONNECTTIMEOUT='10', GDAL_HTTP_TIMEOUT='60', GDAL_HTTP_MULTIRANGE='NO'):
        check_geomad_sources(sources, year)
        cover = worldcover()
        geomad = loader.load(sources, target)
        # Use GeoMAD and WorldCover to estimate height and produce carbon and status.
        data = processor(geomad, cover, tile, target)
        if set(data.data_vars) != set(UNITS):
            raise ValueError('Expected carbon and status tile layers')
        for name, dtype in (('carbon', 'float32'), ('status', 'uint8')):
            layer = data[name]
            nodata = layer.odc.nodata
            valid_nodata = (nodata is not None and isnan(nodata)) if name == 'carbon' else nodata == STATUS_NODATA
            if (layer.dims != tile.dimensions or layer.odc.geobox != tile
                    or layer.dtype != dtype or not valid_nodata):
                raise ValueError(f'Invalid tile grid or encoding for {name}')
        data['visual'] = data.odc.to_rgba(bands=('carbon', 'carbon', 'carbon'), vmin=0, vmax=300)
        # Upload all rasters before publishing the STAC Item that links to them.
        if len(writer.write(data, tile_index)) != len(data.data_vars):
            raise ValueError('Expected one COG for each tile raster')
        item = create_tile_item(data, plan, year, sources, tile_index, stac_creator, model_uri, model_sha256)
        return stac_writer.write(item, tile_index)


def tile_sources(plan, year, items):
    """Keep GeoMAD context in search order and require coverage of the output tile."""
    if not items:
        raise ValueError(f'No annual GeoMAD Items for tile {plan["tile_id"]} in {year}')
    seen = set()
    context = box(*plan['buffered_tile'].boundingbox.bbox)
    selected = []
    for item in items:
        item_id = item.id
        if item.collection_id != GEOMAD_COLLECTION:
            raise ValueError(f'Unexpected GeoMAD collection for {item_id}')
        if item_id in seen:
            raise ValueError(f'Duplicate annual GeoMAD Item: {item_id}')
        seen.add(item_id)
        bounds = box(*item.properties['proj:bbox'])
        if context.intersection(bounds).area > 0:
            selected.append((item, bounds))
    # OdcLoader fills any uncovered buffer pixels with NoData.
    output = box(*plan['tile'].boundingbox.bbox)
    if output.difference(unary_union([bounds for _, bounds in selected])).area > 1:
        raise ValueError('Annual GeoMAD Items do not cover the full output tile')
    return [item for item, _ in selected]


def create_tile_item(data, plan, year, source_items, tile_index, stac_creator, model_uri, model_sha256):
    """Create and validate the annual STAC Item for the written COGs."""
    footprint = orient_polygons(plan['tile'].extent.to_crs('EPSG:4326', wrapdateline=True).geom)
    # Sets the annual start and end, and the mid-year datetime that catalogues sort and filter on.
    set_stac_properties(data, data, period=f'{year:04d}')
    data.attrs['stac_properties']['agc:model'] = {'href': model_uri, 'sha256': model_sha256}
    data.attrs['stac_geometry'] = mapping(footprint)
    # dep-tools writes the GeoMAD source Items beside the outputs as a source-items asset,
    # and keeps the bounding box narrow when the tile crosses 180° longitude.
    item = stac_creator.process(data, tile_index, source_items=source_items)
    for name, unit in UNITS.items():
        for band in item.assets[name].extra_fields.get('raster:bands', []):
            band['unit'] = unit
    item.assets['status'].extra_fields['classification:classes'] = [
        {'value': value, 'description': description} for value, description in STATUS.items()
    ]
    item.stac_extensions.append(CLASSIFICATION_SCHEMA)
    json.dumps(item.to_dict(), allow_nan=False)
    item.validate()
    return item
