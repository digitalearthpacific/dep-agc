"""Process annual Pacific tiles and deliver them to S3."""

import json
from math import isnan

from dep_tools.loaders import OdcLoader
from dep_tools.stac_utils import set_stac_properties
from odc.geo.geobox import GeoBox
import rasterio
from shapely import orient_polygons
from shapely.geometry import box, mapping

from src.utils import (
    GEOMAD_BANDS, GEOMAD_COLLECTION, NDVI_CUTOFF, STATUS_ASSUMED_ZERO, STATUS_NODATA,
)


LEGACY_PREFIX = f'https://dep-public-data.s3.us-west-2.amazonaws.com/{GEOMAD_COLLECTION}/0-3-3/'
UNITS = {'carbon': 't C/ha', 'status': '1'}
STATUS = {0: 'excluded water', 1: 'unavailable inputs', 4: 'modelled (including genuine zero)',
          5: 'unknown classification', STATUS_ASSUMED_ZERO: 'NDVI-assumed zero'}
CLASSIFICATION_SCHEMA = 'https://stac-extensions.github.io/classification/v1.0.0/schema.json'


def processing_metadata(geomad_version):
    return {
        'facility': 'Digital Earth Pacific',
        'lineage': (
            'Aboveground carbon density from vegetation height, predicted by a deep learning model from the '
            f'red, green and blue bands of the DEP Sentinel-2 annual GeoMAD ({GEOMAD_COLLECTION} {geomad_version}) '
            'and converted with the height-to-carbon equation of Asner et al. (2016). Estimates are limited to '
            f'ESA WorldCover 2021 land classes, and land with NDVI below {NDVI_CUTOFF:g} is assigned zero. '
            'Pixels outside WorldCover coverage are NoData.'
        ),
    }


def load_geomad(sources, target):
    """Load one annual mosaic and locate sources with non-zero reflectance offsets."""
    reflectance_dtype = 'uint16'
    offsets = []
    for item in sources:
        band = item.assets['red'].extra_fields['raster:bands'][0]
        # Preserve historical fractional values without doubling ordinary reflectance storage.
        if band['data_type'] == 'float32':
            reflectance_dtype = 'float32'
        if band['offset']:
            grid = GeoBox.from_bbox(tuple(item.properties['proj:bbox']), crs=target.crs,
                                    resolution=target.resolution, tight=True)
            offsets.append((target.overlap_roi(grid), band['offset']))

    # ODC remaps native NoData to zero. AGC requires positive observation counts,
    # so missing and zero observations are equivalent.
    loader = OdcLoader(bands=GEOMAD_BANDS, dtype={'*': reflectance_dtype, 'count': 'uint16'},
                       nodata=0, groupby='solar_day', resampling='nearest', fail_on_error=True)
    return loader.load(sources, target), offsets


def run_tile(plan, year, *, searcher, worldcover, processor, writer, stac_creator, stac_writer,
             model_uri, model_sha256, geomad_source):
    """Load imagery, run the processor, and deliver one tile for a validated year."""
    tile = plan['tile']
    tile_index = tuple(map(int, plan['tile_id'].split('_')))
    target = plan['buffered_tile']
    # Find this year's GeoMAD imagery for the tile and the area around it.
    items = searcher.search(target)
    sources = tile_sources(plan, year, items, geomad_source)
    # Read the remote rasters without looking for extra files beside them.
    with rasterio.Env(GDAL_PAM_ENABLED='NO', PROJ_NETWORK='OFF', GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                      GDAL_HTTP_CONNECTTIMEOUT='10', GDAL_HTTP_TIMEOUT='60', GDAL_HTTP_MULTIRANGE='NO'):
        cover = worldcover()
        geomad, offsets = load_geomad(sources, target)
        # Use GeoMAD and WorldCover to estimate height and produce carbon and status.
        data = processor(geomad, cover, tile, target, offsets=offsets)
        if set(data.data_vars) != set(UNITS):
            raise ValueError('Expected carbon and status tile layers')
        for name, dtype in (('carbon', 'float32'), ('status', 'uint8')):
            layer = data[name]
            nodata = layer.odc.nodata
            valid_nodata = (nodata is not None and isnan(nodata)) if name == 'carbon' else nodata == STATUS_NODATA
            if (layer.dims != tile.dimensions or layer.odc.geobox != tile
                    or layer.dtype != dtype or not valid_nodata):
                raise ValueError(f'Invalid tile grid or encoding for {name}')
        # Upload both rasters before publishing the STAC Item that links to them.
        if len(writer.write(data, tile_index)) != len(UNITS):
            raise ValueError('Expected one COG for each tile raster')
        item = create_tile_item(data, plan, year, sources, tile_index, stac_creator, model_uri, model_sha256)
        return stac_writer.write(item, tile_index)


def tile_sources(plan, year, items, geomad_source):
    """Require the requested core while allowing gaps in neighbouring coverage."""
    context = box(*plan['buffered_tile'].boundingbox.bbox)
    selected = [item for item in items if context.intersection(box(*item.properties['proj:bbox'])).area > 0]
    core = f'{GEOMAD_COLLECTION}_{plan["tile_id"]}_{year:04d}'
    if not any(item.id == core and item.assets['red'].href.startswith(geomad_source.asset_prefix)
               for item in selected):
        raise ValueError(f'Missing requested GeoMAD core: {core}')
    return selected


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
    if any(source.assets['red'].href.startswith(LEGACY_PREFIX) for source in source_items):
        item.properties['processing:lineage'] += ' Neighbouring context includes dep_s2_geomad 0.3.3.'
    for name, asset in item.assets.items():
        for band in asset.extra_fields.get('raster:bands', []):
            band['unit'] = UNITS[name]
    item.assets['status'].extra_fields['classification:classes'] = [
        {'value': value, 'description': description} for value, description in STATUS.items()
    ]
    item.stac_extensions.append(CLASSIFICATION_SCHEMA)
    json.dumps(item.to_dict(), allow_nan=False)
    item.validate()
    return item
