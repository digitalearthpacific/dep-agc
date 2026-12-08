"""GeoMAD source validation and WorldCover alignment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from affine import Affine
from dep_tools.grids import PACIFIC_GRID_10
from dep_tools.loaders import OdcLoader
import numpy as np
from odc.geo.geobox import GeoBox
import pystac
import rasterio
from rasterio.windows import Window
from shapely.geometry import mapping

from src.utils import DEFAULT_GEOMAD_SOURCE, GEOMAD_SOURCES, GeoMADVersion, align_worldcover, check_geomad_sources, prepare


YEAR = 2024


def source_item(col, row, source):
    tile = PACIFIC_GRID_10.tile_geobox((col, row))
    key = f'dep_s2_geomad_{col:03d}_{row:03d}_{YEAR}'
    return dict(id=key, collection='dep_s2_geomad', properties={
        'start_datetime': f'{YEAR}-01-01T00:00:00Z', 'end_datetime': f'{YEAR}-12-31T23:59:59Z',
        'proj:epsg': 3832, 'proj:shape': [9600, 9600],
        'proj:transform': list(tile.transform)[:6], 'proj:bbox': list(tile.boundingbox.bbox),
    }, assets={band: dict(
        href=f'{source.asset_prefix}{col:03d}/{row:03d}/{YEAR:04d}/{key}_{band}.tif',
        **{'raster:bands': [dict(scale=1 if band == 'count' else .0001, offset=0,
                                 nodata=nodata, data_type='uint16')]},
    ) for band, nodata in source.nodata.items()})


def stac_item(fields):
    return pystac.Item.from_dict(fields | {'type': 'Feature', 'stac_version': '1.0.0', 'geometry': None, 'links': []})


class InputTests(unittest.TestCase):
    def test_worldcover_distinguishes_class_zero_missing_and_masked_pixels(self):
        affine = Affine(.001, 0, -172, 0, -.001, -13)
        tile = GeoBox((2, 3), affine, 'EPSG:4326')
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source.tif'
            with rasterio.open(source, 'w', driver='GTiff', crs=str(tile.crs), transform=affine,
                               width=2, height=2, count=1, dtype='uint8', nodata=0) as dst:
                dst.write(np.array([[0, 10], [80, 255]], np.uint8), 1)
            values, mask = align_worldcover(tile, tile.extent.geom, [source])
            np.testing.assert_array_equal(values, [[0, 10, 0], [80, 255, 0]])
            np.testing.assert_array_equal(mask, [[True, True, False], [True, True, False]])
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(source, 'r+') as dst:
                dst.write_mask(np.array([[255, 255], [0, 255]], np.uint8))
            values, mask = align_worldcover(tile, tile.extent.geom, [source])
            np.testing.assert_array_equal(values, [[0, 10, 0], [0, 255, 0]])
            np.testing.assert_array_equal(mask, [[True, True, False], [False, True, False]])

    def geomad_fixture(self, root, source=DEFAULT_GEOMAD_SOURCE):
        tile = PACIFIC_GRID_10.tile_geobox((75, 25))
        src = stac_item(source_item(75, 25, source))
        footprint = tile.extent.to_crs('EPSG:4326').geom
        src.geometry, src.bbox = mapping(footprint), list(footprint.bounds)
        src.stac_extensions = ['https://stac-extensions.github.io/projection/v1.1.0/schema.json',
                               'https://stac-extensions.github.io/raster/v1.1.0/schema.json']
        window = Window(tile.width - 2, 0, 2, 2)
        for band, nodata in source.nodata.items():
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
                root/f'{band}.tif', 'w', driver='GTiff', crs=str(tile.crs), transform=tile.transform,
                width=tile.width, height=tile.height, count=1, dtype='uint16', nodata=nodata,
                tiled=True, SPARSE_OK='YES',
            ) as dst:
                dst.write(np.array([[100, 200], [300, nodata]], np.uint16), 1, window=window)

        real_open = rasterio.open

        def open_fixture(path, *args, **kwargs):
            if isinstance(path, str) and path.startswith('https://'):
                band = Path(path).stem.rsplit('_', 1)[1]
                path = root/f'{band}.tif'
            return real_open(path, *args, **kwargs)

        return src, tile[:2, tile.width-2:tile.width], window, open_fixture

    def test_geomad_rejects_incompatible_metadata_and_explicit_tiff_masks(self):
        loader = OdcLoader(bands=['red'], groupby='solar_day', resampling='nearest', dtype='uint16', fail_on_error=True)
        root = Path(self.enterContext(TemporaryDirectory()))
        src, target, window, open_fixture = self.geomad_fixture(root)
        with patch('rasterio.open', side_effect=open_fixture):
            check_geomad_sources([src], YEAR)
            for key, value, error in (
                ('end_datetime', '2024-11-30T23:59:59Z', 'full 2024 annual interval'),
                ('proj:shape', [9600, 9601], 'grid metadata'),
            ):
                changed = src.clone()
                changed.properties[key] = value
                with self.subTest(metadata=key), self.assertRaisesRegex(ValueError, error):
                    check_geomad_sources([changed], YEAR)

            changed = src.clone()
            changed.assets['red'].href = changed.assets['red'].href.replace('/0-4-0/', '/0-5-0/')
            with self.subTest(metadata='asset version'), self.assertRaisesRegex(ValueError, 'asset year or version'):
                check_geomad_sources([changed], YEAR)

            changed = src.clone()
            changed.assets['red'].extra_fields['raster:bands'][0]['scale'] = .01
            with self.subTest(metadata='scale'), self.assertRaisesRegex(ValueError, 'scale, offset or NoData'):
                check_geomad_sources([changed], YEAR)

            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(root/'red.tif', 'r+') as dst:
                # An explicit mask invalidates the stored value 100 despite NoData being 0.
                dst.write_mask(np.array([[0, 255], [255, 255]], np.uint8), window=window)
            with loader.load([src], target) as geomad:
                np.testing.assert_array_equal(geomad.red.values[0], [[100, 200], [300, 0]])
            with self.assertRaisesRegex(ValueError, r'Unexpected GeoMAD TIFF grid, encoding or mask for .*/red'):
                check_geomad_sources([src], YEAR)

    def test_beta_count_nodata_is_masked_after_odc_loading(self):
        source = GEOMAD_SOURCES[GeoMADVersion.BETA]
        loader = OdcLoader(bands=list(source.nodata), groupby='solar_day', dtype='uint16')
        root = Path(self.enterContext(TemporaryDirectory()))
        src, target, window, open_fixture = self.geomad_fixture(root, source)
        with rasterio.open(root/'count.tif', 'r+') as dst:
            dst.write(np.array([[100, 65535], [9999, 65535]], np.uint16), 1, window=window)
        with patch('rasterio.open', side_effect=open_fixture):
            check_geomad_sources([src], YEAR, source)
            with loader.load([src], target) as geomad:
                self.assertEqual(geomad['count'].rio.nodata, 65535)
                np.testing.assert_array_equal(geomad['count'].values[0], [[100, 65535], [9999, 65535]])
                arrays, rgb = prepare(geomad, target, source)
            np.testing.assert_array_equal(arrays['rgb_valid'], [[True, False], [True, False]])
            self.assertTrue((rgb[:, 0, 1] == 0).all())
