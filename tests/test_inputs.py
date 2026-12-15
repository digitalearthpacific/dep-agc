"""GeoMAD loading and WorldCover alignment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from affine import Affine
from dep_tools.grids import PACIFIC_GRID_10
import numpy as np
from odc.geo.geobox import GeoBox
import pystac
import rasterio
from shapely.geometry import mapping

from src.task import load_geomad
from src.utils import align_worldcover, prepare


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

    def geomad_fixture(self, target, cell=(75, 25), *, values, count_nodata=9999):
        # Write only the part of this native cell that intersects the test window.
        tile = PACIFIC_GRID_10[cell]
        grid = tile[tile.overlap_roi(target)]
        footprint = grid.extent.to_crs('EPSG:4326').geom
        item = pystac.Item(
            f'dep_s2_geomad_{cell[0]:03d}_{cell[1]:03d}_2024', mapping(footprint), list(footprint.bounds), None,
            collection='dep_s2_geomad',
            stac_extensions=['https://stac-extensions.github.io/projection/v2.0.0/schema.json',
                             'https://stac-extensions.github.io/raster/v1.1.0/schema.json'],
            properties={'start_datetime': '2024-01-01T00:00:00Z', 'end_datetime': '2024-12-31T23:59:59Z',
                        'proj:code': 'EPSG:3832', 'proj:shape': list(grid.shape),
                        'proj:transform': list(grid.transform), 'proj:bbox': list(grid.boundingbox.bbox)},
        )
        for name, value in zip(('red', 'green', 'blue', 'nir', 'count'), values, strict=True):
            band = dict(data_type='uint16', scale=1 if name == 'count' else .0001, offset=0,
                        nodata=count_nodata if name == 'count' else 0)
            file = self.enterContext(rasterio.MemoryFile(filename=f'{item.id}_{name}.tif'))
            with file.open(driver='GTiff', crs=str(grid.crs), transform=grid.transform,
                           width=grid.width, height=grid.height, count=1, dtype='uint16',
                           nodata=band['nodata']) as dst:
                dst.scales, dst.offsets = (band['scale'],), (band['offset'],)
                dst.write(np.full(tuple(grid.shape), value, dtype='uint16'), 1)
            item.add_asset(name, pystac.Asset(file.name, media_type=pystac.MediaType.COG,
                                              roles=['data'], extra_fields={'raster:bands': [band]}))
        return item

    def test_standard_and_beta_preparation(self):
        target = PACIFIC_GRID_10[75, 25][:2, :3]
        for fill, count in ((9999, 1), (65535, 9999)):
            with self.subTest(native_nodata=fill):
                src = self.geomad_fixture(target, count_nodata=fill, values=(
                    [100, 100, 0], [9, 100, 100], [2600, 100, 100], [300, 300, 100], [count, fill, 1]))
                with load_geomad([src], target) as geomad:
                    self.assertEqual(geomad.red.dtype, np.uint16)
                    np.testing.assert_array_equal(geomad['count'].values[0, 0], [count, 0, 1])
                    arrays, rgb = prepare(geomad, target)
                np.testing.assert_array_equal(rgb[:, 0], [[10, 0, 0], [1, 0, 0], [255, 0, 0]])
                np.testing.assert_array_equal(arrays['rgb_valid'][0], [True, False, False])
                np.testing.assert_array_equal(arrays['ndvi_valid'][0], [True, True, False])
                np.testing.assert_array_equal(arrays['ndvi'][0], [.5, .5, -9999])

    def test_mixed_counts_preserve_source_valid_values_and_uncovered_buffer(self):
        target = PACIFIC_GRID_10[75, 25].pad(4)[:6, :8]
        core = self.geomad_fixture(target, count_nodata=0, values=(100, 100, 100, 300, [0, 1, 9999, 65535]))
        west = self.geomad_fixture(target, (74, 25), values=(100, 100, 100, 300, [0, 1, 9999, 65535]))
        for items in ([core], [core, west], [west, core]):
            mixed = len(items) == 2
            with load_geomad(items, target) as geomad:
                count = geomad['count']
                self.assertEqual(count.rio.nodata, 0)
                self.assertEqual(count.dtype, np.uint16)
                self.assertFalse(count.values[0, :4].any())
                left = [0, 1, 0, 65535] if mixed else [0] * 4
                np.testing.assert_array_equal(count.values[0, 4], left + [0, 1, 9999, 65535])
                arrays, rgb = prepare(geomad, target)
                np.testing.assert_array_equal(arrays['rgb_valid'][4], [0, mixed, 0, mixed, 0, 1, 1, 1])
                self.assertFalse(rgb[:, :4].any())
                self.assertFalse(arrays['ndvi_valid'][:4].any())

    def test_unreadable_geomad_asset_fails_loading(self):
        target = PACIFIC_GRID_10[75, 25][:2, :3]
        src = self.geomad_fixture(target, values=(100, 100, 100, 300, 1))
        broken = self.enterContext(rasterio.MemoryFile(b'invalid TIFF', filename='count.tif'))
        src.assets['count'].href = broken.name
        with self.assertRaises(rasterio.errors.RasterioIOError):
            load_geomad([src], target)
