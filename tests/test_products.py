"""Carbon calculations, raster masks, and height patch stitching."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from affine import Affine
import numpy as np
from odc.geo.geobox import GeoBox
from src.utils import (
    MODEL_BUFFER, STATUS_NODATA, infer_height, tile_products, validate_height,
)


CRS = 'EPSG:3832'
X, Y = 4200000, -1540000
GRID = Affine(10, 0, X, 0, -10, Y)


class ProductTests(unittest.TestCase):
    def test_carbon_formula_ndvi_cutoff_zeros_and_nodata(self):
        tile = GeoBox((1, 10), GRID, CRS)
        cutoff = np.float32(0.3)
        below = np.nextafter(cutoff, np.float32(-np.inf))
        above = np.nextafter(cutoff, np.float32(np.inf))
        cover = np.array([[10, 10, 80, 0, 10, 10, 10, 10, 10, 10]], np.uint8)
        processed = np.array([[True, True, True, True, True, False, True, True, True, True]])
        # Pixel 4 has invalid RGB. Pixel 9 has valid RGB but invalid NDVI.
        arrays = {'rgb_valid': np.array([[True, True, True, True, False, True, True, True, True, True]]),
                  'ndvi_valid': np.array([[True, True, True, True, True, True, True, True, True, False]]),
                  'ndvi': np.array([[.6, .2, .6, .6, .6, .6, below, cutoff, above, -9999]], np.float32)}
        height = np.full((1, 10), 10, np.float32)
        height[0, 7] = 0
        # Use distinct buffer values so a misplaced crop changes the results.
        arrays = {name: np.pad(values, MODEL_BUFFER, constant_values=False) for name, values in arrays.items()}
        height = np.pad(height, MODEL_BUFFER, constant_values=123)
        buffered = tile.pad(MODEL_BUFFER)
        validate_height(height, buffered, arrays['rgb_valid'])
        data = tile_products(tile, buffered, arrays, height, (cover, processed))
        self.assertEqual(set(data.data_vars), {'carbon', 'status'})
        self.assertEqual(data.odc.geobox, tile)
        self.assertEqual(data.status.dtype, np.uint8)
        self.assertEqual(data.status.odc.nodata, STATUS_NODATA)
        values = data.status.values
        np.testing.assert_array_equal(values != STATUS_NODATA, processed)
        np.testing.assert_array_equal(values[processed], [4, 7, 0, 5, 1, 7, 4, 4, 1])
        self.assertEqual(data.carbon.dtype, np.float32)
        self.assertTrue(np.isnan(data.carbon.odc.nodata))
        density = data.carbon.values[0]
        np.testing.assert_array_equal(~np.isnan(density), [1, 1, 0, 0, 0, 0, 1, 1, 1, 0])
        self.assertEqual(density[0], np.float32(3.744 * 10**1.391))
        np.testing.assert_array_equal(density[[1, 6, 7]], 0)
        self.assertEqual(density[8], density[0])

    def test_height_inference_skips_empty_patches_and_stitches_centres(self):
        import torch

        # A 128-pixel patch at stride 64 splits these axes at 96 and 160.
        rgb = np.full((3, 192, 320), 128, dtype=np.uint8)
        rgb[:, :, 192:] = 0
        rgb[:, 40, 65] = 0
        offsets = torch.arange(128, dtype=torch.float32)
        ramp = offsets[:, None] / 64 + offsets / 128
        patch_numbers = iter(range(6))

        def predict(normalized):
            expected = (torch.tensor([128 / 255] * 3) - torch.tensor([.485, .456, .406]))
            expected /= torch.tensor([.229, .224, .225])
            torch.testing.assert_close(normalized[0, :, 0, 0], expected)
            height = ramp + next(patch_numbers) / 4
            return torch.stack([torch.full_like(height, 99), height])[None]

        fabric = Mock(device=torch.device('cpu'), setup=lambda model: model,
                      setup_dataloaders=lambda batches: batches)
        model = Mock(side_effect=predict)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'training_config.cfg').write_text('[general]\nn_classes = 2\n[data]\ns = 128\n')
            with patch('lightning.Fabric', return_value=fabric), patch('torch.jit.load', return_value=model):
                height = infer_height(root, rgb)

            self.assertEqual(model.call_count, 6)
            y, x = np.ogrid[:192, :320]
            patch_row = (y >= 96).astype(int)
            patch_col = (x >= 96).astype(int) + (x >= 160)
            prediction = (3 * patch_row + patch_col) / 4 + (y - 64 * patch_row) / 64 + (x - 64 * patch_col) / 128
            expected = np.maximum(prediction * 60, 1) - 1
            expected[rgb[0] == 0] = 0
            self.assertEqual(height.dtype, np.float32)
            np.testing.assert_array_equal(height, expected)

            # Only the patch whose kept centre holds the needed pixel runs.
            model.reset_mock()
            patch_numbers = iter(range(1))
            needed = np.zeros(rgb.shape[1:], bool)
            needed[100, 100] = True
            with patch('lightning.Fabric', return_value=fabric), patch('torch.jit.load', return_value=model):
                height = infer_height(root, rgb, needed)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(height[100, 100], np.float32((36 / 64 + 36 / 128) * 60 - 1))
            kept = np.zeros_like(needed)
            kept[96:, 96:160] = True
            self.assertFalse(height[~kept].any())
