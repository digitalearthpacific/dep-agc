"""Native-grid accounting and safe updates to dashboard country totals."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from affine import Affine
import numpy as np
from odc.geo.geobox import GeoBox
from pystac import Asset, Item
from pystac.extensions.projection import ProjectionExtension
from pystac_client.exceptions import APIError
import rasterio
from shapely.geometry import box

from src.country_summary import catalogue_tiles, main, metrics, physical_area, pixel_areas, summarize_tile, update_totals

STAC_URL = 'https://stac.example.test'
COLLECTION = 'dep_s2_agc'


def source_item(year, release='0-1-3'):
    item_id = f'{COLLECTION}_063_021_{year}'
    prefix = f'https://example.test/{COLLECTION}/{release}/063/021/{year}/{item_id}'
    return Item(item_id, None, None, datetime(int(year), 1, 1, tzinfo=timezone.utc),
                {'processing:version': release}, collection=COLLECTION,
                assets={name: Asset(f'{prefix}_{name}.tif') for name in ('carbon', 'status')})


def mock_api(*pages, available=True):
    collection_url = f'{STAC_URL}/collections/{COLLECTION}'
    search_url = f'{STAC_URL}/search'
    documents = {
        STAC_URL: {
            'id': 'fixture', 'type': 'Catalog', 'stac_version': '1.0.0', 'description': 'Test STAC API',
            'conformsTo': [f'https://api.stacspec.org/v1.0.0/{name}' for name in ('collections', 'item-search')],
            'links': [{'rel': 'data', 'href': f'{STAC_URL}/collections'},
                      {'rel': 'search', 'href': search_url, 'type': 'application/geo+json', 'method': 'POST'}],
        },
        collection_url: {
            'id': COLLECTION, 'type': 'Collection', 'stac_version': '1.0.0', 'description': 'AGC',
            'license': 'CC-BY-4.0', 'links': [],
            'extent': {'spatial': {'bbox': [[-180, -90, 180, 90]]},
                       'temporal': {'interval': [[None, None]]}},
        },
    }
    for number, items in enumerate(pages, 1):
        href = search_url if number == 1 else f'{search_url}?page={number}'
        links = [{'rel': 'next', 'href': f'{search_url}?page={number + 1}'}] if number < len(pages) else []
        documents[href] = {'type': 'FeatureCollection', 'features': [item.to_dict() for item in items], 'links': links}

    def request(href, **kwargs):
        if href == collection_url and not available:
            error = APIError('Collection not found')
            error.status_code = 404
            raise error
        return json.dumps(documents[href])

    return patch('pystac_client.stac_api_io.StacApiIO.request', side_effect=request)


class CountrySummaryTests(unittest.TestCase):
    def test_native_areas_include_slivers_and_respect_holes(self):
        left, top = 3_000_000, -2_000_000
        affine = Affine(10, 0, left, 0, -10, top)
        tile = GeoBox((2, 2), affine, 'EPSG:3832')
        outline = box(left + 1, top - 20, left + 2, top).union(
            box(left + 11, top - 20, left + 19, top).difference(box(left + 13, top - 8, left + 18, top - 2)),
        )
        areas = pixel_areas(outline, tile)
        expected = np.array([
            [physical_area(outline.intersection(box(left + 10*c, top - 10*(r + 1),
                                                    left + 10*(c + 1), top - 10*r)))
             for c in range(2)] for r in range(2)
        ])
        np.testing.assert_allclose(areas, expected, atol=1e-12, rtol=0)
        self.assertLess(physical_area(box(left, top - 10, left + 10, top)), 0.01)

    def test_status_carbon_mask_and_native_alignment(self):
        affine = Affine(10, 0, 3_000_000, 0, -10, -2_000_000)
        tile = GeoBox((2, 4), affine, 'EPSG:3832')
        outline = box(affine.c + 5, affine.f - 20, affine.c + 40, affine.f)
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / f'{name}.tif' for name in ('carbon', 'status')]
            for path, values, nodata in (
                (paths[0], np.array([[10, 0, 30, 40], [50, 0, np.nan, 80]], 'float32'), np.nan),
                (paths[1], np.array([[4, 7, 0, 1], [5, 4, 4, 255]], 'uint8'), 255),
            ):
                with rasterio.open(path, 'w', driver='GTiff', crs='EPSG:3832', transform=affine,
                                   height=2, width=4, count=1, dtype=values.dtype, nodata=nodata) as dst:
                    dst.write(values, 1)
            item = source_item('2024')
            for name, path in zip(item.assets, paths):
                item.assets[name].href = str(path)
            ProjectionExtension.ext(item, add_if_missing=True).apply(
                code=str(tile.crs), shape=list(tile.shape), transform=list(tile.transform),
            )
            sources = {'2024': item}
            with patch('src.country_summary.PACIFIC_GRID_10') as grid:
                grid.tile_geobox.return_value = tile
                area, stock = summarize_tile((63, 21), sources, outline)['2024']
                positive = physical_area(box(affine.c + 5, affine.f - 10, affine.c + 10, affine.f))
                zeros = physical_area(box(affine.c + 10, affine.f - 20, affine.c + 20, affine.f))
                self.assertAlmostEqual(area, positive + zeros, places=10)
                self.assertAlmostEqual(stock, positive * 10, places=10)
                summary = metrics(physical_area(outline), area, stock)
                self.assertAlmostEqual(summary['mean_carbon_density_tC_ha'], stock / area)
                self.assertAlmostEqual(summary['coverage_percent'], 100 * area / physical_area(outline))
                self.assertEqual(summary['estimated_carbon_stock_tC'], stock)
                with rasterio.open(paths[1], 'r+') as dst:
                    dst.transform = affine * Affine.translation(1, 0)
                with self.assertRaisesRegex(ValueError, 'native AGC grid'):
                    summarize_tile((63, 21), sources, outline)
                with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(paths[1], 'r+') as dst:
                    dst.transform = affine
                    dst.write_mask(np.array([[0, 255, 255, 255], [255, 255, 255, 255]], np.uint8))
                with self.assertRaisesRegex(ValueError, 'TIFF mask'):
                    summarize_tile((63, 21), sources, outline)

    def test_stac_discovery_uses_manifest_ids_and_follows_pagination(self):
        with TemporaryDirectory() as temp:
            tasks = Path(temp) / 'tasks.json'
            tasks.write_text(json.dumps([{'tile-id': '063_021', 'year': year} for year in ('2022', '2024')]),
                             encoding='utf-8')
            older, newer = source_item('2022'), source_item('2024')
            with mock_api([newer], [older]) as request:
                tiles = catalogue_tiles(STAC_URL, tasks, '0-1-3')
            search, next_page = request.call_args_list[-2:]
            self.assertEqual(tuple(search.kwargs['parameters']['collections']), (COLLECTION,))
            self.assertEqual(tuple(search.kwargs['parameters']['ids']), (older.id, newer.id))
            self.assertEqual(next_page.args[0], f'{STAC_URL}/search?page=2')
            self.assertEqual({year: item.id for year, item in tiles[63, 21].items()},
                             {'2022': older.id, '2024': newer.id})
            self.assertEqual(tiles[63, 21]['2022'].properties['processing:version'], '0-1-3')

    def test_stac_discovery_failures_leave_existing_file_untouched(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'country_totals.json'
            original = b'{"TON":{"2024":{"0-1-3":{"total_area_ha":123}}}}\n'
            output.write_bytes(original)
            tasks = Path(temp) / 'tasks.json'
            tasks.write_text('[{"tile-id":"063_021","year":"2024"}]', encoding='utf-8')
            expected = source_item('2024')
            missing_status = source_item('2024')
            del missing_status.assets['status']
            for message, api in (
                ('STAC collection dep_s2_agc is unavailable', mock_api(available=False)),
                (f'Missing 1 expected STAC Items: {expected.id}', mock_api([])),
                (f'Duplicate STAC Item: {expected.id}', mock_api([expected], [expected])),
                (f'Missing or unexpected status asset for {expected.id}', mock_api([missing_status])),
                (f'Missing or unexpected carbon asset for {expected.id}', mock_api([source_item('2024', '0-1-2')])),
            ):
                with self.subTest(message=message), api:
                    with self.assertRaisesRegex(ValueError, message):
                        main('FJI', '0-1-3', STAC_URL, tasks, output)
                    self.assertEqual(output.read_bytes(), original)

    def test_zero_carbon_and_no_assessed_area(self):
        for area, coverage, carbon in ((5, 50, 0), (0, 0, None)):
            with self.subTest(assessed_area=area):
                self.assertEqual(metrics(10, area, 0), {
                    'total_area_ha': 10,
                    'assessed_area_ha': area,
                    'coverage_percent': coverage,
                    'mean_carbon_density_tC_ha': carbon,
                    'estimated_carbon_stock_tC': carbon,
                })

    def test_invalid_totals_leave_existing_file_untouched(self):
        for values in ((0, 0, 0), (10, -1, 0), (10, 5, -1), (10, 0, np.nan), (10, 5, np.inf), (10, 11, 0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                metrics(*values)

        with TemporaryDirectory() as temp:
            output = Path(temp) / 'country_totals.json'
            update_totals(output, 'FJI', '0-1-3', {'2024': metrics(10, 5, 25)})
            original = output.read_bytes()
            invalid = metrics(10, 5, 25)
            invalid['mean_carbon_density_tC_ha'] = np.nan
            with self.assertRaises(ValueError):
                update_totals(output, 'FJI', '0-1-3', {'2024': invalid})
            self.assertEqual(output.read_bytes(), original)

    def test_update_preserves_other_countries_years_and_releases(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'country_totals.json'
            original = {'TON': {'2024': {'0-1-3': {'total_area_ha': 1}}},
                        'FJI': {'2021': {'0-1-3': {'total_area_ha': 2}},
                                '2024': {'0-1-2': {'total_area_ha': 3}}}}
            output.write_text(json.dumps(original), encoding='utf-8')
            update_totals(output, 'FJI', '0-1-3', {'2024': metrics(10, 5, 25)})
            original['FJI']['2024']['0-1-3'] = metrics(10, 5, 25)
            self.assertEqual(json.loads(output.read_text(encoding='utf-8')), original)
