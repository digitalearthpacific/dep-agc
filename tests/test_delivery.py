"""Annual CLI delivery with real raster writers and local stand-ins for providers."""

from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from botocore.exceptions import ClientError
from dep_tools.grids import PACIFIC_GRID_10
import numpy as np
from obstore.store import LocalStore
from odc.geo.xr import wrap_xr
import pystac
import rasterio
from rio_cogeo.cogeo import cog_validate
import rustac
from shapely.geometry import box, mapping, shape
from typer import Typer
from typer.testing import CliRunner
import xarray as xr

from src.run_task import main
from src.utils import GEOMAD_SOURCES, MODEL_BUFFER, STATUS_NODATA, GeoMADVersion


TILE = '075_025'
BUCKET = 'agc-fixture-output'
BUCKET_REGION = 'us-west-2'
HTTPS_PREFIX = f'https://{BUCKET}.s3.{BUCKET_REGION}.amazonaws.com/'
COLLECTION_ROOT = 'https://catalog.example.org/v1/collections'
MODEL_ZIP_NAME = 'dep-agc-model-24123113h21.zip'
MODEL_ZIP_URI = f'https://example.org/models/{MODEL_ZIP_NAME}'
SIGNED_MODEL_URIS = (
    f'{MODEL_ZIP_URI}?X-Amz-Credential=first&X-Amz-Security-Token=token-1&X-Amz-Signature=signature-1#download',
    f'{MODEL_ZIP_URI}?AWSAccessKeyId=second&Expires=60&Signature=signature-2',
)
MODEL_DATA = {'Delta1_model_traced.pth': b'model weights', 'training_config.cfg': b'training config'}
VERSION = '0.1.0'
COMMAND = Typer(add_completion=False)
COMMAND.command()(main)


def keys(tile_id, year):
    col, row = tile_id.split('_')
    stem = f'dep_s2_agc/0-1-0/{col}/{row}/{year}/dep_s2_agc_{tile_id}_{year}'
    return {'carbon': f'{stem}_carbon.tif', 'status': f'{stem}_status.tif',
            'source-items': f'{stem}_source-items.parquet', 'item': f'{stem}.stac-item.json'}


def model_zip_response(entries):
    archive = BytesIO()
    with ZipFile(archive, 'w') as files:
        for name, data in entries.items():
            files.writestr(f'release/{name}', data)
    payload = archive.getvalue()
    return Mock(iter_content=Mock(return_value=[payload[:64], payload[64:]]))


def geomad_results(*, bbox, collections, datetime, only=None, version=GeoMADVersion.PRODUCTION, legacy_core=False):
    year = datetime[:4]
    query = box(*bbox)
    items = []
    # Reverse the search order and use a non-canonical self link to exercise STAC lineage.
    for col in (76, 75, 74, 67, 66, 65):
        for row in (26, 25, 24):
            item_id = f'dep_s2_geomad_{col:03d}_{row:03d}_{year}'
            if only is not None and item_id != only:
                continue
            tile = PACIFIC_GRID_10[col, row]
            footprint = tile.extent.to_crs('EPSG:4326', wrapdateline=True).geom
            if not query.intersects(footprint):
                continue
            item = pystac.Item(
                item_id, mapping(footprint), list(footprint.bounds), None, collection=collections[0],
                properties={'start_datetime': f'{year}-01-01T00:00:00Z', 'end_datetime': f'{year}-12-31T23:59:59Z',
                            'proj:bbox': list(tile.boundingbox.bbox)},
            )
            item.set_self_href(f'https://example.org/noncanonical/{item_id}')
            prefix = GEOMAD_SOURCES[version].asset_prefix
            legacy = (year == '2023' and (col, row) == (74, 26)) or (legacy_core and (col, row) == (75, 25))
            if legacy:
                prefix = prefix.replace('/0-4-0/', '/0-3-3/')
            band = dict(data_type='uint16', offset=-.1 if legacy else 0)
            item.add_asset('red', pystac.Asset(f'{prefix}{item_id}_red.tif', extra_fields={'raster:bands': [band]}))
            items.append(item)
    return Mock(items=Mock(return_value=iter(items)), item_collection=Mock(return_value=pystac.ItemCollection(items)))


def fixture_values():
    values = np.arange(64*64).reshape(64, 64)
    valid = np.ones((64, 64), bool)
    valid[1, 0] = False
    carbon = np.where(valid, values, np.nan).astype(np.float32)
    status = np.array([0, 1, 4, 5, 7], np.uint8)[values % 5]
    status[~valid] = STATUS_NODATA
    return {'carbon': carbon, 'status': status}, valid


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root/'store'
        self.writes = []
        self.failed_asset = None
        self.model_cache = self.root/'models'
        self.model_entry = self.model_cache/MODEL_ZIP_NAME/sha256(MODEL_ZIP_URI.encode()).hexdigest()
        self.enterContext(patch('src.run_task.MODEL_CACHE', self.model_cache))
        self.client = Mock()
        self.client.exceptions.ClientError = ClientError
        self.client.head_object.side_effect = self.head
        self.client.put_object.side_effect = self.put
        session = self.enterContext(patch('src.run_task.boto3.Session'))
        session.return_value.client.return_value = self.client
        self.enterContext(patch('dep_tools.namers.get_s3_bucket_region', return_value=BUCKET_REGION))
        self.enterContext(patch('dep_tools.stac_utils.get_s3_bucket_region', return_value=BUCKET_REGION))
        # dep-tools writes the source Items through obstore, so point that at the local store too.
        self.enterContext(patch('dep_tools.stac_utils.s3_store',
                                side_effect=lambda bucket, region, **_: LocalStore(self.store, mkdir=True)))
        self.download = self.enterContext(patch('src.run_task.requests.get'))
        response = model_zip_response(MODEL_DATA | {'README.txt': b'unused'})
        self.model_sha256 = sha256(b''.join(response.iter_content.return_value)).hexdigest()
        self.download.return_value = nullcontext(response)
        self.catalogue = self.enterContext(patch('src.run_task.Client.open'))
        self.catalogue.return_value.id = 'dep'
        self.catalogue.return_value.search.side_effect = geomad_results
        self.cover = self.enterContext(patch('src.run_task.prepare_worldcover'))
        self.process = self.enterContext(patch('src.run_task.process_tile', side_effect=self.tile_dataset))
        self.enterContext(patch('src.run_task.logging.basicConfig'))
        self.enterContext(patch('src.run_task.configure_s3_access'))
        self.enterContext(patch('src.run_task.MODEL_BUFFER', 2))
        # Small rasters retain the official tile footprint, including at the antimeridian.
        grid = Mock(tile_geobox=lambda index: PACIFIC_GRID_10[index].zoom_out(150))
        self.enterContext(patch('src.run_task.PACIFIC_GRID_10', grid))
        self.load = self.enterContext(patch('src.task.OdcLoader.load',
                                           side_effect=lambda items, area: int(items[0].id[-4:])))
        self.real_open = rasterio.open
        self.enterContext(patch('rasterio.open', side_effect=self.open_raster))

    def head(self, *, Bucket, Key):
        self.assertEqual(Bucket, BUCKET)
        if not (self.store/Key).is_file():
            raise ClientError({'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'HeadObject')
        return {'ResponseMetadata': {'HTTPStatusCode': 200}}

    def put(self, *, Bucket, Key, Body, IfNoneMatch=None, **kwargs):
        self.assertEqual(Bucket, BUCKET)
        self.writes.append((Key, IfNoneMatch))
        path = self.store/Key
        if Key == self.failed_asset:
            raise ClientError({'Error': {'Code': 'InternalError'}}, 'PutObject')
        if IfNoneMatch == '*' and path.exists():
            raise ClientError({'Error': {'Code': 'PreconditionFailed'}}, 'PutObject')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body.encode() if isinstance(Body, str) else Body)
        return {'ResponseMetadata': {'HTTPStatusCode': 200}}

    def open_raster(self, path, *args, **kwargs):
        if isinstance(path, str) and path.startswith(HTTPS_PREFIX):
            path = self.store/path.removeprefix(HTTPS_PREFIX)
        return self.real_open(path, *args, **kwargs)

    def tile_dataset(self, year, cover, tile, buffered, *, model_dir, offsets):
        self.assertEqual({name: (model_dir/name).read_bytes() for name in MODEL_DATA}, MODEL_DATA)
        values, _ = fixture_values()
        return xr.Dataset({
            'carbon': wrap_xr(values['carbon'], tile, nodata=np.nan),
            'status': wrap_xr(values['status'], tile, nodata=STATUS_NODATA),
        })

    def invoke(self, year='2024', tile_id=TILE, *, overwrite=False, model_uri=MODEL_ZIP_URI, geomad_version=None):
        args = {'tile-id': tile_id, 'year': year, 'model-zip-uri': model_uri, 'output-bucket': BUCKET,
                'version': VERSION, 'collection-url-root': COLLECTION_ROOT + '/'}
        if geomad_version is not None:
            args['geomad-version'] = geomad_version
        return CliRunner().invoke(COMMAND, [
            word for flag, value in args.items() for word in (f'--{flag}', value)
        ] + (['--overwrite'] if overwrite else []))

    def seed(self, key, value):
        path = self.store/key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)

    def expected_writes(self, tile_id, year, item_condition='*'):
        paths = keys(tile_id, year)
        return [(paths['carbon'], None), (paths['status'], None), (paths['item'], item_condition)]

    def test_annual_delivery_writes_cogs_and_stac_and_reuses_model(self):
        tag, commit = 'dep-agc:provenance-test', 'a' * 40
        repo = f'https://github.com/digitalearthpacific/dep-agc/tree/{commit}/'
        tiles = (TILE, '066_025')
        with (patch.dict(os.environ, {'IMAGE_TAG': tag, 'COMMIT': commit, 'IMAGE_REPO': repo}),
              patch('src.run_task.ZipFile', wraps=ZipFile) as archive):
            for tile_id, model_uri in zip(tiles, SIGNED_MODEL_URIS, strict=True):
                with self.subTest(tile=tile_id):
                    result = self.invoke(tile_id=tile_id, model_uri=model_uri)
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertEqual(result.stdout.splitlines(), [HTTPS_PREFIX + keys(tile_id, 2024)['item']])
                    item = self.assert_annual_products(tile_id)
                    self.assertEqual(item.properties['processing:software'], {
                        'https://github.com/digitalearthpacific/dep-agc': commit,
                        'dep-agc': 'provenance-test',
                        'dep-tools': version('dep-tools'),
                    })
                    self.assertEqual(item.properties['processing:version'], 'provenance-test')
                    self.assertEqual([link.get_href() for link in item.get_links('processing-software')], [repo])
        self.assertEqual(self.writes, [write for tile_id in tiles for write in self.expected_writes(tile_id, 2024)])
        self.assertEqual([call.kwargs['model_dir'] for call in self.process.call_args_list], [self.model_entry] * 2)
        self.download.assert_called_once_with(SIGNED_MODEL_URIS[0], stream=True, timeout=(10, 60))
        archive.assert_called_once()

    def test_beta_geomad_source_keeps_the_agc_output_version(self):
        self.catalogue.return_value.search.side_effect = lambda **q: geomad_results(version=GeoMADVersion.BETA, **q)
        result = self.invoke('2025', geomad_version='1.0.0b5')
        self.assertEqual(result.exit_code, 0, result.output)
        item_path = keys(TILE, 2025)['item']
        self.assertEqual(result.stdout.splitlines(), [HTTPS_PREFIX + item_path])
        item = json.loads((self.store/item_path).read_text(encoding='utf-8'))
        self.assertIn('dep_s2_geomad 1.0.0b5', item['properties']['processing:lineage'])
        self.assertEqual(self.catalogue.call_args.args, ('https://stac.staging.digitalearthpacific.io',))
        self.assertEqual(sha256((self.model_entry/MODEL_ZIP_NAME).read_bytes()).hexdigest(), self.model_sha256)

    def test_mixed_lineage_only_applies_to_the_year_with_legacy_context(self):
        result = self.invoke('2023-2024')
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.load.call_count, 2)
        for year in (2023, 2024):
            paths = keys(TILE, year)
            item = json.loads((self.store/paths['item']).read_text(encoding='utf-8'))
            lineage = item['properties']['processing:lineage']
            self.assertIn('dep_s2_geomad 0.4.0', lineage)
            self.assertEqual('dep_s2_geomad 0.3.3' in lineage, year == 2023)
            recorded = rustac.read_sync(str(self.store/paths['source-items']))['features']
            self.assertEqual(len(recorded), 9)
            originals = self.load.call_args_list[year - 2023].args[0]
            self.assertEqual({v['id']: v['assets']['red']['href'] for v in recorded},
                             {v.id: v.assets['red'].href for v in originals})

    def test_legacy_core_cannot_replace_the_requested_production_version(self):
        self.catalogue.return_value.search.side_effect = lambda **q: geomad_results(legacy_core=True, **q)
        result = self.invoke()
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn('Missing requested GeoMAD core', result.stderr)
        self.load.assert_not_called()

    def test_geomad_discovery_queries_the_buffer_and_rejects_missing_coverage(self):
        search = self.catalogue.return_value.search
        with patch('src.run_task.PACIFIC_GRID_10', PACIFIC_GRID_10), patch('src.run_task.MODEL_BUFFER', MODEL_BUFFER):
            for tile_id, bounds in (
                (TILE, [[-172.29088, -14.33618, -171.38825, -13.45441]]),
                ('066_025', [[179.94768, -14.33618, 180, -13.45441],
                             [-180, -14.33618, -179.14970, -13.45441]]),
            ):
                with self.subTest(tile=tile_id):
                    search.reset_mock()
                    col, row = map(int, tile_id.split('_'))
                    neighbour_id = f'dep_s2_geomad_{col-1:03d}_{row:03d}_2024'
                    search.side_effect = lambda **query: geomad_results(only=neighbour_id, **query)
                    result = self.invoke('2024', tile_id)
                    self.assertEqual(result.exit_code, 1, result.output)
                    self.assertIn('Missing requested GeoMAD core', result.stderr)
                    self.assertEqual(search.call_count, len(bounds))
                    for call, expected in zip(search.call_args_list, bounds, strict=True):
                        query = call.kwargs
                        self.assertEqual(set(query), {'bbox', 'collections', 'datetime'})
                        self.assertEqual(query['collections'], ['dep_s2_geomad'])
                        self.assertEqual(query['datetime'], '2024-01-01T00:00:00Z/2024-12-31T23:59:59Z')
                        np.testing.assert_allclose(query['bbox'], expected, atol=1e-5, rtol=0)
        self.load.assert_not_called()
        self.cover.assert_not_called()

    def assert_annual_products(self, tile_id):
        paths = keys(tile_id, 2024)
        path = self.store/paths['item']
        document = json.loads(path.read_text(encoding='utf-8'))
        json.dumps(document, allow_nan=False)
        item = pystac.Item.from_dict(document)
        self.assertEqual(item.get_self_href(), HTTPS_PREFIX + paths['item'])
        self.assertEqual(item.id, f'dep_s2_agc_{tile_id}_2024')
        self.assertEqual(item.collection_id, 'dep_s2_agc')
        self.assertEqual(item.get_single_link('collection').get_href(),
                         f'{COLLECTION_ROOT}/dep_s2_agc')
        self.assertEqual(item.properties['start_datetime'], '2024-01-01T00:00:00Z')
        self.assertEqual(item.properties['end_datetime'], '2024-12-31T23:59:59Z')
        self.assertEqual(document['properties']['datetime'], '2024-07-02T00:00:00Z')
        self.assertEqual(item.properties['agc:model'], {'href': MODEL_ZIP_URI, 'sha256': self.model_sha256})
        self.assertEqual(item.properties['processing:facility'], 'Digital Earth Pacific')
        self.assertIn('dep_s2_geomad 0.4.0', item.properties['processing:lineage'])
        self.assertEqual({name for name in item.properties if name.startswith('agc:')}, {'agc:model'})
        self.assertEqual(set(item.assets), {'carbon', 'status', 'source-items'})
        self.assertEqual([entry['value'] for entry in item.assets['status'].extra_fields['classification:classes']],
                         [0, 1, 4, 5, 7])
        self.assertEqual(set(path.parent.iterdir()), {self.store/key for key in paths.values()})
        self.assertEqual(item.assets['carbon'].extra_fields['raster:bands'][0]['nodata'], 'nan')
        self.assertEqual(item.assets['status'].extra_fields['raster:bands'][0]['nodata'], STATUS_NODATA)

        col, row = map(int, tile_id.split('_'))
        sources = [f'dep_s2_geomad_{x:03d}_{y:03d}_2024'
                   for x in range(col-1, col+2) for y in range(row-1, row+2)]
        self.assertEqual(item.assets['source-items'].href, HTTPS_PREFIX + paths['source-items'])
        recorded = rustac.read_sync(str(self.store/paths['source-items']))['features']
        self.assertEqual(sorted(source['id'] for source in recorded), sources)
        footprint = shape(item.geometry)
        self.assertTrue(footprint.is_valid)
        self.assertEqual(footprint.geom_type, 'MultiPolygon' if tile_id == '066_025' else 'Polygon')
        # The bounding box stays narrow at the antimeridian, where west is greater than east.
        self.assertLess(item.bbox[2] - item.bbox[0], 1)

        grid = PACIFIC_GRID_10[col, row].zoom_out(150)
        expected, valid = fixture_values()
        for name in expected:
            asset = item.assets[name]
            with self.subTest(asset=name):
                target = self.store/paths[name]
                self.assertEqual(asset.href, HTTPS_PREFIX + paths[name])
                self.assertEqual(asset.roles, ['data'])
                self.assertTrue(cog_validate(target, strict=True, quiet=True)[0])
                with rasterio.open(target) as cog:
                    self.assertEqual((cog.crs.to_epsg(), cog.transform, cog.shape),
                                     (3832, grid.transform, tuple(grid.shape)))
                    self.assertEqual(cog.overviews(1), [2, 4, 8])
                    if name == 'carbon':
                        self.assertTrue(np.isnan(cog.nodata))
                    else:
                        self.assertEqual(cog.nodata, STATUS_NODATA)
                    np.testing.assert_array_equal(cog.read(1), expected[name])
                    np.testing.assert_array_equal(cog.read_masks(1) > 0, valid)
        return item

    def test_resume_skips_completed_repairs_partial_and_honours_overwrite(self):
        completed = keys(TILE, 2024)['item']
        partial = keys(TILE, 2025)
        self.seed(completed, b'previous Item')
        self.seed(partial['carbon'], b'incomplete COG')
        result = self.invoke('2024-2025')
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.stdout.splitlines(), [HTTPS_PREFIX + partial['item']])
        self.assertEqual([call.args[0] for call in self.process.call_args_list], [2025])
        self.assertEqual(self.writes, self.expected_writes(TILE, 2025))
        self.assertEqual((self.store/completed).read_bytes(), b'previous Item')
        self.assertTrue(cog_validate(self.store/partial['carbon'], strict=True, quiet=True)[0])

        self.client.head_object.reset_mock()
        self.writes.clear()
        result = self.invoke(overwrite=True)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.stdout.splitlines(), [HTTPS_PREFIX + completed])
        self.assertEqual(self.writes, self.expected_writes(TILE, 2024, item_condition=None))
        self.client.head_object.assert_not_called()
        self.assertEqual(json.loads((self.store/completed).read_text())['type'], 'Feature')

    def test_failed_cog_keeps_earlier_delivery_without_publishing_failing_item(self):
        first, failing = keys(TILE, 2024), keys(TILE, 2025)
        self.failed_asset = failing['status']
        result = self.invoke('2024-2026')
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(result.stdout.splitlines(), [HTTPS_PREFIX + first['item']])
        self.assertTrue(all((self.store/key).is_file() for key in first.values()))
        self.assertFalse((self.store/failing['item']).exists())
        self.assertEqual([key for key, _ in self.writes], [first['carbon'], first['status'], first['item'], failing['carbon'], failing['status']])

    def test_invalid_model_zip_stops_before_output(self):
        for label, response in (
            ('not a ZIP', Mock(iter_content=Mock(return_value=[b'not a ZIP']))),
            ('missing config', model_zip_response({'Delta1_model_traced.pth': b'weights'})),
        ):
            with self.subTest(archive=label):
                self.download.return_value = nullcontext(response)
                result = self.invoke()
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertFalse(self.model_entry.exists())
                self.assertEqual(list(self.model_cache.rglob('.staging-*')), [])
                self.catalogue.assert_not_called()
                self.process.assert_not_called()
                self.client.put_object.assert_not_called()

    def test_s3_permission_error_stops_before_output(self):
        later_item = keys(TILE, 2025)['item']
        self.client.head_object.side_effect = [
            ClientError({'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'HeadObject'),
            ClientError({'Error': {'Code': 'AccessDenied'}, 'ResponseMetadata': {'HTTPStatusCode': 403}}, 'HeadObject'),
        ]
        result = self.invoke('2024-2025')
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn(later_item, result.stderr)
        self.assertIn('AccessDenied', result.stderr)
        self.assertFalse(self.model_cache.exists())
        self.download.assert_not_called()
        self.process.assert_not_called()
        self.client.put_object.assert_not_called()

    def test_rejects_wrong_tile_grid_or_nodata_before_upload(self):
        def invalid_dataset(*args, **kwargs):
            data = self.tile_dataset(*args, **kwargs)
            if error == 'grid':
                return data.assign_coords(x=data.x + 1500)
            data.status.attrs['nodata'] = 0
            return data

        self.process.side_effect = invalid_dataset
        for error, layer in (('grid', 'carbon'), ('nodata', 'status')):
            with self.subTest(error=error):
                result = self.invoke()
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(f'Invalid tile grid or encoding for {layer}', result.stderr)
                self.assertEqual(self.writes, [])
