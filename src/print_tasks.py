"""Print AGC staging tasks backed by published annual GeoMAD Items."""

import json
import sys
from typing import Annotated

import typer
from dep_tools.grids import COUNTRIES_AND_CODES
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO

from src.utils import GEOMAD_COLLECTION, GEOMAD_SOURCES, GeoMADVersion, read_adm0


def country_geometry(code):
    """Return a GADM country outline, simplified to keep the search request small."""
    # About 170 m, far below the 96 km tile size. Topology is kept so small islands survive.
    return read_adm0(code).geometry.union_all().simplify(0.0015)


def country_tiles(year, regions, geomad_version=GeoMADVersion.PRODUCTION):
    """Keep shared tiles in every country that needs them."""
    regions = regions.upper()
    country_codes = COUNTRIES_AND_CODES.values() if regions == 'ALL' else regions.split(',')
    year_text = f'{year:04d}'
    source = GEOMAD_SOURCES[geomad_version]
    catalogue = Client.open(source.stac_url, stac_io=StacApiIO(timeout=(10, 30), max_retries=0))
    groups = {}
    for code in country_codes:
        search = catalogue.search(collections=[GEOMAD_COLLECTION], datetime=year_text,
                                  intersects=country_geometry(code), fields=['id', 'assets.red.href'], limit=1000)
        groups[code] = sorted({
            item['id'].removeprefix(f'{GEOMAD_COLLECTION}_').rsplit('_', 1)[0]
            for item in search.items_as_dicts()
            if item.get('assets', {}).get('red', {}).get('href', '').startswith(source.asset_prefix)
        })
    return groups


def main(
    year: Annotated[int, typer.Option(min=1, max=9999)],
    regions: str = 'ALL',
    geomad_version: Annotated[GeoMADVersion, typer.Option(help='Input GeoMAD version')] = GeoMADVersion.PRODUCTION,
) -> None:
    """List AGC tasks for comma-separated GADM country codes or ALL."""
    groups = country_tiles(year, regions, geomad_version)
    tile_ids = set().union(*groups.values())
    tasks = [{'tile-id': tile_id, 'year': f'{year:04d}'} for tile_id in sorted(tile_ids)]
    json.dump(tasks, sys.stdout)


if __name__ == '__main__':
    typer.run(main)
