"""Print AGC staging tasks backed by published annual GeoMAD Items."""

from datetime import datetime, timezone
import json
import sys
from typing import Annotated
from urllib.parse import urlsplit

import geopandas as gpd
import pandas as pd
import typer
from dep_tools.grids import COUNTRIES_AND_CODES, grid
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO

from src.utils import DEP_STAC_URL, GEOMAD_COLLECTION


def get_tiles_for_countries(country_codes):
    countries = pd.concat([
        gpd.read_file(
            f'https://geodata.ucdavis.edu/gadm/gadm4.1/gpkg/gadm41_{code}.gpkg',
            layer='ADM_ADM_0',
        )
        for code in country_codes
    ])
    return grid(resolution=10, intersect_with=countries, buffer_distance=0)


def main(
    year: Annotated[int, typer.Option(min=1, max=9999)],
    geomad_version: Annotated[str, typer.Option()],
    regions: str = 'ALL',
) -> None:
    """List AGC tasks for comma-separated GADM country codes or ALL."""
    regions = regions.upper()
    country_codes = COUNTRIES_AND_CODES.values() if regions == 'ALL' else regions.split(',')
    tiles = get_tiles_for_countries(country_codes)
    tile_ids = {f'{col:03d}_{row:03d}' for (col, row), _ in tiles}
    item_tiles = {f'{GEOMAD_COLLECTION}_{tile_id}_{year:04d}': tile_id for tile_id in tile_ids}

    published = set()
    if item_tiles:
        start = datetime(year, 1, 1, tzinfo=timezone.utc)
        end = datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        # The catalogue records the GeoMAD version in its asset paths.
        version_path = f"/{GEOMAD_COLLECTION}/{geomad_version.replace('.', '-')}/"
        catalogue = Client.open(DEP_STAC_URL, stac_io=StacApiIO(timeout=(10, 30), max_retries=0))
        search = catalogue.search(collections=[GEOMAD_COLLECTION], ids=sorted(item_tiles))
        for item in search.items():
            red = item.assets.get('red')
            item_end = item.common_metadata.end_datetime
            if (
                item.common_metadata.start_datetime == start
                and item_end is not None
                and item_end.replace(microsecond=0) == end
                and red is not None
                and urlsplit(red.href).path.startswith(version_path)
            ):
                published.add(item.id)

    tasks = [
        {'tile-id': item_tiles[item_id], 'year': f'{year:04d}'}
        for item_id in sorted(item_tiles.keys() & published)
    ]
    json.dump(tasks, sys.stdout)


if __name__ == '__main__':
    typer.run(main)
