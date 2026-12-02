"""Print AGC staging tasks backed by published annual GeoMAD Items."""

import json
import sys
from typing import Annotated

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
    regions: str = 'ALL',
) -> None:
    """List AGC tasks for comma-separated GADM country codes or ALL."""
    regions = regions.upper()
    country_codes = COUNTRIES_AND_CODES.values() if regions == 'ALL' else regions.split(',')
    tiles = get_tiles_for_countries(country_codes)
    tile_ids = {f'{col:03d}_{row:03d}' for (col, row), _ in tiles}

    year_text = f'{year:04d}'
    catalogue = Client.open(DEP_STAC_URL, stac_io=StacApiIO(timeout=(10, 30), max_retries=0))
    search = catalogue.search(collections=[GEOMAD_COLLECTION], datetime=year_text, fields=['id'], limit=1000)
    published = {
        item['id'].removeprefix(f'{GEOMAD_COLLECTION}_').rsplit('_', 1)[0]
        for item in search.items_as_dicts()
    }
    tasks = [{'tile-id': tile_id, 'year': year_text} for tile_id in sorted(tile_ids & published)]
    json.dump(tasks, sys.stdout)


if __name__ == '__main__':
    typer.run(main)
