# DEP Aboveground Carbon

## Overview and method

DEP AGC estimates living aboveground vegetation carbon density at 10 m
resolution, in tonnes of carbon per hectare. It uses annual GeoMAD imagery to
predict vegetation height and calculate NDVI, and ESA WorldCover to identify
eligible land. AGC uses predicted height as a proxy for top-of-canopy height and
converts it to carbon density using an equation calibrated on Hawaiʻi Island.
[Asner et al. (2016)](https://doi.org/10.1186/s13021-015-0043-4)

## Run a tile

From the repository root, run Samoa tile `075_025` for 2024 in the AGC Python
environment. In the container, pass the same arguments to the image entry point.
You need a GPU and credentials that can check for existing Items and write to
your output bucket.

The example uses the public model ZIP and output bucket in DEP staging. The
collections URL is a placeholder until DEP confirms it. The ZIP for model
`24123113h21` must contain `Delta1_model_traced.pth` and `training_config.cfg`.

```sh
python -m src.run_task \
  --tile-id 075_025 --year 2024 \
  --model-zip-uri https://dep-public-staging.s3.us-west-2.amazonaws.com/dep_s2_agc/models/dep-agc-model-24123113h21.zip \
  --output-bucket dep-public-staging \
  --version 0.1.0 \
  --collection-url-root https://stac.example.org/collections
```

Use `--year 2024-2025` to process both years in order. `--version` selects the
output path in S3. This example writes to
`s3://dep-public-staging/dep_s2_agc/0-1-0/075/025/2024/`.
A year with an existing STAC Item is skipped unless you pass `--overwrite`.

The runner uses production GeoMAD 0.4.0 by default. It preserves fractional
reflectance values and uses positive observation counts across historical
NoData conventions. GeoMAD 0.3.3 can supply neighbouring context only.
The runner applies each source's reflectance offset within its footprint.
Use `--geomad-version 1.0.0b5` to select staging GeoMAD.

The runner caches the ZIP, extracted model files, and ZIP checksum under
`models/<ZIP filename>/<stable URL hash>/` in its working directory. Use a new
ZIP filename for each model revision. The cache uses the same stable URL as the
STAC Item, so refreshing an S3 signature reuses that entry. Reuse across Argo pods
requires a shared `models/` directory with file locking and atomic renames, or
a complete cache entry prepopulated in each pod's `models/`.

## Outputs

Each processed year produces two Cloud Optimized GeoTIFFs, `carbon` and `status`, beside
the year-qualified STAC Item. The command prints each published Item's HTTPS URL.

The Item records its provenance the same way as other DEP products:

- `processing:software`, `processing:version` and a `processing-software` link
  identify the image and commit, and `processing:lineage` describes the method.
- A `source-items` asset holds the GeoMAD Items the tile was made from, as
  stac-geoparquet.
- `agc:model` holds the model ZIP's stable HTTPS URL (`href`) and the archive
  checksum (`sha256`). The URL excludes signing credentials and fragments and
  preserves an S3 `versionId` if supplied.

The `carbon` raster reports tonnes of carbon per hectare. The `status` raster
records these codes where WorldCover is available. The Item lists them on the
`status` asset as `classification:classes`.

| Code | Meaning |
| --- | --- |
| 0 | Excluded water |
| 1 | Unavailable inputs |
| 4 | Modelled carbon, including valid zero |
| 5 | Unknown land cover |
| 7 | Zero assigned by the low-NDVI rule |

Modelled zeros and low-NDVI assumed zeros are valid carbon estimates, distinct
from NoData. Pixels outside WorldCover coverage are NoData in both rasters.
The status raster reserves `255` for NoData.

## Calculate country totals

After the expected AGC Items are indexed, run one year and release at a time.
Use `--country FJI`, `--country FJI,TON,WSM` or `--country ALL`.

```sh
python -m src.country_summary --country FJI --year 2024 --release 0-1-3 \
  --stac-url https://stac.staging.digitalearthpacific.io \
  --output country_totals.json
```

The command uses the same production GeoMAD tile selection as `src.print_tasks`
and looks up AGC assets at `--stac-url`. It processes countries sequentially with
four tile workers by default. Shared tiles are included for each country.

To verify the selection, pass `--manifest-sha256` with the SHA-256 of the mapping
from country codes to sorted tile ID lists, encoded as UTF-8 JSON with sorted
keys and no whitespace.

After all countries succeed, the command atomically updates the local file.
Use `--output-bucket BUCKET` in place of `--output` to publish once to
`s3://BUCKET/dep_s2_agc/dashboard_stats/<release>/country_totals.json`.
The conditional write fails if the object changed or was created during processing.
Both destinations preserve other country, year and release records unchanged.

The command uses the full GADM 4.1 ADM0 boundary. It loads the native 10 m
rasters and weights valid pixels, including zero, by their ground area inside
the boundary. Pixels that cross the boundary contribute only their in-country
area. Coverage uses the full boundary area, including water.

Each country, year and release record contains total area (`total_area_ha`),
assessed area (`assessed_area_ha`), coverage (`coverage_percent`), mean carbon
density (`mean_carbon_density_tC_ha`) and estimated carbon stock
(`estimated_carbon_stock_tC`). With no assessed area, coverage is 0% and both
carbon values are `null`. Valid carbon estimates of zero remain numeric.

## Build and release

Build locally from the repository root with `docker build -t dep-agc:local .`.
CI runs offline smoke checks and GIS tests with network access for STAC schema
validation on pull requests targeting `main` and pushes to `main`. When a GitHub
release is created, CI builds and checks the image once, then pushes it to GHCR
under the release tag and `latest`.
