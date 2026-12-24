# WeathEasy

A service for easy weather data acquiring. It uses [Zarr](https://zarr.readthedocs.io/en/stable/)
as data storage for fast time series queries.

## Installation

We highly recommend to use a virtual environment:

```sh
python3 -m venv /path/to/venv
. /path/to/venv/bin/activate
```

On Windows:

```powershell
python3 -m venv C:\path\to\venv
C:\path\to\venv\Scripts\activate
```

Install WeathEasy from pypi.org:

```sh
python3 -m pip install weatheasy
```

To install the latest (possibly unreleased) version from the GitHub repository:

```sh
python3 -m pip install git+https://github.com/AgroDT/WeathEasy.git
```

Check installation:

```sh
python3 -m weatheasy -v
```

## Extras

The base package supports local queries of prepared weather data and CMIP6
preparation. Install extras for the workflows you use:

| Extra        | Enables                                                                      |
| ------------ | ---------------------------------------------------------------------------- |
| `s3`         | S3 access for weather data and results |
| `web`        | The API launched with `uvicorn weatheasy.web:create_app --factory`           |
| `prepare`    | CFS2 GRIB decoding and ERA5 downloads through CDS                            |

For example, querying S3 through the web API needs `s3,web`, while downloading
CFS2 or ERA5 into S3 needs `s3,prepare`:

```sh
python3 -m pip install 'weatheasy[s3,web]'
python3 -m pip install 'weatheasy[s3,prepare]'
```

Reading prepared CFS2 and ERA5 data does not require `prepare`. Add `s3`
to any workflow that reads or writes an S3 URI. Command help and `--version`
are available with the base package.

## Configuration

WeathEasy web API service is configured with environment variables. Use
[.example.env](./.example.env) as reference. Also you can copy and edit this
file as `.env` or `.local.env`. WeathEasy will load it automatically.

```sh
cp .example.env .env
```

Configure each source independently; for an ERA5-only API, set:

```sh
WEATHEASY__SOURCES__ERA5__STORE=s3://weatheasy/era5.zarr
```

CFS2 and CMIP6 use `WEATHEASY__SOURCES__CFS2__STORE` and
`WEATHEASY__SOURCES__CMIP6__STORE`. Omitted sources require no storage access or
credentials. `/variables` lists configured sources and describes their
variables, and `/era5`, `/cfs2`, `/cmip6` read the corresponding store. A query to
an unconfigured source returns HTTP 404, and its route is absent from OpenAPI
and interactive API documentation. Restart the API after changing the configured
sources. Adding fields to a configured store requires no restart. Reading ERA5
requires no CDS credentials.

`GET /variables` maps each configured source to its published array names.
Each name has `units`, `en` and `ru` metadata. Request a point with one
`var` parameter per field, for example `&var=TMP&var=PRATE`. The response
reserves `date` for the observation date. Unknown or reserved names return
HTTP 422. A requested group awaiting recovery returns HTTP 503.

The API creates stores for configured sources during startup in a worker thread.
Store initialization errors prevent startup. Requests reuse those stores; health
endpoints do not access weather storage.

The API reads prepared stores directly through Zarr's asynchronous API; CLI
queries keep their synchronous implementation. Each API request prepares its
metadata and point indices once, then reads and sends batches of up to 64 days.
The successful response remains a JSON array in chronological order, with
missing values represented as `null`. The first batch is read before sending
HTTP headers; subsequent batches are read as the client consumes the response.

API reads have a cumulative 60-second budget for storage work and waiting for a
read slot across all batches. Formatting and sending data to the client do not
consume that budget. Each Zarr metadata, array read or listing operation
(including backend retries) has a 10-second timeout. Set
`WEATHEASY__STORAGE_READ_TIMEOUT` and `WEATHEASY__STORAGE_OPERATION_TIMEOUT` to
positive finite seconds to override these defaults. Validation errors and
initial read timeouts retain their normal HTTP responses (422 and 504).
After headers are sent, a storage failure terminates the stream: the client
receives a truncated JSON response, and the HTTP status cannot be changed.

The read limiter is held only while preparing metadata or reading a batch and
is released before sending data. Slow clients therefore do not occupy storage
slots. Cancellation propagates to an active asynchronous read; queued cancelled
requests never start I/O. Zarr may internally use threads for filesystem
operations and codecs; cancellation cannot forcibly stop an already running
filesystem call or CPU work. Shared stores stay open when a query finishes,
times out or is cancelled.

CLI applications are configured with command line arguments (see below).
`--store` addresses one source’s store. The default is `./weatheasy/SOURCE.zarr`.
Automatic downloading is configured separately through the Helm chart’s
`sources.SOURCE.update` settings.

## Launching

Before running WeathEasy you need to download weather and climate data. As of
late 2024 the CFSv2 reanalysis and actual forecast require a total about 65GiB
of space. CMIP6 requires about 390GiB of space.

It is also worth updating CFSv2 daily. Just run the download command on a
schedule. WeathEasy will download missing reanalysis data and update the
forecast if necessary. See [below](#download-cli) for details.

‼️ The initial download of data may take a long time: from several days to
several weeks, depending on network bandwidth, the state of the source data
servers, and (possibly) star positions.

| Command | Required extra for local data |
| --- | --- |
| `query`, `list-vars`, `download cmip6`, `agro point` | Base package |
| `download cfs2`, `download era5` | `prepare` |

All CLI commands can be invoked as `weatheasy ...` or `python -m weatheasy ...`.
The web application is launched separately with `uvicorn weatheasy.web:create_app --factory`.

### Download CLI

To download weather and climate data run:

```sh
weatheasy download {cfs2,cmip6,era5} --store STORE
```

Where `STORE` can be a local path or an S3 link in format
`s3://<bucket>/<prefix>`.

All three download commands accept `--proxy URL` for weather source requests,
including CDS API requests and file downloads for ERA5-Land. For example:

```sh
weatheasy download cfs2 --store ./cfs2.zarr --proxy http://127.0.0.1:8080
```

This option does not change the proxy configuration for S3 storage or caches.

For S3 you need to export `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. For
any not-AWS S3 storages you also need to export `AWS_ENDPOINT_URL_S3`. See the
[Boto3 docs](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/configuration.html#using-environment-variables)
for details.

Optionally you can provide a local path or `s3://<bucket>/<prefix>` to
`--download-cache` to preserve original downloaded files (GRIB2 for CFSv2,
GRIB for ERA5-Land, and NetCDF for CMIP6). Each source adds its own subdirectory
(`cfs2/`, `era5/`, or `cmip6/`), so pass the shared cache root.
Local directories are used directly. With S3,
new files are downloaded locally and uploaded to the cache before processing,
so a processing failure does not require downloading from the source again.
Cached files are fetched only when needed. Remote-cache working copies remain on
local disk across failed runs and are removed after their prepared results commit
(for ERA5, after daily reductions are checkpointed locally).
Use `--work-dir` to choose this directory. Defaults are
`$XDG_STATE_HOME/weatheasy/downloads` (otherwise `~/.local/state/weatheasy/downloads`)
on Linux, `%LOCALAPPDATA%\weatheasy\downloads` (otherwise
`~\AppData\Local\weatheasy\downloads`) on Windows, and
`~/Library/Application Support/weatheasy/downloads` on macOS.
CFS2 uses this directory even with a local download cache. Allow space on disk
for up to 128 uncompressed reanalysis days or both full forecast grids, plus
the working copies of GRIB files. Temporary staging files are removed after
writing or on failure.
Before each run, the loader checks which files are still needed from the committed
results and current request parameters. Only unneeded files older than
`--work-max-age-days` (default: 7) are removed; needed files are retained regardless
of age. Abandoned `.part` downloads are discarded and fetched again. Local
`--download-cache` directories require no second cache and are never cleaned by
this working-copy policy. Working files are grouped by source, remote cache and
prepared-result store; each group contains a `.weatheasy-cache.json` identifying its settings without
credentials. Changing the remote cache or result store creates a separate group;
retired groups can be removed explicitly after abandoning the corresponding job.
Run only one job per source at a time; remote cache keys are assumed to contain
immutable downloads.

For ERA5, use `--bbox NORTH WEST SOUTH EAST` in decimal degrees EPSG:4326
to limit the download region, without antimeridian crossing:

```sh
weatheasy download era5 --store ./era5.zarr --bbox 56 37 55 38
```

ERA5-Land requests use the native GRIB format, avoiding server-side NetCDF
conversion. Each month has two hourly requests of eight instantaneous variables
and one request for eight accumulated variables at 00:00 UTC only. Accumulations
at midnight describe the previous day. To finish a historical month, the loader
uses the first midnight from the following month's accumulated-variable file,
then retains that file for processing the following month. Only when the following
month's full set of midnights is not yet available does it request the first
midnight separately. The new request layout has different cache keys from the
former all-hourly requests; existing prepared months remain usable.

The loader opens fields lazily through xarray/cfgrib and decodes
one hourly spatial field at a time, reducing inputs into one day of output. A day spans multiple
Zarr chunks, `(128, 32, 32)` each; GRIB fields are not repeatedly decoded
for individual spatial tiles. Daily reductions accumulate across month boundaries
in a persistent local staging directory, then publish at 128-day chunk boundaries.
An existing partial chunk is filled first; the final incomplete block is published
once the loader catches up with the available complete months. Historical loading
therefore avoids reading, backing up and rewriting a partial chunk every month.
Memory depends on the requested grid rather than the number of days in a month. NaNs and next-midnight accumulations are preserved.
Fields may have different time coverage; missing hours remain NaN, making affected
daily statistics incomplete. Each block is published only after all of its daily
reductions and raw-cache uploads succeed. A committed block may end mid-month;
restarts continue at the next unprocessed day without duplicating or skipping dates.
Existing NetCDF cache entries are retained but are not reused by the GRIB loader.

Staging files live in `--work-dir/era5/staging/<target-hash>/`, defaulting to
`era5/staging/<target-hash>/` under the platform's working-download directory
(on Linux, `${XDG_STATE_HOME:-~/.local/state}/weatheasy/downloads`). Raw float32
fields require up to `128 × latitude_count × longitude_count × variable_count × 4`
bytes, in addition to the downloaded GRIB inputs. Each completed day advances an
atomic local checkpoint; files are retained after failures and removed after the
Zarr commit. Keep this directory on a persistent volume to reuse reductions after
container restarts. If local staging is lost, processing resumes from the last
Zarr commit using the raw cache or CDS jobs.

The loader keeps up to three outstanding CDS requests by default. Set
`--max-pending-requests N` to change the window (`1` sends requests sequentially).
Ready results are downloaded independently of submission order within each
month, and the window is refilled before raw-cache uploads. Requests
may be submitted for the current and next month; processing and Zarr writes
remain sequential. Temporary GRIB working copies are removed after their own month
has been checkpointed locally; prefetched monthly midnights survive that cleanup and
restarts. A persistent local download cache is retained.

The target Zarr's root attribute `era5_requests` maps request hashes to CDS job
IDs, saved immediately after submission. Restarts reuse downloaded files or
resume the saved jobs, including jobs still queued/running. Missing or terminally
failed jobs are replaced; network/authentication errors retain their IDs. The
journal drops a completed month after its daily reductions are checkpointed
locally and raw-cache uploads succeed, preserving jobs submitted for the next month.
Run one writer per target store.

A full example for CFSv2:

```sh
weatheasy download cfs2 --store s3://weatheasy/cfs2.zarr --download-cache s3://weatheasy/downloads
```

CFS2 downloads source files sequentially. One limiter spaces NOMADS requests
at least a third of a second apart across both grids and forecast cycles.
For batches with at least eight complete days, two worker processes decode
local GRIB files and compute daily fields. The parent keeps at most four jobs
in flight and stages results in calendar order. Smaller batches run inline.

CFS2 also rechecks existing incomplete reanalysis days within the last 30 days,
including on a repeated run after today's forecast has already been published.
Set `--reanalysis-recheck-days N` to change the window, or `0` to disable it.
The loader records newly incomplete dates per grid in the root
`cfs2_incomplete_days` attribute before writing their NaN rows. Only marked dates are
eligible for recheck, and the marker is removed after successful publication.
Unmarked gaps and dates missing from the time coordinate require separate repair.
The loader only replaces rows for existing timestamps.
Only a complete set of four valid six-hourly source files is used for repair.
Older gaps remain unchanged. Reanalysis and forecast stores and API selection
rules remain separate and unchanged.

To display the full help message, run:

```sh
weatheasy download -h
```

### Query CLI

To query downloaded data run:

```sh
weatheasy query {cfs2,cmip6,era5} --store STORE -o PATH begin end latitude longitude var [var ...]
```

Where:

- `STORE` is the same as for downloading
- `PATH` is a path to write results to (by default, results are output to
  console)
- `begin`, `end` are inclusive date range boundaries in ISO format (yyyy-mm-dd)
- `latitude`, `longitude` are target coordinates in EPSG:4326 coordinate
  reference system (decimal degrees WGS84)

Use `--precision` to choose the number of decimal places in CSV values.

The command line must end with a space separated list of target variables to
query. To print a full list of available variables run:

```sh
python3 -m weatheasy list-vars --store ./era5.zarr
```

A full example for CFSv2, Moscow:

```sh
weatheasy query cfs2 --store s3://weatheasy/cfs2.zarr \
    2024-01-01 2024-01-31 \
    55.75222 37.61556 \
    TMIN TMAX TMP
```

To display the full help message, run:

```sh
python3 -m weatheasy -h
weatheasy query cfs2 -h
weatheasy query cmip6 -h
```

### Web API

After [configuring](#configuration) launch the web application with:

```sh
uvicorn weatheasy.web:create_app --factory
```

By default it would be listening for incoming requests at
http://127.0.0.1:8000.

Interactive API docs are available at
http://127.0.0.1:8000/docs.

Alternative API docs are available at
http://127.0.0.1:8000/redoc.

When a reverse proxy serves the API under a prefix such as `/api`, set
`WEATHEASY__ROOT_PATH=/api` and configure the proxy to strip `/api` before forwarding.
Swagger is then available at `/api/docs`, with the schema at `/api/openapi.json`.
With the Helm chart, set `api.rootPath: /api`: its HTTPRoute configures the prefix
match and URL rewrite automatically. Internal health probes keep their root paths.
The default empty prefix preserves direct access at `/docs`, `/cfs2`, etc.

Read the [Uvicorn docs](https://www.uvicorn.org/deployment/)
for a full list of supported arguments and options.

### Docker

We provide [Docker images](https://github.com/AgroDT/WeathEasy/pkgs/container/weatheasy)
with all installed dependencies to run WeathEasy. Pull it with:

```sh
docker pull ghcr.io/agrodt/weatheasy
```

The default entry point is the web API. Redefine it to use WeathEasy CLI. For
example, to download CFSv2 data with docker run:

```sh
docker run --rm -it \
    --entrypoint weatheasy \
    ghcr.io/agrodt/weatheasy \
    download cfs2 \
    --store s3://weatheasy/cfs2.zarr
```

For Kubernetes, use the [Helm chart](charts/weatheasy/README.md) to run the API
and scheduled updates with durable data in S3.

## Forecast storage and updates

Each source uses its own Zarr v3 store. CFS2 owns `reanalysis/{flx,pgb}`
and `forecast/{flx,pgb}`. ERA5 owns `daily`. CMIP6 uses one group per variable.
Source metadata such as CFS2’s `updated` and ERA5’s `request_bbox` live at the
store root.

The current storage schema is `weatheasy-coordinate-v2`. The CLI, Python
getters and HTTP API discover fields from group and array metadata. A field
is a floating-point array with dimensions `(time, latitude, longitude)`
and `units`. Provide `long_name` and `long_name_ru` for its descriptions.
Names must be unique within a source and time segment. CFS2 can reuse a
name on different grids in reanalysis and forecast. Dates without a field
in one segment remain missing. Remote discovery requires a consolidated
metadata index and checks the live commit markers of indexed groups.

External producers can use `weatheasy.storage.prepare_dataset` and `write_batch`.
After preparation, set `dataset.attrs["depends_on"]` to a list of store-relative
input group paths. In a CFS2 forecast, also copy the root `updated` value to
`forecast_updated`. Replacing committed input days marks dependent groups
with `source_changed_from`. Readers exclude them until their producer rebuilds
the affected dates and clears that marker. A new forecast issue also hides
results from the previous issue.

Prepared data uses Zarr v3. Before writing, rioxarray adds CF CRS and coordinate
metadata, including the product's sphere/ellipsoid parameters and WKT in
`spatial_ref`. GRIB decoding remains with cfgrib/ecCodes: Gaussian latitude
coordinates are preserved without resampling or an invented affine GeoTransform.
Open with `decode_coords="all"` to restore the grid mapping and use `.rio.crs`
after importing rioxarray.

Loaders take CRS, units and variable semantics from each product's specification,
without rejecting files for different descriptive metadata. CFS2 and ERA5-Land use
the model sphere with radius 6,371,229 m; CMIP6 uses EPSG:4326. Actual
coordinates, timestamps and missing values come from the files. GRIB source metadata
is retained in `source_grib`, and CMIP6's original unit labels in `source_units`, for
diagnostics. Spatial grids must still match when combining fields, and prepared
stores retain schema and append-compatibility checks.

Weather arrays use NaN for both the Zarr fill value and CF `_FillValue`.
Empty chunks are not written during either creation or append; missing chunks
therefore remain NaN when read. Metadata is consolidated after successful writes
and refreshed after group or attribute changes. During a write, the previous
consolidated snapshot is removed; only groups with `write_state="complete"`
are ready for consumption. CMIP6 NetCDF preparation is still eager;
ERA5-Land and CFS2 GRIB preparation write bounded time blocks. Dask is not required.
Weather chunks use `(time, latitude, longitude)`: `(128, 32, 32)` for ERA5,
CFS2 reanalysis, and CMIP6; CFS2 forecasts use `(64, 32, 32)`.
Spatial chunks are capped by the grid dimensions. Original source grids are retained.
The `time` coordinate uses chunks of 1024 dates (8 KiB before compression),
independently of weather-field chunks. Latitude and longitude each use one chunk.
The time-coordinate chunk is backed up and restored on interrupted appends just
like a partially filled weather chunk. Existing coordinates retain their chunk
sizes until explicitly migrated.
For the general weather writer, before appending into a partly filled time chunk, existing chunk objects are
backed up inside the group. Retry restores their committed contents (including
absent all-NaN chunks) before discarding the uncommitted tail. Backups are retired
only after publishing the completed append. Existing stores keep their chunk
layout; this change does not repack stored data.
Writes stage uncompressed fields in temporary local binary files. A single
writer schedules up to 16 independent weather chunks at once, including for
backup and recovery. S3 backups use server-side copy when supported. On failure
the writer stops scheduling chunks and waits for outstanding operations before
releasing the mapped files. It publishes the new length only after all writes succeed.
CFS2 reanalysis stages up to 128 days at a time in `--work-dir`, maps one field
at a time and writes spatial tiles before processing the next block. It appends
into the final partial time chunk as well, preserving its committed values with
the same backup and retry mechanism as other weather writes. Missing CFS2
reanalysis days remain on the calendar axis. If any of the four six-hourly
files is missing, all daily fields are NaN; daily values are computed only
when all four files are available.
Repaired reanalysis days are staged in `--work-dir` and applied together to each
affected destination chunk, preserving neighboring days. Original chunk objects
are backed up under `<group>/.replace-backup/` before the group is marked as
writing. A failed replacement is restored before retrying or appending; successful
publication removes the backup. Before replacing a day, the writer marks downstream
groups with the earliest `source_changed_from` date. Each producer must
rebuild its affected output and clear that marker before republication.

CFS2 forecast grids have permanent group paths
`forecast/flx` and `forecast/pgb`, including when the root store is an
S3 prefix such as `s3://weatheasy/cfs2.zarr`. For example, direct xarray consumers can
open the FLX grid with:

```python
import rioxarray  # Registers the .rio accessor.
import xarray as xr

forecast = xr.open_zarr(
    "s3://weatheasy/cfs2.zarr",
    group="forecast/flx",
    consolidated=True,
    chunks=None,
    decode_coords="all",
)
```

Updates stage both complete forecast grids on disk while the previous forecast
remains available. A download or local preparation error leaves the previous
forecast and its readiness marker intact. Once both grids are staged, the
downloader clears the root `updated` attribute and replaces its own forecast
grids in one pass. It restores `updated` only after
both grids finish successfully. Reanalysis is retained.

**CFS2 data can be unavailable during replacement.** If publication fails,
readiness remains unset until a subsequent download command completes successfully.
There are no forecast generations or reader snapshots: requests and already-open
xarray datasets are not protected against concurrent replacement. Coordinate
external jobs and direct readers to avoid this window; publication is not an
atomic multi-object transaction on S3.

## AquaCrop weather

Read prepared ERA5-Land data and calculate daily reference evapotranspiration:

```python
from datetime import date

from weatheasy.storage import get_store
from weatheasy.aquacrop_adapter import get_weather_data

weather = get_weather_data(
    store=get_store("./era5.zarr"),
    latitude=55.75,
    longitude=37.62,
    altitude=156,  # metres above sea level
    start=date(2020, 6, 1),
    end=date(2020, 6, 30),  # inclusive
    variables={"TMP": "TMP", "PRATE": "PRATE"},  # optional input mapping
)
```

The result is a NumPy record array with `tmin`, `tmax` (°C), `pr` and `et0`
(mm/day). The adapter reads existing data and computes ET0 in memory. The optional
`variables` mapping selects published arrays for any input, for example
`{"PRATE": "local_rain"}`. Each field must use the expected units and cover
the requested location. Missing days stay missing.

ET0 uses the daily [FAO-56 equations](https://www.fao.org/4/x0490e/x0490e08.htm),
using the selected mean temperature. The selected minimum and maximum
temperatures drive the output and radiation calculations.
The stored daily `WIND` is converted from 10 m to 2 m; elevation only determines
clear-sky radiation. The agreed cloud factor is limited to 0.05–1, including a
small denominator when clear-sky radiation is zero. Polar-night results are an
approximation. Precipitation below 1 mm/day becomes zero while NaN is preserved;
nonpositive ET0 becomes NaN, preserving the donor adapter's output policy.

## Development

WeathEasy is written in Python and managed by [uv](https://docs.astral.sh/uv).
After cloning this repository, initialize the development environment with:

```sh
uv sync --all-extras --frozen
```

Run the complete test suite and show reasons for any skipped tests:

```sh
uv run --all-extras --frozen pytest
```

Helm must be available to run the chart tests. A test run without optional
dependencies can skip the corresponding integration tests; check the skip
summary when assessing a full run.

We also recommend to install and use pre-commit:

```sh
uv tool install pre-commit
uv tool run pre-commit install
```

You can develop WeathEasy with locally running S3-compatible object storage
[MinIO](https://min.io/). Launch it with:

```sh
docker compose -f compose.dev.yml up -d
```

Also you need to export next variables (see [.example.env](./.example.env)):

```sh
export AWS_ENDPOINT_URL_S3=http://127.0.0.1:9000
export AWS_ACCESS_KEY_ID=minioadmin
export AWS_SECRET_ACCESS_KEY=minioadmin
```

### CLI extensions

Install the extension in the same Python environment as WeathEasy. Declare a
registration function in the extension's `pyproject.toml`.

```toml
[project.entry-points."weatheasy.commands"]
example = "example.cli:register"
```

The function receives the root command group under `""` and the agro group
under `"agro"`. Register each command path once. Keep imports lightweight
because registration runs for help and version requests too.

```python
from weatheasy.cli import CommandGroups, lazy_command

def register(groups: CommandGroups) -> None:
    parser = groups[""].add_parser("example", help="Run the example")
    parser.set_defaults(handler=lazy_command("example.command"))
```

The selected module must expose `run(args)`. CLI registration has no effect
on HTTP routes.

### Daily retrieval and precipitation units

A date interval returns one row for **each day**, including both endpoints.
Unavailable days remain missing (`NA` in CSV, `null` in JSON, `NaN` in Python).
Hourly interpolation and weekly, monthly, yearly, or full-period weather
aggregation are not provided in this version.

Prepared Zarr arrays, Python getters, CLI CSV and HTTP responses use **mm/day**
for CFS2 and ERA5 `PRATE` and CMIP6 `pr`. Ingestion integrates the source
rates once. Migrate or rebuild older stores before using this release.
CMIP6 temperature is K, CFS2 and ERA5 temperature is °C. CFS2 pressure is Pa
and ERA5 pressure is hPa.

### Agroclimate summaries

The point command calculates summaries on demand from a prepared `era5` or `cfs2`
store and prints JSON. Dates are inclusive. The store does not retain the results.

#### Point summaries

```sh
weatheasy agro point era5 --store ./era5.zarr 2020-01-01 2020-12-31 56.9 35.9 \
    --temperature TMP --precipitation PRATE --altitude 150 --gdd-base 5
```

Coordinates are latitude followed by longitude in WGS84 degrees. By default,
the command uses the standard fields present in the store. To select a different
published field, use its name, for example `--precipitation local_rain`.
The selected array must have compatible units and cover the point. Missing
days remain missing. Check `coverage` for each input's array name and valid
day count, and compare that count with `expected_days`.

The HTTP endpoints `GET /era5/agroclimate` and `GET /cfs2/agroclimate` take
`lat`, `lon`, `begin` and `end`. They accept the same input names as the CLI,
for example `&temperature=TMP&precipitation=local_rain`. Use underscores in
HTTP parameter names such as `soil_water` and `gdd_base`.

Supply elevation in metres above sea level with `--altitude` for mean daily
FAO-56 reference evapotranspiration (`ET0_AVG`). Supply a base temperature
in °C with `--gdd-base` for growing degree days (`GDD`). The calculation sums
`max(0, (TMIN + TMAX) / 2 - base)` over the interval. Crop models may use
different thermal time calculations.

#### Python library

`AgroClimateCalculator` is a separate Python library interface for summarizing an
already selected daily interval. It reports mean actual evapotranspiration and
potential-minus-actual evaporation (both mm/day), mean soil moisture (%), mean
temperature (°C) and humidity (%), total and maximum daily rainfall (mm), and the
longest confirmed dry spell (days, daily precipitation below 1 mm).

```python
from weatheasy.query import Coords, get_era5_data
from weatheasy.agro_clim import AgroClimateCalculator, format_results

variables = ['LHTFL', 'PEVPR', 'SOILW_0-0.1m', 'TMP', 'RH', 'PRATE']
values = get_era5_data(
    store=store,
    begin=begin,
    end=end,
    coords=Coords(55.0, 37.0),
    variables=variables,
)
data = dict(zip(variables, values, strict=True))
results = AgroClimateCalculator(data).calculate_all_parameters(begin, end)
print(format_results(results))
```

The calculator expects daily precipitation and potential evaporation in mm/day,
latent heat flux in W/m² (positive upward), soil moisture as a fraction, temperature
in °C, and relative humidity in %. ERA5 and CFS2 getter results follow these
contracts. The date arguments describe the interval selected by the caller; they
do not slice arrays without a time index. NaN propagates through numeric
summaries. A missing day interrupts a confirmed dry spell. These summaries do
not change the daily weather retrieval interface.
