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

The base package supports local queries of prepared weather data, CMIP6
preparation, and DEM preparation. Install extras for the workflows you use:

| Extra        | Enables                                                                      |
| ------------ | ---------------------------------------------------------------------------- |
| `s3`         | S3 access for weather data, DEM, model artifacts, station inputs and results |
| `web`        | The API launched with `uvicorn weatheasy.web:create_app --factory`           |
| `prepare`    | CFS2 GRIB decoding and ERA5 downloads through CDS                            |
| `correction` | Training and applying bias correction models                                 |
| `emdna`      | Interpolation of station observations                                        |

For example, querying S3 through the web API needs `s3,web`, while downloading
CFS2 or ERA5 into S3 needs `s3,prepare`:

```sh
python3 -m pip install 'weatheasy[s3,web]'
python3 -m pip install 'weatheasy[s3,prepare]'
```

Reading prepared CFS2 and ERA5 data does not require `prepare`. Applying an
existing model requires `correction`, but does not require `prepare`. Add `s3`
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
sources. Reading ERA5 requires no CDS credentials.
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

| Command                                                                                                                | Required extra for local data |
| ---------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| `query`, `list-vars`, `download cmip6`, `agro point`, `agro compare`                                                   | Base package                  |
| `download cfs2`, `download era5`                                                                                       | `prepare`                     |
| `correction train`, `correction evaluate`, `correction apply`, `correction prepare-dem`, `correction prepare-stations` | `correction`                  |
| `download cfs2 --artifacts ...`, `download era5 --artifacts ...`                                                       | `prepare` and `correction`    |
| `emdna temperature`, `emdna precipitation`                                                                             | `emdna`                       |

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
python3 -m weatheasy list-vars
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

Each source uses its own Zarr v3 store. Within it, CFS2 has
`reanalysis/{flx,pgb}`, `forecast/{flx,pgb}`, `reanalysis/correction/<FIELD>` and
`forecast/correction/<FIELD>`;
ERA5 has `daily` and `correction/<FIELD>`; CMIP6 has one group per variable.
Source metadata such as CFS2’s `updated` and ERA5’s `request_bbox` live at the
store root.

Prepared data uses Zarr v3. Before writing, rioxarray adds CF CRS and coordinate
metadata, including the product's sphere/ellipsoid parameters and WKT in
`spatial_ref`. GRIB decoding remains with cfgrib/ecCodes: Gaussian latitude
coordinates are preserved without resampling or an invented affine GeoTransform.
Open with `decode_coords="all"` to restore the grid mapping and use `.rio.crs`
after importing rioxarray.

Loaders take CRS, units and variable semantics from each product's specification,
without rejecting files for different descriptive metadata. CFS2 and ERA5-Land use
the model sphere with radius 6,371,229 m; CMIP6 and CopDEM use EPSG:4326. Actual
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
CFS2 reanalysis and corrections, and CMIP6; CFS2 forecasts use `(64, 32, 32)`.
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
publication removes the backup. Repaired data mark each affected reanalysis
correction as stale; the next `correction apply cfs2` recomputes its
tail from the earliest repaired date, preserving the preceding history.
Correction reads source time chunks in spatial tiles into temporary memory-mapped
files, runs the existing daily models, and writes the resulting time block.
Temporary disk holds both raw and corrected fields for the current source block.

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
downloader clears the root `updated` attribute, deletes the existing `forecast`
subtree and publishes each grid in one pass. It restores `updated` only after
both grids finish successfully. Reanalysis is retained.

**CFS2 data can be unavailable during replacement.** If publication fails,
readiness remains unset until a subsequent download command completes successfully.
There are no forecast generations or reader snapshots: requests and already-open
xarray datasets are not protected against concurrent replacement. Coordinate
external jobs and direct readers to avoid this window; publication is not an
atomic multi-object transaction on S3.

## Daily bias correction

`correction train SOURCE` trains all seven models by default. Use `--only` to
select one model for training, application or automatic correction after download.

| Model  | Station column | Output     | Unit        |
| ------ | -------------- | ---------- | ----------- |
| temp   | temperature    | TMP_corr   | °C          |
| precip | precipitation  | PRATE_corr | mm/day      |
| tmin   | Tmin_C         | TMIN_corr  | °C          |
| tmax   | Tmax_C         | TMAX_corr  | °C          |
| wind   | wind_spd_ms    | WIND_corr  | m/s at 10 m |
| rh     | rh_pct         | RH_corr    | %           |
| dpt    | dewpoint_C     | DPT_corr   | °C          |

Each source has its own set of models. Before pairing observations with
reanalysis data, check that station dates refer to the same UTC daily window.
For GHCN minimum and maximum temperatures, verify the observation window from
station metadata before using the reported date.

ERA5-Land uses the daily grid. WeathEasy averages hourly 2 m dew points
(`DPT`) and the vapour pressures (`EA`) calculated from them. CFSv2 uses the
PGB grid for relative humidity and FLX for the other six models. For each of
the four daily FLX samples, WeathEasy computes wind speed from the two wind
components and derives vapour pressure and dew point from specific humidity,
using surface pressure as an approximation for pressure at 2 m. It then
averages the derived values over the day.

### Seasonal model training and validation

The five seasonal models (`tmin`, `tmax`, `wind`, `rh`, `dpt`) train on
2000–2019 and validate on 2020–2025 by default. Override the inclusive dates
with `--train-begin`, `--train-end`, `--test-begin` and `--test-end`.
The CFSv2 downloader starts on 1 April 2011. For a CFSv2-only archive, use
`--train-begin 2012-01-01` for the first full year. To include 2000–2010,
prepare a combined CFSR/CFSv2 archive separately in the `cfs2` layout.
Check field definitions, units, sampling times and grids before combining
the products.

The model learns the residual (station observation minus reanalysis) using
gradient boosting. Its inputs are the raw daily value and the sine and cosine
of the day-of-year angle. Each station has equal total training weight
regardless of its observation count.
The JSON quality report compares raw values, a monthly bias correction and the
model on the same station-days. It reports MAE, RMSE and mean bias overall
and by month. Publication requires paired data in every training and
validation year. On the validation set, the model must reduce absolute mean
bias without increasing MAE relative to the raw data.

### Training and applying models

```sh
weatheasy correction train era5 --only wind --store ./era5.zarr \
    --stations ./stations.parquet --artifacts ./models
weatheasy correction apply era5 --only wind --store ./era5.zarr --artifacts ./models
```

`correction apply` processes all published models by default. Each field has
its own commit marker and model ID. A changed model rebuilds its field, and
repaired source dates invalidate the corresponding correction tail.
Passing `--artifacts` to `download era5` or `download cfs2` runs the same
application step after ingest. Supply `--dem` whenever temp or precip is selected.
Use `agro point` and `agro compare` for [agroclimate summaries](#agroclimate-summaries).

## Terrain for bias correction

The correction workflow reads a native-resolution source elevation Zarr directly,
without building a common intermediate DEM. Both preparation commands require
an explicit `--dem-source`.
The source options shared by both preparation commands are:

| Option               | Default                                 |
| -------------------- | --------------------------------------- |
| `--dem-source`       | Required                                |
| `--dem-elevation`    | `elevation`                             |
| `--dem-x`            | `x`                                     |
| `--dem-y`            | `y`                                     |
| `--dem-headers-file` | None; JSON file of HTTP request headers |

Pass a local Zarr path, an S3 URI or an HTTP(S) Zarr URL. Specify the variable and coordinate
names if they differ from the defaults above. Preparation supports EPSG:4326 sources with monotonic
coordinates in either direction; coordinate spacing comes from the dataset.
CRS comes from dataset metadata. If CRS metadata is absent, the source is assumed
to use EPSG:4326 (WGS84). Other declared coordinate reference systems are rejected;
preparation does not reproject coordinates.

You can use our public Copernicus DEM GLO-90 Zarr over HTTPS with either preparation
command. The HTTPS source is available without S3 credentials.

```sh
weatheasy correction prepare-stations --stations ./stations.parquet \
    --dem-source https://s3.esoil.ru/datasets/copernicus-dem-90m.zarr \
    --output ./stations-terrain.parquet
```

`prepare-stations` reads each required elevation chunk once per run, including
neighbors needed for the two slope components. If a connection drops, a read
times out, or the server returns HTTP 408, 429, 500, 502, 503 or 504, it retries
only the affected chunk after 1, 2 and 4 seconds. Chunk indices in diagnostics
follow increasing latitude and longitude, starting at zero.

For HTTP(S), `--dem-headers-file` reads a JSON object of string headers, for example
`{"Authorization": "Bearer TOKEN"}` in `/run/secrets/dem-headers.json`. Supply
only the file path on the command line. Basic authorization headers and custom
headers such as `X-API-Key` are also supported. These headers apply only to source
DEM reads, independently of S3 settings for weather and output stores:

```sh
weatheasy correction prepare-stations --stations ./stations.parquet \
    --output ./stations-terrain.parquet --dem-source https://example.org/dem.zarr \
    --dem-headers-file /run/secrets/dem-headers.json
```

Without an explicit `Authorization` header, HTTP(S) reads also use standard
`.netrc` credentials (or the file selected by `NETRC`) and environment proxy settings.
An explicit authorization header takes precedence over `.netrc` and disables
environment-derived HTTP authentication and proxy settings for that source.

For the [Earth Data Hub GLO-90 dataset](https://earthdatahub.destine.eu/collections/copernicus-dem/datasets/GLO-90),
[create an API key](https://earthdatahub.destine.eu/getting-started) and use Basic auth
with username `edh` and the key as the password. Place credentials in `.netrc`:

```text
machine data.earthdatahub.destine.eu
login edh
password YOUR_API_KEY
```

Then run:

```sh
weatheasy correction prepare-dem era5 --store ./era5.zarr --output ./era5-terrain.zarr \
    --dem-source https://data.earthdatahub.destine.eu/copernicus-dem/GLO-90-v0.zarr \
    --dem-elevation dsm --dem-x lon --dem-y lat
```

The same source and authentication arguments work with `correction prepare-stations`.

Prepare one terrain Zarr per corrected weather source, and station terrain
features separately:

```sh
weatheasy correction prepare-dem era5 --store ./era5.zarr \
    --dem-source ./source-dem.zarr --output ./era5-terrain.zarr
weatheasy correction prepare-dem cfs2 --store ./cfs2.zarr \
    --dem-source ./source-dem.zarr --output ./cfs2-terrain.zarr
weatheasy correction prepare-stations --stations ./stations.parquet \
    --dem-source ./source-dem.zarr --output ./stations-terrain.parquet
weatheasy correction train era5 --store ./era5.zarr \
    --stations ./stations-terrain.parquet --coastline ./coastline.geojson \
    --artifacts ./models
weatheasy correction apply era5 --store ./era5.zarr \
    --dem ./era5-terrain.zarr --artifacts ./models
```

For CFSv2, pass the same `--bbox NORTH WEST SOUTH EAST` to
`correction prepare-dem` and `correction train` to select the correction region
in WGS84 degrees. A west bound greater than the east bound selects an interval
across the antimeridian. When omitted, the region covers the full prepared
reanalysis grid. Reanalysis and forecast correction use the grid saved in
the models, which must match the prepared terrain. Changing the region requires
retraining affected models and preparing matching terrain for temp and precip.

```sh
weatheasy correction prepare-dem cfs2 --store ./cfs2.zarr --bbox 82 19 41 -160 \
    --dem-source https://s3.esoil.ru/datasets/copernicus-dem-90m.zarr \
    --output ./cfs2-terrain.zarr
weatheasy correction train cfs2 --store ./cfs2.zarr --bbox 82 19 41 -160 \
    --train-begin 2012-01-01 \
    --stations ./stations-terrain.parquet --coastline ./coastline.geojson \
    --artifacts ./models
weatheasy correction apply cfs2 --store ./cfs2.zarr \
    --dem ./cfs2-terrain.zarr --artifacts ./models
```

The source DEM must cover all selected weather cells. The public Copernicus DEM
example spans approximately 85°S to 84°N, so a global CFSv2 grid needs a DEM
that also covers the poles.

Precipitation training requires a local `--coastline` file, including when
training all models. Supply an RFC 7946 GeoJSON FeatureCollection
with `LineString` or `MultiLineString` features in WGS 84 longitude and latitude.
Include only the shorelines you want to use, including any selected inland
seas. Training calculates distance at the station locations and saves the
distance feature on the model grid with the coastline file's SHA-256 digest.
Application uses the saved feature. Temperature-only training works without a coastline file.

Weather preparation averages elevation over each correction cell using spherical
area weights and computes slopes on that surface. Global longitude sources wrap
cells across the antimeridian. Native nodata values contribute zero elevation,
preserving the existing ocean policy; missing coordinate coverage is an error
during preparation. Its Zarr v3 output contains `elevation`,
`slope_we`, `slope_sn` and weather-grid coordinates, with spatial chunks up to
320 x 320 and consolidated metadata. Station preparation preserves observation
columns and attaches elevation and local slopes from native-resolution terrain.
Both commands read source terrain in spatial windows instead of loading the
entire source dataset. Existing outputs require explicit `--overwrite`.

Temperature and precipitation share the prepared terrain from `correction apply --dem`.
Its grid must match the models. For these two models the station Parquet must
contain `elevation`, `slope_we` and `slope_sn`. Training reads these station features
without opening a terrain grid.

Use `weatheasy correction --help` to list all correction commands.
Use `weatheasy correction train --help` to list sources and
`weatheasy correction train cfs2 --help` to see options for CFSv2. The same
pattern applies to `prepare-dem`, `evaluate` and `apply`. Argument defaults are included in
command help automatically. Application date bounds (`--begin` and `--end`)
are inclusive; omitting them processes all pending committed weather days.

The model directory accepts a local path or S3 URI. Each
`<source>/<model>/` contains `model.joblib` and `manifest.json`. Terrain models
also store NumPy grids. Rejected seasonal models go into `candidate/` with
a separate report section, preserving the active model. Application
reads these files directly through a filesystem; a downloaded local model bundle
is unnecessary. Manifests are published after all files and validate their hashes
before correction starts. Coordinate retraining and application to avoid reading
a model while its files are being replaced. Station Parquet files accept local
paths or S3 URIs.

### CFS2 forecast correction

The CFS2 forecast has no station-matched history, so it is corrected with the
CFS2 reanalysis models, which remove the systematic reanalysis-versus-station
error. Forecast fields use the T126 Gaussian grid, while the reanalysis models use
the regular 0.5° grid. The forecast is therefore linearly interpolated onto the
reanalysis grid. Forecast correction covers only `TMP` and `PRATE`. Each
`forecast/correction/<FIELD>` uses the grid of the corresponding
`reanalysis/correction/<FIELD>`. Forecast-specific drift with lead time is not modelled.

The forecast is replaced on every download, so its correction is rebuilt as a
whole. Pass the model directory and DEM to the download to correct each new
forecast right after it is published:

```sh
weatheasy download cfs2 --store s3://weatheasy/cfs2.zarr \
    --artifacts s3://weatheasy/models --dem s3://weatheasy/cfs2-terrain.zarr
```

`weatheasy correction apply cfs2` also rebuilds the forecast correction when it is
missing, belongs to an earlier forecast issue or to other models. This covers the
Helm update job, which runs `correction apply` after the download. The group's
`forecast_updated` attribute names the forecast issue. Readers return
`TMP_corr`/`PRATE_corr` for forecast days only when it equals the root `updated`
marker; until the correction is rebuilt, forecast days have NaN corrected values.

### Training on CPU

`correction train` accepts two independent controls. Both default to `auto`.

- `--threads N` sets the number of threads per XGBoost model and the OpenMP
  thread limit for the five seasonal models. Automatic selection uses up to
  eight physical cores as reported by joblib, subject to detected CPU limits.
- `--jobs N` allows up to N concurrent station folds for temperature and
  precipitation. The default runs one fold at a time to limit peak memory.
  With automatic threads, concurrent folds divide the available CPU budget,
  with a minimum of one thread and a maximum of eight per fold. Explicit
  thread counts take precedence. Choose the product of jobs and threads
  with the host's CPU and memory limits in mind.

The final fits and the seasonal models run sequentially. `--cv-folds 0` skips
station cross-validation. Neither option changes the thread settings stored
for XGBoost inference. For example, to run two folds with four threads each:

```sh
weatheasy correction train era5 --only temp --store ./era5.zarr \
    --stations ./stations.parquet --threads 4 --jobs 2
```

See [CPU training benchmarks](docs/training-cpu.md) for measurements and
reproduction commands.

### Correction quality report

Training also writes a quality report: `<source>/quality_report.json` for each
source and one readable `quality_report.md` at the model directory root, which
combines every trained source. Retraining one corrector with `--only` replaces only
its section and clears the corresponding forecast check, if present.

- **Temperature and precipitation (ERA5-Land and CFSv2):** station-grouped cross-validation
  (`--cv-folds`, default 5). Each station is scored by models trained without it.
  Its seasonal features are interpolated from the other stations, as at inference.
  The report shows raw and corrected bias, MAE, RMSE and correlation, overall and
  by month. For precipitation it adds wet-day fraction, POD, FAR, CSI, HSS (1 mm
  threshold) and the ratio of totals. Cross-validation retrains the models once
  per fold; `--cv-folds 0` skips it.
- **Seasonal models:** validation by year range, with separate candidate sections.

Run the CFSv2 forecast consistency check whenever a new forecast is available.

```sh
weatheasy correction evaluate cfs2 --store ./cfs2.zarr \
    --dem ./cfs2-terrain.zarr --artifacts ./models
```

The command updates the JSON and Markdown reports for the published temperature
and precipitation models. Use `--only temp` or `--only precip` to check one model.
It reads the terrain from `prepare-dem` and requires no station data or retraining.
For each forecast month, the report compares the mean change the models make to
the current forecast (every seventh day) with the change they make to the
reanalysis in the same calendar month of the latest year. Forecast errors cannot
be measured here because past forecasts are not kept.

Library training receives enriched station observations as a `pandas.DataFrame`;
reading the Parquet file belongs to the CLI. Training CLI inputs require
`station_id`, `lat`, `lon`, `date` and the selected station columns listed above.
Calendar columns `year`/`month`/`day` are supported by the library API, but the
training CLI requires `date`. Create a prepared `FileStore` with
`weatheasy.file_storage.get_file_store` for model artifacts and pass it to training
or correction. The correction CLI shares one synchronous S3 filesystem with an
asynchronous adapter for weather and DEM Zarr access, reusing the same S3 client.
Other callers can supply their filesystem when resolving S3 artifact directories.

Create source and prepared terrain `Store` instances with
`weatheasy.storage.get_store`. Direct xarray consumers can open prepared terrain
with `xr.open_zarr(store, consolidated=True, chunks=None, decode_coords="all")`.

## AquaCrop weather

Read prepared ERA5-Land data and calculate daily reference evapotranspiration:

```python
from datetime import date

import zarr

from weatheasy.aquacrop_adapter import get_weather_data

weather = get_weather_data(
    root=zarr.open_group("./data", mode="r"),
    latitude=55.75,
    longitude=37.62,
    altitude=156,  # metres above sea level
    start=date(2020, 6, 1),
    end=date(2020, 6, 30),  # inclusive
    use_corrected=True,
)
```

The result is a NumPy record array with `tmin`, `tmax` (°C), `pr` and `et0`
(mm/day). The adapter reads existing data and computes ET0 in memory. It requires
no training dependencies. Corrected mean temperature and precipitation are selected
independently when their arrays exist; otherwise the raw variable is used.
Missing values within an existing corrected array remain missing. Set
`use_corrected=False` to select both raw variables.

Temperature and precipitation models include a frozen monthly climatology. They remain valid
through ordinary daily appends to the raw Zarr store. If the raw store is deleted
and recreated, retrain both temperature and precipitation models before applying
correction, even when the dates and coordinates are unchanged.

ET0 uses the daily [FAO-56 equations](https://www.fao.org/4/x0490e/x0490e08.htm),
with the selected `TMP_corr`/`TMP` as its mean temperature instead of the standard
`(Tmin + Tmax)/2`. Tmin/Tmax remain raw for output and radiation calculations.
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

Run the complete test suite with all optional dependencies and show reasons for
any skipped tests:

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

### EMDNA station interpolation

Install `weatheasy[emdna]` and run either processor independently:

```sh
weatheasy emdna temperature stations.parquet -o temperature-results
weatheasy emdna precipitation stations.parquet -o precipitation-results
```

Station Parquet, ERA5 input directory, and output directory accept local paths or
`s3://` URIs. S3 locations share one filesystem client within the command. For example:

```sh
weatheasy emdna temperature s3://weatheasy/stations.parquet \
    -o s3://weatheasy/emdna-temperature --era5 s3://weatheasy/era5-daily
```

Library processors receive station observations as a `pandas.DataFrame`, optional
ERA5 data as an `xarray.Dataset`, and a prepared `FileStore` for the output directory.
Observations accept `date` or the `year`/`month`/`day` columns; inputs remain owned
by the caller. The CLI reads Parquet and processes one ERA5 month at a time.
Remote NetCDF inputs are staged on the job's local temporary disk for reading;
each monthly file is reused across its dates and removed when the month finishes.

Optional positional `BEGIN END` dates (ISO format) limit the period. Without them,
the command processes new observation dates after the latest completed output.
The observations require `station_id`, `lat`, `lon`, `date` (or `year`, `month`,
`day`), and either `temperature` (°C) or `precipitation` (mm/day). Optional elevation and slope columns
retain the donor's name matching. The output grid covers 19–180° E, 41–82° N at
0.1° resolution; observations outside this region are excluded.

`--era5 DIR` accepts the existing daily NetCDF contract: files matching
`*YYYYMM*daily.nc`, coordinate `date`, spatial coordinates `latitude`/`longitude`,
and `t2m_mean` (°C), `tp` (m/day), or `precipitation` (mm/day). These files are a
separate input from the hourly download cache and the application's Zarr store.
Only an exact date is used. Missing dates produce a warning and station-only
results; missing ERA5 cells preserve the station estimate and precipitation
probability. Available cells retain the donor's station/ERA5 blend.

Each completed day's NPZ contains the donor output fields plus each ensemble
member's random-field state and the random-generator state. A local result uses
a temporary file in the output directory and atomic replacement. S3 publishes
the complete object after writing finishes; restart state and results are
published together. Repeating the command skips completed dates and resumes
with their state. A failed write or insufficient station count stops the sequence, so the
unfinished day remains retryable. Old donor NPZ files without restart state
cannot resume a new sequence; use a fresh output directory. Use a single writer
per output directory and keep its grid and ensemble size unchanged.

The climatology is rebuilt from the provided CSV on each invocation; existing
outputs are not recalculated when observations change. Temporal state follows
successive processed dates, including gaps in observation dates. Target elevation
and slopes remain zero pending DEM integration. The donor precipitation
cross-correlation formula is preserved (including its reuse of prior state when
`trange_scrf` is supplied); the CLI does not supply that optional field. Processing
the full grid and ensemble holds arrays in memory; no Dask execution is provided.

### Daily retrieval and precipitation units

A date interval returns one row for **each day**, including both endpoints.
Unavailable days remain missing (`NA` in CSV, `null` in JSON, `NaN` in Python).
Hourly interpolation and weekly, monthly, yearly, or full-period weather
aggregation are not provided in this version.

The public Python getters, CLI CSV, and HTTP responses return precipitation in
**mm/day** for every source: CFS2/ERA5 `PRATE`, CMIP6 `pr`, and `PRATE_corr`.
This changes the numeric units of uncorrected precipitation returned by earlier
versions. Consumers must no longer multiply getter results by 86400 or 21600.
Column names, requested column order, and response shapes are unchanged.

Native Zarr arrays retain their source units: CFS2 `PRATE` is the sum of four
six-hour rates (multiply by 21600 for mm/day); ERA5 `PRATE` and CMIP6 `pr` are
rates (multiply by 86400). Corrected precipitation is already mm/day. Direct
xarray/Zarr consumers must account for this difference from public retrieval.
Other units retain their existing source contracts: CMIP6 temperature is K,
CFS2/ERA5 temperature is °C; CFS2 pressure is Pa, ERA5 pressure is hPa.

### Agroclimate summaries

Both commands calculate summaries on demand from a prepared `era5` or `cfs2`
store and print JSON. Dates are inclusive. The store does not retain the results.

#### Point summaries

```sh
weatheasy agro point era5 --store ./era5.zarr 2020-01-01 2020-12-31 56.9 35.9 \
    --corrected --altitude 150 --gdd-base 5
```

Coordinates are latitude followed by longitude in WGS84 degrees. By default,
the command uses original data. With `--corrected`, it uses available
corrections at the point. Check `coverage` for each field's source and count
of valid days, and compare that count with `expected_days`.

The HTTP endpoints `GET /era5/agroclimate` and `GET /cfs2/agroclimate` take
`lat`, `lon`, `begin` and `end`. Optional query parameters are `corrected`
(default `false`), `altitude` and `gdd_base`.

Supply elevation in metres above sea level with `--altitude` for mean daily
FAO-56 reference evapotranspiration (`ET0_AVG`). Supply a base temperature
in °C with `--gdd-base` for growing degree days (`GDD`). The calculation sums
`max(0, (TMIN + TMAX) / 2 - base)` over the interval. Crop models may use
different thermal time calculations.

#### Area-weighted comparison across Russia

```sh
weatheasy agro compare era5 --store ./era5.zarr 2000-01-01 2019-12-31 \
    --boundary ./russia.geojson --dem ./era5-terrain.zarr --gdd-base 5
```

Choose **exactly 20 calendar years** covered by the archive. Supply a WGS84
GeoJSON boundary with `Polygon` or `MultiPolygon` geometries. Split polygons
that cross the antimeridian at 180°. For a national result, the source grids
must cover Russia on both sides of the antimeridian.

The command selects cells whose centres lie inside the boundary. For each
metric it compares original and corrected summaries over the same period
and cells, weighting by cell area. It reports both means, the mean, standard
deviation and RMSE of the differences (corrected minus original), and cell
counts. Fields without a correction retain their original summary.
`area_coverage` is the fraction of the polygon area **within the stored grid**
used in the comparison. A value of 1 can therefore describe a regional store.

Use `--gdd-base` for GDD and `--dem` for ET0. The DEM must be a prepared
elevation Zarr on the weather grid. For CFSv2 ET0, each FLX cell uses relative
humidity from the nearest PGB node.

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
    root=root,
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
