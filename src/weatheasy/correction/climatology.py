"""Frozen cell/month climatology shared by correction training and inference."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .sources import DailyGridReader
from weatheasy.storage import open_dataset


if TYPE_CHECKING:
    import xarray as xr
    import zarr
    from numpy.typing import NDArray

    from .sources import Source
    from weatheasy.file_storage import FileStore


SCHEMA = 'cell_month_v1'
TEMP_FILES = ('climatology.npz', 'model.joblib', 'seasonal_bias_grid.npz', 'lats.npy', 'lons.npy')
PRECIP_FILES = (
    'climatology.npz',
    'model.joblib',
    'train_coords.npy',
    'log_dist_coast.npy',
    'lats.npy',
    'lons.npy',
    'seasonal.npz',
)


def _digest(directory: FileStore, name: str) -> str:
    digest = hashlib.sha256()
    with directory.open(name) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(directory: FileStore, files: tuple[str, ...]) -> None:
    """Publish hashes last, so interrupted retraining cannot mix old and new files."""
    manifest = {
        'schema': SCHEMA,
        'files': {name: _digest(directory, name) for name in files},
    }
    with directory.write_atomic('manifest.json') as stream:
        stream.write(json.dumps(manifest, sort_keys=True).encode('utf-8'))


class ModelArtifacts:
    """Check each file against the published manifest before decoding its bytes."""

    def __init__(self, directory: FileStore, files: tuple[str, ...]) -> None:
        self.directory = directory
        try:
            with directory.open('manifest.json') as stream:
                manifest = json.load(stream)
        except FileNotFoundError as exc:
            msg = f'{directory.root}: missing correction manifest; retrain'
            raise ValueError(msg) from exc
        if manifest.get('schema') != SCHEMA or set(manifest.get('files', {})) != set(files):
            msg = f'{directory.root}: incompatible correction artifacts; retrain'
            raise ValueError(msg)
        self.hashes: dict[str, str] = manifest['files']

    def open(self, name: str) -> io.BytesIO:
        msg = f'{self.directory.root}/{name}: incomplete or modified correction artifacts; retrain'
        try:
            with self.directory.open(name) as stream:
                payload = stream.read()
        except FileNotFoundError as exc:
            raise ValueError(msg) from exc
        if hashlib.sha256(payload).hexdigest() != self.hashes[name]:
            raise ValueError(msg)
        return io.BytesIO(payload)


@dataclass(frozen=True)
class Climatology:
    """Twelve calendar-month fields on the source's exact correction grid."""

    mean: NDArray[np.float32]
    wet_fraction: NDArray[np.float32] | None
    lats: NDArray[np.float32]
    lons: NDArray[np.float32]
    metadata: dict[str, str | int | float]

    def save(self, directory: FileStore) -> None:
        values: dict[str, Any] = {
            'mean': self.mean,
            'lats': self.lats,
            'lons': self.lons,
            'metadata': json.dumps(self.metadata, sort_keys=True),
        }
        if self.wet_fraction is not None:
            values['wet_fraction'] = self.wet_fraction
        with directory.open('climatology.npz', 'wb') as stream:
            np.savez_compressed(stream, **values)

    @classmethod
    def load(cls, artifacts: ModelArtifacts, source: Source, variable: str) -> Climatology:
        with (
            artifacts.open('climatology.npz') as stream,
            np.load(stream, allow_pickle=False) as data,
        ):
            metadata = json.loads(str(data['metadata']))
            if (
                metadata.get('schema') != SCHEMA
                or metadata.get('source') != source.name
                or metadata.get('variable') != variable
                or metadata.get('group_path') != source.group_path
                or metadata.get('scale')
                != (source.precip_to_mm if variable == source.precip_var else 1.0)
                or not isinstance(metadata.get('training_id'), str)
                or not isinstance(metadata.get('days_sha256'), str)
            ):
                msg = f'{artifacts.directory.root}: incompatible correction artifacts; retrain'
                raise ValueError(msg)
            mean = data['mean'].astype(np.float32)
            lats = data['lats'].astype(np.float32)
            lons = data['lons'].astype(np.float32)
            wet = data['wet_fraction'].astype(np.float32) if 'wet_fraction' in data else None
        shape = (12, len(lats), len(lons))
        if mean.shape != shape or (wet is not None and wet.shape != shape):
            msg = f'{artifacts.directory.root}: invalid cell/month climatology shape'
            raise ValueError(msg)
        if variable == source.precip_var and wet is None:
            msg = f'{artifacts.directory.root}: missing precipitation wet fraction; retrain'
            raise ValueError(msg)
        return cls(mean, wet, lats, lons, metadata)

    def require_grid(self, lats: NDArray, lons: NDArray) -> None:
        if not (np.array_equal(self.lats, lats) and np.array_equal(self.lons, lons)):
            msg = 'Correction climatology grid differs from prepared reanalysis; retrain'
            raise ValueError(msg)

    def sample(self, month: NDArray, lat_index: NDArray, lon_index: NDArray) -> NDArray:
        return self.mean[month - 1, lat_index, lon_index]

    def require_wet_fraction(self) -> NDArray[np.float32]:
        if self.wet_fraction is None:
            msg = 'Precipitation climatology has no wet fraction; retrain'
            raise ValueError(msg)
        return self.wet_fraction


def build_climatology(
    source: Source,
    root: zarr.Group,
    variable: str,
    scale: float,
    *,
    wet_threshold: float | None = None,
) -> Climatology:
    """Stream committed raw days, excluding missing cells from every denominator."""
    with open_dataset(root.store, source.path(root)) as raw:
        ds = source.subset(raw)
        climate = ClimatologyAccumulator(ds, scale, wet_threshold)
        reader = DailyGridReader(ds[variable])
        for i, day in enumerate(climate.days):
            climate.add(day, reader.read(i))
    return climate.finish(source, variable)


class ClimatologyAccumulator:
    """Accumulate raw daily grids in chronological order, optionally alongside sampling."""

    def __init__(self, ds: xr.Dataset, scale: float, wet_threshold: float | None) -> None:
        self.lats = ds.latitude.to_numpy().astype(np.float32)
        self.lons = ds.longitude.to_numpy().astype(np.float32)
        self.days = ds.time.to_numpy().astype('datetime64[D]')
        self.scale = scale
        self.wet_threshold = wet_threshold
        shape = (12, len(self.lats), len(self.lons))
        self.sums = np.zeros(shape, np.float64)
        self.counts = np.zeros(shape, np.int32)
        self.wets = np.zeros(shape, np.int32) if wet_threshold is not None else None

    def add(self, day: np.datetime64, grid: NDArray) -> None:
        month = int(str(day)[5:7]) - 1
        field = grid.astype(np.float64) * self.scale
        if self.wets is not None:
            field = np.maximum(field, 0)
        finite = np.isfinite(field)
        self.sums[month] += np.where(finite, field, 0)
        self.counts[month] += finite
        if self.wets is not None and self.wet_threshold is not None:
            self.wets[month] += finite & (field >= self.wet_threshold)

    def finish(self, source: Source, variable: str) -> Climatology:
        mean = np.full(self.sums.shape, np.nan, np.float32)
        np.divide(self.sums, self.counts, out=mean, where=self.counts > 0)
        wet_fraction = None
        if self.wets is not None:
            wet_fraction = np.full(self.sums.shape, np.nan, np.float32)
            np.divide(self.wets, self.counts, out=wet_fraction, where=self.counts > 0)
        metadata: dict[str, str | int | float] = {
            'schema': SCHEMA,
            'source': source.name,
            'group_path': source.group_path,
            'variable': variable,
            'scale': self.scale,
            'first_day': str(self.days[0]),
            'last_day': str(self.days[-1]),
            'day_count': len(self.days),
            'days_sha256': hashlib.sha256(self.days.astype('int64').tobytes()).hexdigest(),
        }
        return Climatology(mean, wet_fraction, self.lats, self.lons, metadata)
