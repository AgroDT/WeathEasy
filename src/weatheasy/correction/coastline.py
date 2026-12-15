"""Distance to GeoJSON shoreline segments on a spherical Earth."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


_EARTH_RADIUS_KM = 6371.0
_BATCH = 50_000


@dataclass(frozen=True)
class Coastline:
    sha256: str
    _tree: cKDTree

    @classmethod
    def load(cls, path: Path) -> Coastline:
        content = path.read_bytes()
        return cls(
            hashlib.sha256(content).hexdigest(),
            cKDTree(np.concatenate([_sample_line(line) for line in _read_lines(content)])),
        )

    def log_distances(self, lats: NDArray, lons: NDArray) -> NDArray[np.float32]:
        """Return log1p(distance in km) at broadcast-compatible coordinates."""
        latitudes, longitudes = np.broadcast_arrays(lats, lons)
        out = np.empty(latitudes.size, np.float32)
        for start in range(0, out.size, _BATCH):
            batch = slice(start, start + _BATCH)
            targets = _unit_vectors(latitudes.flat[batch], longitudes.flat[batch])
            chords, _ = self._tree.query(targets)
            km = 2 * _EARTH_RADIUS_KM * np.arcsin(np.minimum(chords / 2, 1))
            out[batch] = np.log1p(km)
        return out.reshape(latitudes.shape)


def _read_lines(content: bytes) -> list[NDArray[np.float64]]:
    document = json.loads(content)
    if not isinstance(document, dict) or document.get('type') != 'FeatureCollection':
        msg = 'Coastline must be a GeoJSON FeatureCollection'
        raise ValueError(msg)
    if 'crs' in document:
        msg = 'Export the coastline as RFC 7946 GeoJSON in WGS 84'
        raise ValueError(msg)
    records = document.get('features')
    if not isinstance(records, list) or not records:
        msg = 'Coastline must contain at least one line feature'
        raise ValueError(msg)

    lines = []
    for record in records:
        geometry = record.get('geometry') if isinstance(record, dict) else None
        if not isinstance(geometry, dict) or record.get('type') != 'Feature':
            msg = 'Coastline features must have a LineString or MultiLineString geometry'
            raise ValueError(msg)
        coordinates = geometry.get('coordinates')
        match geometry.get('type'):
            case 'LineString':
                lines.append(_line_coordinates(coordinates))
            case 'MultiLineString' if isinstance(coordinates, list) and coordinates:
                lines.extend(_line_coordinates(line) for line in coordinates)
            case _:
                msg = 'Coastline features must have a LineString or MultiLineString geometry'
                raise ValueError(msg)
    return lines


def _line_coordinates(line: object) -> NDArray[np.float64]:
    if not isinstance(line, list) or len(line) < 2:
        msg = 'Coastline lines must contain at least two positions'
        raise ValueError(msg)
    positions = []
    for position in line:
        if (
            not isinstance(position, list)
            or len(position) < 2
            or not all(type(value) in (float, int) for value in position[:2])
            or not (-180 <= position[0] <= 180 and -90 <= position[1] <= 90)
        ):
            msg = 'Coastline positions must contain finite WGS 84 longitude and latitude'
            raise ValueError(msg)
        positions.append(position[:2])
    return np.asarray(positions, dtype=np.float64)


def _sample_line(line: NDArray[np.float64]) -> NDArray[np.float64]:
    deltas = np.diff(line, axis=0)
    dlon = deltas[:, 0]
    crosses_seam = abs(dlon) > 180
    dlon[crosses_seam] -= np.sign(dlon[crosses_seam]) * 360
    # The sum of both angular changes bounds path length, even near the poles.
    # Taking one sample per kilometre bounds sampling error to half a kilometre.
    length = _EARTH_RADIUS_KM * np.deg2rad(np.abs(deltas).sum(axis=1))
    steps = np.maximum(1, np.ceil(length).astype(np.intp))
    segment = np.repeat(np.arange(len(steps)), steps)
    offsets = np.cumsum(steps) - steps
    fractions = (np.arange(segment.size) - offsets[segment]) / steps[segment]
    samples = line[segment] + fractions[:, None] * deltas[segment]
    positions = np.vstack((samples, line[-1]))
    return _unit_vectors(positions[:, 1], positions[:, 0])


def _unit_vectors(lats: NDArray, lons: NDArray) -> NDArray[np.float64]:
    lat, lon = np.deg2rad(lats, dtype=np.float64), np.deg2rad(lons, dtype=np.float64)
    cross_section = np.cos(lat)
    return np.column_stack((cross_section * np.cos(lon), cross_section * np.sin(lon), np.sin(lat)))
