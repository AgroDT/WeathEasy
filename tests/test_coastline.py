import json
from pathlib import Path

import numpy as np
import pytest

from weatheasy.correction.coastline import Coastline


def _write_geometry(tmp_path: Path, geometry: dict) -> Path:
    path = tmp_path / 'coastline.geojson'
    path.write_text(
        json.dumps(
            {
                'type': 'FeatureCollection',
                'features': [{'type': 'Feature', 'properties': {}, 'geometry': geometry}],
            }
        )
    )
    return path


def test_distance_to_geojson_line_at_antimeridian(tmp_path: Path):
    source = _write_geometry(
        tmp_path, {'type': 'LineString', 'coordinates': [[170, 65], [-170, 65]]}
    )
    coastline = Coastline.load(source)
    distances = np.expm1(
        coastline.log_distances(np.array([65, 65, 66, 65]), np.array([180, -180, -180, 0]))
    )
    # The midpoint lies on the 65° parallel. Going one degree north from it is 111.2 km.
    np.testing.assert_allclose(distances[:3], [0, 0, 111.2], atol=0.5)
    assert distances[3] > 5000


def test_distance_to_multiline_at_pole(tmp_path: Path):
    source = _write_geometry(
        tmp_path,
        {'type': 'MultiLineString', 'coordinates': [[[0, 80], [0, 89]], [[30, 0], [30, 1]]]},
    )
    coastline = Coastline.load(source)
    distances = np.expm1(coastline.log_distances(np.array([90, 90, 90]), np.array([0, 45, -90])))
    np.testing.assert_allclose(distances, [111.2] * 3, atol=0.1)


@pytest.mark.parametrize(
    'geometry',
    [
        {'type': 'Polygon', 'coordinates': [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        {'type': 'LineString', 'coordinates': [[37, 55], [37, float('nan')]]},
        {'type': 'LineString', 'coordinates': [[37, 55], [181, 55]]},
    ],
)
def test_loading_rejects_non_coastline_geometry(tmp_path: Path, geometry: dict):
    with pytest.raises(ValueError, match='Coastline'):
        Coastline.load(_write_geometry(tmp_path, geometry))
