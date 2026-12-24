import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


CHART = Path(__file__).resolve().parents[1] / 'charts' / 'weatheasy'


def render(tmp_path: Path, values: dict) -> subprocess.CompletedProcess[str]:
    helm = shutil.which('helm')
    if helm is None:
        pytest.skip('Helm is not installed')
    config = tmp_path / 'values.yaml'
    config.write_text(yaml.safe_dump(values))
    return subprocess.run(  # noqa: S603
        [helm, 'template', 'test', str(CHART), '-f', str(config)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_era5_only_chart_connects_one_store_without_jobs(tmp_path: Path):
    result = render(tmp_path, {'sources': {'era5': {'store': 's3://weather/era5.zarr'}}})
    assert result.returncode == 0, result.stderr
    manifests = list(yaml.safe_load_all(result.stdout))
    assert not any(m['kind'] == 'CronJob' for m in manifests)
    api = next(m for m in manifests if m['kind'] == 'Deployment')
    env = api['spec']['template']['spec']['containers'][0]['env']
    stores = {v['name']: v['value'] for v in env if v['name'].startswith('WEATHEASY__SOURCES__')}
    assert stores == {'WEATHEASY__SOURCES__ERA5__STORE': 's3://weather/era5.zarr'}
    assert not api['spec']['template']['spec']['containers'][0].get('envFrom')


@pytest.mark.parametrize('cache', [None, 's3://weather/raw', '/data/raw'])
def test_update_jobs_use_their_own_stores_and_credentials(tmp_path: Path, cache: str | None):
    values = {
        'sources': {
            'cfs2': {
                'store': 's3://cfs/weather.zarr',
                'update': {'enabled': True},
            },
            'era5': {
                'store': 's3://era/weather.zarr',
                'update': {
                    'enabled': True,
                    'bbox': [56, 37, 55, 38],
                    'envFrom': [{'secretRef': {'name': 'cds'}}],
                },
            },
            'cmip6': {'store': 's3://climate/weather.zarr'},
        }
    }
    if cache is not None:
        values['downloadCache'] = cache
    result = render(tmp_path, values)
    assert result.returncode == 0, result.stderr
    jobs = [m for m in yaml.safe_load_all(result.stdout) if m['kind'] == 'CronJob']
    assert {j['metadata']['name'] for j in jobs} == {'test-weatheasy-cfs2', 'test-weatheasy-era5'}
    for job in jobs:
        source = job['metadata']['name'].rsplit('-', 1)[1]
        if source == 'era5':
            assert job['spec']['schedule'] == '0 6 * * *'
            assert job['spec']['concurrencyPolicy'] == 'Forbid'
        spec = job['spec']['jobTemplate']['spec']['template']['spec']
        assert not spec.get('initContainers')
        (container,) = spec['containers']
        assert container['command'] == ['weatheasy']
        args = container['args']
        assert args[:2] == ['download', source]
        assert args[args.index('--store') + 1] == values['sources'][source]['store']
        assert args[args.index('--download-cache') + 1] == (
            cache if cache is not None else '/var/lib/weatheasy/downloads'
        )
        assert args[args.index('--work-dir') + 1] == '/var/lib/weatheasy'
        if source == 'era5':
            assert '--reanalysis-recheck-days' not in args
            index = args.index('--bbox')
            assert args[index + 1 : index + 5] == ['56', '37', '55', '38']
        else:
            assert '--bbox' not in args
            assert args[args.index('--reanalysis-recheck-days') + 1] == '30'
        assert container.get('envFrom', []) == (
            [{'secretRef': {'name': 'cds'}}] if source == 'era5' else []
        )


@pytest.mark.parametrize(
    'values',
    [
        {'sources': {'era5': {'update': {'enabled': True}}}},
        {'sources': {}},
    ],
)
def test_chart_rejects_missing_required_store(tmp_path: Path, values: dict):
    result = render(tmp_path, values)
    assert result.returncode != 0
    assert 'values' in result.stderr


def test_update_only_chart_needs_no_other_sources(tmp_path: Path):
    result = render(
        tmp_path,
        {
            'api': {'enabled': False},
            'sources': {
                'cfs2': {'store': 's3://weather/cfs2.zarr', 'update': {'enabled': True}},
            },
        },
    )
    assert result.returncode == 0, result.stderr
    manifests = list(yaml.safe_load_all(result.stdout))
    assert not any(m['kind'] == 'Deployment' for m in manifests)
    assert len([m for m in manifests if m['kind'] == 'CronJob']) == 1


@pytest.mark.parametrize('days', [0, 45])
def test_cfs2_download_uses_configured_recheck_window(tmp_path: Path, days: int):
    result = render(
        tmp_path,
        {
            'sources': {
                'cfs2': {
                    'store': 's3://weather/cfs2.zarr',
                    'update': {
                        'enabled': True,
                        'reanalysisRecheckDays': days,
                    },
                }
            },
        },
    )
    assert result.returncode == 0, result.stderr
    job = next(m for m in yaml.safe_load_all(result.stdout) if m['kind'] == 'CronJob')
    spec = job['spec']['jobTemplate']['spec']['template']['spec']
    args = spec['containers'][0]['args']
    assert args[args.index('--reanalysis-recheck-days') + 1] == str(days)


def test_working_downloads_use_existing_pvc_without_extra_jobs(tmp_path: Path):
    result = render(
        tmp_path,
        {
            'downloadCache': 's3://weather/raw',
            'workVolume': {'existingClaim': 'weather-work'},
            'sources': {'era5': {'store': 's3://weather/era5', 'update': {'enabled': True}}},
        },
    )
    assert result.returncode == 0, result.stderr
    manifests = list(yaml.safe_load_all(result.stdout))
    jobs = [m for m in manifests if m['kind'] == 'CronJob']
    assert len(jobs) == 1
    spec = jobs[0]['spec']['jobTemplate']['spec']['template']['spec']
    work = next(v for v in spec['volumes'] if v['name'] == 'work')
    assert work == {'name': 'work', 'persistentVolumeClaim': {'claimName': 'weather-work'}}
    container = spec['containers'][0]
    assert {'name': 'work', 'mountPath': '/var/lib/weatheasy'} in container['volumeMounts']


@pytest.mark.parametrize('prefix', ['', '/api'])
def test_api_prefix_configures_proxy_and_app_without_changing_probes(tmp_path: Path, prefix: str):
    result = render(
        tmp_path,
        {
            'api': {'rootPath': prefix},
            'sources': {'cfs2': {'store': 's3://weather/cfs2.zarr'}},
            'httpRoute': {'enabled': True, 'parentRefs': [{'name': 'gateway'}]},
        },
    )
    assert result.returncode == 0, result.stderr
    manifests = list(yaml.safe_load_all(result.stdout))
    route = next(m for m in manifests if m['kind'] == 'HTTPRoute')
    rule = route['spec']['rules'][0]
    assert rule['matches'] == [{'path': {'type': 'PathPrefix', 'value': prefix or '/'}}]
    assert rule.get('filters', []) == (
        [
            {
                'type': 'URLRewrite',
                'urlRewrite': {'path': {'type': 'ReplacePrefixMatch', 'replacePrefixMatch': '/'}},
            }
        ]
        if prefix
        else []
    )
    deployment = next(m for m in manifests if m['kind'] == 'Deployment')
    container = deployment['spec']['template']['spec']['containers'][0]
    assert {'name': 'WEATHEASY__ROOT_PATH', 'value': prefix} in container['env']
    for probe, path in [
        ('startupProbe', '/startupz'),
        ('readinessProbe', '/readyz'),
        ('livenessProbe', '/livez'),
    ]:
        assert container[probe]['httpGet']['path'] == path
