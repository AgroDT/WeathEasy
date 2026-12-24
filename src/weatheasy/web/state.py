from typing import Annotated, NotRequired, TypedDict

from anyio import CapacityLimiter, fail_after
from fastapi import Depends, Request

from .config import Settings
from .models import Variables
from .repository import (
    Cfs2Repository,
    Cmip6Repository,
    Era5Repository,
    RepositoryFactory,
    StorageReadTimeoutError,
    WeatherRepository,
)


class AppState(TypedDict):
    settings: Settings
    discovery_limiter: CapacityLimiter
    cfs2_repository: NotRequired[WeatherRepository]
    cmip6_repository: NotRequired[WeatherRepository]
    era5_repository: NotRequired[WeatherRepository]


def create_state(
    settings: Settings, limiter: CapacityLimiter, discovery_limiter: CapacityLimiter
) -> AppState:
    sources = settings.sources
    state = AppState(settings=settings, discovery_limiter=discovery_limiter)

    create_repo = RepositoryFactory(
        limiter,
        read_timeout=settings.storage_read_timeout,
        operation_timeout=settings.storage_operation_timeout,
    )

    if cfs2 := sources.cfs2:
        state['cfs2_repository'] = create_repo(Cfs2Repository, cfs2.store)
    if cmip6 := sources.cmip6:
        state['cmip6_repository'] = create_repo(Cmip6Repository, cmip6.store)
    if era5 := sources.era5:
        state['era5_repository'] = create_repo(Era5Repository, era5.store)

    return state


async def _get_settings(request: Request) -> Settings:
    return request.state['settings']


async def _get_variables(request: Request) -> Variables:
    variables = {}
    try:
        with fail_after(request.state['settings'].storage_read_timeout):
            async with request.state['discovery_limiter']:
                for key in ('cfs2_repository', 'cmip6_repository', 'era5_repository'):
                    if key not in request.state:
                        continue
                    repository: WeatherRepository = request.state[key]
                    snapshot = await repository.catalog()
                    fields = variables[repository.source] = {}
                    if snapshot is not None:
                        for field in snapshot.fields:
                            if field.name != 'date':
                                fields[field.name] = field
    except TimeoutError as exc:
        raise StorageReadTimeoutError from exc
    return Variables.model_validate(variables, from_attributes=True)


async def _get_cfs2_repository(request: Request) -> WeatherRepository:
    return request.state['cfs2_repository']


async def _get_cmip6_repository(request: Request) -> WeatherRepository:
    return request.state['cmip6_repository']


async def _get_era5_repository(request: Request) -> WeatherRepository:
    return request.state['era5_repository']


type SettingsDependency = Annotated[Settings, Depends(_get_settings)]
type VariablesDependency = Annotated[Variables, Depends(_get_variables)]
type CFS2RepositoryDependency = Annotated[WeatherRepository, Depends(_get_cfs2_repository)]
type CMIP6RepositoryDependency = Annotated[WeatherRepository, Depends(_get_cmip6_repository)]
type ERA5RepositoryDependency = Annotated[WeatherRepository, Depends(_get_era5_repository)]
