from datetime import date
from enum import Enum
from typing import Annotated, TypedDict

from fastapi import Depends, Query
from pydantic import BaseModel, Field, create_model

from weatheasy import const
from weatheasy.query import Coords


CFS2Var = Enum('CFS2Var', {k: k for k in (*const.CFS2_BANDS, *const.CORRECTION_INFO)})
CMIP6Var = Enum('CMIP6Var', {k: k for k in const.CMIP6_VARS})
ERA5Var = Enum('ERA5Var', {k: k for k in (*const.ERA5_ALL_VARS, *const.CORRECTION_INFO)})


class VarInfo(BaseModel):
    en: str
    ru: str


class Variables(BaseModel):
    cfs2: dict[str, VarInfo] | None = None
    cmip6: dict[str, VarInfo] | None = None
    era5: dict[str, VarInfo] | None = None


class DataQuery(TypedDict):
    coords: Coords
    begin: date
    end: date
    variables: list[str]


async def _query_base(
    lat: Annotated[float, Query(description='EPSG:4326', ge=-90, le=90, examples=[55.75222])],
    lon: Annotated[float, Query(description='EPSG:4326', ge=-180, le=180, examples=[37.61556])],
    begin: Annotated[date, Query()],
    end: Annotated[date, Query()],
):
    return {
        'coords': Coords(latitude=lat, longitude=lon),
        'begin': begin,
        'end': end,
    }


_QueryBase = Annotated[dict, Depends(_query_base)]


async def _cfs2_query(
    query: _QueryBase,
    variables: Annotated[set[CFS2Var], Query(alias='var')],
):
    query['variables'] = [v.value for v in variables]
    return query


async def _cmip6_query(
    query: _QueryBase,
    variables: Annotated[set[CMIP6Var], Query(alias='var')],
):
    query['variables'] = [v.value for v in variables]
    return query


async def _era5_query(
    query: _QueryBase,
    variables: Annotated[set[ERA5Var], Query(alias='var')],
):
    query['variables'] = [v.value for v in variables]
    return query


def _data_item(name: str, variables: type[Enum]):
    field_definitions: dict = {k.value: (DecimalField | None, None) for k in variables}
    field_definitions['date_'] = DateField, ...
    return create_model(name, **field_definitions)


SFS2Query = Annotated[DataQuery, Depends(_cfs2_query)]
CMIP6Query = Annotated[DataQuery, Depends(_cmip6_query)]
ERA5Query = Annotated[DataQuery, Depends(_era5_query)]
DateField = Annotated[date, Field(alias='date')]
DecimalField = Annotated[float | None, Field()]
CFS2DataItem = _data_item('CFS2DataItem', CFS2Var)
CMIP6DataItem = _data_item('CMIP6DataItem', CMIP6Var)
ERA5DataItem = _data_item('ERA5DataItem', ERA5Var)


async def _agro_point_query(
    query: _QueryBase,
    *,
    corrected: bool = False,
    altitude: float | None = None,
    gdd_base: float | None = None,
):
    return query, corrected, altitude, gdd_base


AgroPointQuery = Annotated[
    tuple[DataQuery, bool, float | None, float | None], Depends(_agro_point_query)
]
