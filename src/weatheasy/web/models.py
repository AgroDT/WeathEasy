from datetime import date
from typing import Annotated, ClassVar, TypedDict

from fastapi import Depends, Query
from pydantic import BaseModel, ConfigDict, Field

from weatheasy.error import BaseValueError
from weatheasy.query import Coords


class VarInfo(BaseModel):
    units: str
    en: str
    ru: str


class Variables(BaseModel):
    cfs2: dict[str, VarInfo] | None = None
    cmip6: dict[str, VarInfo] | None = None
    era5: dict[str, VarInfo] | None = None


class PointLocation(TypedDict):
    coords: Coords
    begin: date
    end: date


class DataQuery(PointLocation):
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


async def _point_query(
    query: _QueryBase,
    variables: Annotated[list[str], Query(alias='var')],
):
    if 'date' in variables:
        msg = 'date is reserved for the observation date'
        raise BaseValueError(msg)
    query['variables'] = list(dict.fromkeys(variables))
    return query


PointQuery = Annotated[DataQuery, Depends(_point_query)]


class DataItem(BaseModel):
    """One day with a nullable numeric value for each requested variable."""

    model_config: ClassVar[ConfigDict] = {'extra': 'allow'}
    __pydantic_extra__: dict[str, float | None] = Field(init=False)
    date_: date = Field(alias='date')


async def _agro_point_query(
    query: _QueryBase,
    *,
    temperature: str | None = None,
    precipitation: str | None = None,
    tmin: str | None = None,
    tmax: str | None = None,
    rh: str | None = None,
    wind: str | None = None,
    dpt: str | None = None,
    pres: str | None = None,
    dswrf: str | None = None,
    ea: str | None = None,
    lhtfl: str | None = None,
    pevpr: str | None = None,
    soil_water: str | None = None,
    altitude: float | None = None,
    gdd_base: float | None = None,
):
    names = {
        'TMP': temperature,
        'PRATE': precipitation,
        'TMIN': tmin,
        'TMAX': tmax,
        'RH': rh,
        'WIND': wind,
        'DPT': dpt,
        'PRES': pres,
        'DSWRF': dswrf,
        'EA': ea,
        'LHTFL': lhtfl,
        'PEVPR': pevpr,
        'SOILW_0-0.1m': soil_water,
    }
    variables = {role: name for role, name in names.items() if name is not None}
    return query, variables, altitude, gdd_base


AgroPointQuery = Annotated[
    tuple[PointLocation, dict[str, str], float | None, float | None], Depends(_agro_point_query)
]
