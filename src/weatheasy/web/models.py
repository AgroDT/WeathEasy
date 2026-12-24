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
