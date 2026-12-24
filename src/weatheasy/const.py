from datetime import date, timedelta
from types import FunctionType
from typing import NamedTuple

import numpy as np


class VarInfo(NamedTuple):
    en: str
    ru: str


class Cfs2Variable(NamedTuple):
    daily_stat: FunctionType
    info: VarInfo


ONE_DAY = timedelta(days=1)

CFS2_KEY_UPDATED = 'updated'
CFS2_HHS = '00', '06', '12', '18'
CFS2_CRS = '+proj=longlat +R=6371229 +no_defs'

CFS2_REANALYSIS_DIR = 'reanalysis'
CFS2_REANALYSIS_FIRST_DATE = date(2011, 4, 1)
CFS2_REANALYSIS_LAST_DATE_OFFSET = timedelta(days=3)

CFS2_FORECAST_DIR = 'forecast'
# Issue date associated with each published forecast group.
CFS2_KEY_FORECAST_UPDATED = 'forecast_updated'
CFS2_FORECAST_DAYS = timedelta(days=180)


CFS2_FLX_PARAMS = {
    'var_DLWRF': 'on',
    'var_DSWRF': 'on',
    'var_GFLUX': 'on',
    'var_LHTFL': 'on',
    'var_PRATE': 'on',
    'var_PEVPR': 'on',
    'var_PRES': 'on',
    'var_QMAX': 'on',
    'var_QMIN': 'on',
    'var_SHTFL': 'on',
    'var_SNOD': 'on',
    'var_SOILW': 'on',
    'var_SPFH': 'on',
    'var_TMAX': 'on',
    'var_TMIN': 'on',
    'var_TMP': 'on',
    'var_UGRD': 'on',
    'var_ULWRF': 'on',
    'var_USWRF': 'on',
    'var_VGRD': 'on',
    'var_WEASD': 'on',
    'lev_0-0.1_m_below_ground': 'on',
    'lev_0.1-0.4_m_below_ground': 'on',
    'lev_0.4-1_m_below_ground': 'on',
    'lev_1-2_m_below_ground': 'on',
    'lev_2_m_above_ground': 'on',
    'lev_10_m_above_ground': 'on',
    'lev_surface': 'on',
}

# fmt: off
CFS2_FLX_BANDS = {
    'PEVPR': Cfs2Variable(np.mean, VarInfo(
        en='Potential evaporation, mm/day (four-sample approximation)',
        ru='Приближённое суточное потенциальное испарение, мм/сутки',
    )),
    'DLWRF': Cfs2Variable(np.mean, VarInfo(
        en='Downward Long-Wave Radiation Flux, W/m²',
        ru='Нисходящий поток инфракрасного излучения, Вт/м²',
    )),
    'DSWRF': Cfs2Variable(np.mean, VarInfo(
        en='Downward Short-Wave Radiation Flux, W/m²',
        ru='Нисходящий поток коротковолнового солнечного излучения, Вт/м²',
    )),
    'GFLUX': Cfs2Variable(np.mean, VarInfo(
        en='Ground Heat Flux, W/m²',
        ru='Поток тепла через поверхность почвы, Вт/м²',
    )),
    'LHTFL': Cfs2Variable(np.mean, VarInfo(
        en='Latent Heat Net Flux, W/m²',
        ru='Поток скрытого тепла, Вт/м²',
    )),
    'PRATE': Cfs2Variable(np.sum, VarInfo(
        en='Daily precipitation, mm/day',
        ru='Суточные осадки, мм/сутки',
    )),
    'PRES': Cfs2Variable(np.mean, VarInfo(
        en='Atmospheric Pressure, Pa',
        ru='Атмосферное давление, Па',
    )),
    'QMAX': Cfs2Variable(np.max, VarInfo(
        en='Maximum Specific Humidity, kg/kg',
        ru='Максимальная удельная влажность, кг/кг',
    )),
    'QMIN': Cfs2Variable(np.min, VarInfo(
        en='Minimum Specific Humidity, kg/kg',
        ru='Минимальная удельная влажность, кг/кг',
    )),
    'SHTFL': Cfs2Variable(np.mean, VarInfo(
        en='Sensible Heat Net Flux, W/m²',
        ru='Поток явного тепла, Вт/м²',
    )),
    'SNOD': Cfs2Variable(np.max, VarInfo(
        en='Snow Depth, m',
        ru='Глубина снежного покрова, м',
    )),
    'SOILW_0-0.1m': Cfs2Variable(np.max, VarInfo(
        en='Volumetric Soil Moisture 0–0.1 m, m³/m³',
        ru='Влажность почвы 0–0.1 м, м³/м³',
    )),
    'SOILW_0.1-0.4m': Cfs2Variable(np.max, VarInfo(
        en='Volumetric Soil Moisture 0.1–0.4 m, m³/m³',
        ru='Влажность почвы 0.1–0.4 м, м³/м³',
    )),
    'SOILW_0.4-1m': Cfs2Variable(np.max, VarInfo(
        en='Volumetric Soil Moisture 0.4–1 m, m³/m³',
        ru='Влажность почвы 0.4–1 м, м³/м³',
    )),
    'SOILW_1-2m': Cfs2Variable(np.max, VarInfo(
        en='Volumetric Soil Moisture 1–2 m, m³/m³',
        ru='Влажность почвы 1–2 м, м³/м³',
    )),
    'SPFH': Cfs2Variable(np.mean, VarInfo(
        en='Specific Humidity, kg/kg',
        ru='Удельная влажность, кг/кг',
    )),
    'TMAX': Cfs2Variable(np.max, VarInfo(
        en='Maximum Temperature, °C',
        ru='Максимальная температура, °C',
    )),
    'TMIN': Cfs2Variable(np.min, VarInfo(
        en='Minimum Temperature, °C',
        ru='Минимальная температура, °C',
    )),
    'TMP': Cfs2Variable(np.mean, VarInfo(
        en='Temperature, °C',
        ru='Температура, °C',
    )),
    'TMP_0m': Cfs2Variable(np.mean, VarInfo(
        en='Surface Temperature, °C',
        ru='Температура поверхности, °C',
    )),
    'TMP_0_0.1m': Cfs2Variable(np.mean, VarInfo(
        en='Soil Temperature 0–0.1 m, °C',
        ru='Температура почвы 0–0.1 м, °C',
    )),
    'TMP_0.1_0.4m': Cfs2Variable(np.mean, VarInfo(
        en='Soil Temperature 0.1–0.4 m, °C',
        ru='Температура почвы 0.1–0.4 м, °C',
    )),
    'TMP_0.4_1m': Cfs2Variable(np.mean, VarInfo(
        en='Soil Temperature 0.4–1 m, °C',
        ru='Температура почвы 0.4–1 м, °C',
    )),
    'TMP_1-2m': Cfs2Variable(np.mean, VarInfo(
        en='Soil Temperature 1–2 m, °C',
        ru='Температура почвы 1–2 м, °C',
    )),
    'UGRD': Cfs2Variable(np.mean, VarInfo(
        en='U-component of Wind, m/s',
        ru='Зональная составляющая ветра, т.е. компонент ветра по оси запад-восток, м/с',
    )),
    'ULWRF': Cfs2Variable(np.mean, VarInfo(
        en='Upward Long-Wave Radiation Flux, W/m²',
        ru='Восходящий поток инфракрасного излучения, Вт/м²',
    )),
    'USWRF': Cfs2Variable(np.mean, VarInfo(
        en='Upward Short-Wave Radiation Flux, W/m²',
        ru='Восходящий поток коротковолнового солнечного излучения, Вт/м²',
    )),
    'VGRD': Cfs2Variable(np.mean, VarInfo(
        en='V-component of Wind, m/s',
        ru='Меридиональная составляющая ветра, т.е. компонент ветра по оси юг-север, м/с',
    )),
    'WEASD': Cfs2Variable(np.sum, VarInfo(
        en='Water Equivalent of Accumulated Snow Depth, kg/m²',
        ru='Водный эквивалент накопленной глубины снега, кг/м²',
    )),
}
# fmt: on


CFS2_PGB_PARAMS = {
    'var_RH': 'on',
    'lev_2_m_above_ground': 'on',
}

# fmt: off
CFS2_PGB_BANDS = {
    'RH': Cfs2Variable(np.mean, VarInfo(
        en='Relative Humidity, %',
        ru='Относительная влажность, %',
    )),
}
# fmt: on

CFS2_BANDS = {**CFS2_FLX_BANDS, **CFS2_PGB_BANDS}
CFS2_SOURCE_UNITS = {
    **dict.fromkeys(
        ('PEVPR', 'DLWRF', 'DSWRF', 'GFLUX', 'LHTFL', 'SHTFL', 'ULWRF', 'USWRF'), 'W m-2'
    ),
    **dict.fromkeys(('QMAX', 'QMIN', 'SPFH'), 'kg/kg'),
    **dict.fromkeys(('UGRD', 'VGRD'), 'm/s'),
    **dict.fromkeys((name for name in CFS2_BANDS if name.startswith('TMP')), 'K'),
    **dict.fromkeys((name for name in CFS2_BANDS if name.startswith('SOILW')), 'm3 m-3'),
    'TMIN': 'K',
    'TMAX': 'K',
    'PRATE': 'kg m-2 s-1',
    'PRES': 'Pa',
    'SNOD': 'm',
    'WEASD': 'kg m-2',
    'RH': '%',
}

CMIP6_DIR = 'cmip6'
CMIP6_FIRST_YEAR = 1950
CMIP6_LAST_YEAR = 2100
CMIP6_LAST_HISTORICAL_YEAR = 2014
CMIP6_CRS = 'EPSG:4326'
CMIP6_UNITS = {
    'hurs': '%',
    'huss': 'kg/kg',
    'pr': 'kg m-2 s-1',
    'rlds': 'W m-2',
    'rsds': 'W m-2',
    'sfcWind': 'm/s',
    'tas': 'K',
    'tasmin': 'K',
    'tasmax': 'K',
}

CMIP6_VARS = {
    'hurs': VarInfo(
        en='Near-surface relative humidity, %',
        ru='Относительная влажность воздуха у поверхности, %',
    ),
    'huss': VarInfo(
        en='Near-surface specific humidity, kg/kg',
        ru='Удельная влажность воздуха у поверхности, кг/кг',
    ),
    'pr': VarInfo(
        en='Daily precipitation, mm/day',
        ru='Суточные осадки, мм/сутки',
    ),
    'rlds': VarInfo(
        en='Surface downwelling longwave radiation, W/m²',
        ru='Нисходящий поток длинноволнового излучения у поверхности, Вт/м²',
    ),
    'rsds': VarInfo(
        en='Surface downwelling shortwave radiation, W/m²',
        ru='Нисходящий поток коротковолнового излучения у поверхности, Вт/м²',
    ),
    'sfcWind': VarInfo(
        en='Daily-mean near-surface wind speed, m/s',
        ru='Среднесуточная скорость ветра у поверхности, м/с',
    ),
    'tas': VarInfo(
        en='Daily near-surface air temperature, K',
        ru='Среднесуточная температура воздуха у поверхности, К',
    ),
    'tasmin': VarInfo(
        en='Daily minimum near-surface air temperature, K',
        ru='Минимальная суточная температура воздуха у поверхности, К',
    ),
    'tasmax': VarInfo(
        en='Daily maximum near-surface air temperature, K',
        ru='Максимальная суточная температура воздуха у поверхности, К',
    ),
}


ERA5_RESOLUTION = 0.1
ERA5_CRS = '+proj=longlat +R=6371229 +no_defs'
ERA5_FIRST_YEAR = 1950
# Edge-based BoundingBox: centers run from (-180, -90) to (179.9, 90) in steps of 0.1°


class Era5Var(NamedTuple):
    cds_name: str  # CDS API variable name
    nc_name: str  # NetCDF short name in downloaded file
    accumulated: bool  # True: daily value = 00:00 UTC of the following day × scale
    daily_stat: FunctionType | None  # Instantaneous variables require a daily reducer.
    scale: float  # unit conversion multiplier
    offset: float  # unit conversion offset (applied after scale)
    info: VarInfo


ERA5_VARS: dict[str, Era5Var] = {
    'TMP': Era5Var(
        cds_name='2m_temperature',
        nc_name='t2m',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Temperature, °C', ru='Температура, °C'),
    ),
    'TMAX': Era5Var(
        cds_name='2m_temperature',
        nc_name='t2m',
        accumulated=False,
        daily_stat=np.max,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Maximum Temperature, °C', ru='Максимальная температура, °C'),
    ),
    'TMIN': Era5Var(
        cds_name='2m_temperature',
        nc_name='t2m',
        accumulated=False,
        daily_stat=np.min,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Minimum Temperature, °C', ru='Минимальная температура, °C'),
    ),
    'UGRD': Era5Var(
        cds_name='10m_u_component_of_wind',
        nc_name='u10',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=0.0,
        info=VarInfo(en='U-component of Wind, m/s', ru='Зональная составляющая ветра, м/с'),
    ),
    'VGRD': Era5Var(
        cds_name='10m_v_component_of_wind',
        nc_name='v10',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=0.0,
        info=VarInfo(en='V-component of Wind, m/s', ru='Меридиональная составляющая ветра, м/с'),
    ),
    'PRES': Era5Var(
        cds_name='surface_pressure',
        nc_name='sp',
        accumulated=False,
        daily_stat=np.mean,
        scale=0.01,
        offset=0.0,
        info=VarInfo(en='Atmospheric Pressure, hPa', ru='Атмосферное давление, гПа'),
    ),
    'PRATE': Era5Var(
        cds_name='total_precipitation',
        nc_name='tp',
        accumulated=True,
        daily_stat=None,
        scale=1000.0,
        offset=0.0,
        info=VarInfo(en='Daily precipitation, mm/day', ru='Суточные осадки, мм/сутки'),
    ),
    'SNOD': Era5Var(
        cds_name='snow_depth',
        nc_name='sde',
        accumulated=False,
        daily_stat=np.max,
        scale=1.0,
        offset=0.0,
        info=VarInfo(en='Snow Depth, m', ru='Глубина снежного покрова, м'),
    ),
    'WEASD': Era5Var(
        cds_name='snow_depth_water_equivalent',
        nc_name='sd',
        accumulated=False,
        daily_stat=np.max,
        scale=1000.0,
        offset=0.0,
        info=VarInfo(
            en='Water Equivalent of Accumulated Snow Depth, kg/m²',
            ru='Водный эквивалент накопленной глубины снега, кг/м²',
        ),
    ),
    'SOILW_0-0.1m': Era5Var(
        cds_name='volumetric_soil_water_layer_1',
        nc_name='swvl1',
        accumulated=False,
        daily_stat=np.max,
        scale=1.0,
        offset=0.0,
        info=VarInfo(
            en='Volumetric Soil Moisture 0–0.07 m, m³/m³', ru='Влажность почвы 0–0.07 м, м³/м³'
        ),
    ),
    'SOILW_0.1-0.4m': Era5Var(
        cds_name='volumetric_soil_water_layer_2',
        nc_name='swvl2',
        accumulated=False,
        daily_stat=np.max,
        scale=1.0,
        offset=0.0,
        info=VarInfo(
            en='Volumetric Soil Moisture 0.07–0.28 m, m³/m³',
            ru='Влажность почвы 0.07–0.28 м, м³/м³',
        ),
    ),
    'SOILW_0.4-1m': Era5Var(
        cds_name='volumetric_soil_water_layer_3',
        nc_name='swvl3',
        accumulated=False,
        daily_stat=np.max,
        scale=1.0,
        offset=0.0,
        info=VarInfo(
            en='Volumetric Soil Moisture 0.28–1 m, m³/m³', ru='Влажность почвы 0.28–1 м, м³/м³'
        ),
    ),
    'SOILW_1-2m': Era5Var(
        cds_name='volumetric_soil_water_layer_4',
        nc_name='swvl4',
        accumulated=False,
        daily_stat=np.max,
        scale=1.0,
        offset=0.0,
        info=VarInfo(
            en='Volumetric Soil Moisture 1–2.89 m, m³/m³', ru='Влажность почвы 1–2.89 м, м³/м³'
        ),
    ),
    'TMP_0m': Era5Var(
        cds_name='skin_temperature',
        nc_name='skt',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Skin Temperature, °C', ru='Температура поверхности, °C'),
    ),
    'TMP_0_0.1m': Era5Var(
        cds_name='soil_temperature_level_1',
        nc_name='stl1',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Soil Temperature 0–0.07 m, °C', ru='Температура почвы 0–0.07 м, °C'),
    ),
    'TMP_0.1_0.4m': Era5Var(
        cds_name='soil_temperature_level_2',
        nc_name='stl2',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Soil Temperature 0.07–0.28 m, °C', ru='Температура почвы 0.07–0.28 м, °C'),
    ),
    'TMP_0.4_1m': Era5Var(
        cds_name='soil_temperature_level_3',
        nc_name='stl3',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Soil Temperature 0.28–1 m, °C', ru='Температура почвы 0.28–1 м, °C'),
    ),
    'TMP_1-2m': Era5Var(
        cds_name='soil_temperature_level_4',
        nc_name='stl4',
        accumulated=False,
        daily_stat=np.mean,
        scale=1.0,
        offset=-273.15,
        info=VarInfo(en='Soil Temperature 1–2.89 m, °C', ru='Температура почвы 1–2.89 м, °C'),
    ),
    'LHTFL': Era5Var(
        cds_name='surface_latent_heat_flux',
        nc_name='slhf',
        accumulated=True,
        daily_stat=None,
        scale=-1.0 / 86400,
        offset=0.0,
        info=VarInfo(en='Latent Heat Net Flux, W/m²', ru='Поток скрытого тепла, Вт/м²'),
    ),
    'SHTFL': Era5Var(
        cds_name='surface_sensible_heat_flux',
        nc_name='sshf',
        accumulated=True,
        daily_stat=None,
        scale=-1.0 / 86400,
        offset=0.0,
        info=VarInfo(en='Sensible Heat Net Flux, W/m²', ru='Поток явного тепла, Вт/м²'),
    ),
    'DSWRF': Era5Var(
        cds_name='surface_solar_radiation_downwards',
        nc_name='ssrd',
        accumulated=True,
        daily_stat=None,
        scale=1.0 / 86400,
        offset=0.0,
        info=VarInfo(
            en='Downward Short-Wave Radiation Flux, W/m²',
            ru='Нисходящий поток коротковолнового солнечного излучения, Вт/м²',
        ),
    ),
    'DLWRF': Era5Var(
        cds_name='surface_thermal_radiation_downwards',
        nc_name='strd',
        accumulated=True,
        daily_stat=None,
        scale=1.0 / 86400,
        offset=0.0,
        info=VarInfo(
            en='Downward Long-Wave Radiation Flux, W/m²',
            ru='Нисходящий поток инфракрасного излучения, Вт/м²',
        ),
    ),
    'PEVPR': Era5Var(
        cds_name='potential_evaporation',
        nc_name='pev',
        accumulated=True,
        daily_stat=None,
        scale=-1000.0,
        offset=0.0,
        info=VarInfo(
            en='Potential open-water evaporation, mm/day (positive upwards)',
            ru='Потенциальное испарение открытой водной поверхности, мм/сутки',
        ),
    ),
}

# Variables derived from multiple ERA5 inputs.
ERA5_DERIVED_INFO: dict[str, VarInfo] = {
    'DPT': VarInfo(en='Daily mean dew point, degC', ru='Среднесуточная точка росы, °C'),
    'EA': VarInfo(
        en='Daily mean vapor pressure, kPa', ru='Среднесуточное давление водяного пара, кПа'
    ),
    'WIND': VarInfo(
        en='Daily mean wind speed at 10 m, m/s', ru='Средняя скорость ветра на 10 м, м/с'
    ),
    'RH': VarInfo(en='Relative Humidity, %', ru='Относительная влажность, %'),
    'SPFH': VarInfo(en='Specific Humidity, kg/kg', ru='Удельная влажность, кг/кг'),
    'QMAX': VarInfo(
        en='Maximum Specific Humidity, kg/kg', ru='Максимальная удельная влажность, кг/кг'
    ),
    'QMIN': VarInfo(
        en='Minimum Specific Humidity, kg/kg', ru='Минимальная удельная влажность, кг/кг'
    ),
    'USWRF': VarInfo(
        en='Upward Short-Wave Radiation Flux, W/m²',
        ru='Восходящий поток коротковолнового солнечного излучения, Вт/м²',
    ),
    'ULWRF': VarInfo(
        en='Upward Long-Wave Radiation Flux, W/m²',
        ru='Восходящий поток инфракрасного излучения, Вт/м²',
    ),
}

ERA5_ALL_VARS: dict[str, VarInfo] = {
    **{k: v.info for k, v in ERA5_VARS.items()},
    **ERA5_DERIVED_INFO,
}

ERA5_UNITS = {
    'TMP': 'degC',
    'TMIN': 'degC',
    'TMAX': 'degC',
    'UGRD': 'm/s',
    'VGRD': 'm/s',
    'PRES': 'hPa',
    'PRATE': 'mm/day',
    'SNOD': 'm',
    'WEASD': 'kg m-2',
    'LHTFL': 'W m-2',
    'SHTFL': 'W m-2',
    'DSWRF': 'W m-2',
    'DLWRF': 'W m-2',
    'PEVPR': 'mm/day',
    'WIND': 'm/s',
    'RH': '%',
    'DPT': 'degC',
    'EA': 'kPa',
    'SPFH': 'kg/kg',
    'QMIN': 'kg/kg',
    'QMAX': 'kg/kg',
    'USWRF': 'W m-2',
    'ULWRF': 'W m-2',
}
ERA5_UNITS.update(
    {
        name: 'degC' if name.startswith('TMP') else 'm3 m-3'
        for name in ERA5_VARS
        if name.startswith(('TMP_', 'SOILW_'))
    }
)


CFS2_EVAPORATION_COMMENT = (
    'Approximate daily evaporation from the mean of instantaneous '
    '00/06/12/18 UTC samples; not an exact daily accumulation.'
)
_CFS2_DAILY_UNITS = {
    **CFS2_SOURCE_UNITS,
    **{name: 'degC' for name, unit in CFS2_SOURCE_UNITS.items() if unit == 'K'},
    'PEVPR': 'mm/day',
    'PRATE': 'mm/day',
    'WIND': 'm/s',
    'EA': 'kPa',
    'DPT': 'degC',
}
_CFS2_DAILY_INFO = {
    **{name: spec.info for name, spec in CFS2_BANDS.items()},
    **{name: ERA5_DERIVED_INFO[name] for name in ('WIND', 'EA', 'DPT')},
}
_CMIP6_DAILY_UNITS = {**CMIP6_UNITS, 'pr': 'mm/day'}
_DAILY_METHODS = {
    'era5': {
        **{name: spec.daily_stat for name, spec in ERA5_VARS.items()},
        'PRATE': np.sum,
        'PEVPR': np.sum,
        'QMIN': np.min,
        'QMAX': np.max,
    },
    'cfs2': {name: spec.daily_stat for name, spec in CFS2_BANDS.items()},
    'cmip6': {'pr': np.sum, 'tasmin': np.min, 'tasmax': np.max},
}
_DAILY_FIELDS = {
    'era5': (ERA5_ALL_VARS, ERA5_UNITS),
    'cfs2': (_CFS2_DAILY_INFO, _CFS2_DAILY_UNITS),
    'cmip6': (CMIP6_VARS, _CMIP6_DAILY_UNITS),
}


def daily_attrs(source: str, name: str) -> dict[str, str]:
    """Return canonical array metadata for a prepared daily weather field."""
    descriptions, units = _DAILY_FIELDS[source]
    info = descriptions[name]
    reducer = _DAILY_METHODS[source].get(name)
    method = {np.min: 'minimum', np.max: 'maximum', np.sum: 'sum'}.get(reducer, 'mean')
    attrs = {
        'units': units[name],
        'cell_methods': f'time: {method}',
        'long_name': info.en,
        'long_name_ru': info.ru,
    }
    if source == 'cfs2' and name == 'PEVPR':
        attrs['comment'] = CFS2_EVAPORATION_COMMENT
    return attrs
