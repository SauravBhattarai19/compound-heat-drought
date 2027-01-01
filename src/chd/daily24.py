"""L1 (24-hour version): daily fields from ALL 24 hourly ERA5 values (NSF NCAR copy, d633000).

Grid: longitude -180..179.75. Release v1.1.2 built the same fields from 00/06/12/18 UTC only.
Each group of variables is its own store, <root>/<group>/daily_YYYY_MM.zarr:
    temp  tasmax, tasmin, tas [degC]   pr  pr [mm/day]   rad  rs, rl [MJ m-2 day-1]
    wind  u2 [m/s] (mean of the hourly speed)   ea  ea [kPa] (mean of the hourly vapour pressure)
    ps    ps [kPa]
Accumulated fields: value = amount in the hour ENDING at the valid time, so the total of day d
is hours 01 UTC of d to 00 UTC of d+1 (as in ECMWF's daily statistics; verified for Jan 1950).
Forecasts start 06 and 18 UTC with 12 hourly steps; the first six hours of a month come from
the 18 UTC forecast of the previous day, i.e. the last record of the previous half-month file.
"""
from __future__ import annotations
import calendar
import fcntl
import shutil
import sys
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C
from chd import io

NCAR = C.ERA5_DIR
ROOT24 = C.DATA_ROOT
KELVIN = 273.15
GROUPS = ("temp", "pr", "rad", "ea", "wind", "ps")      # order = expected effect of sampling


def store(group: str, year: int, month: int, root: Path = ROOT24) -> Path:
    return root / "L1_daily" / group / f"daily_{year:04d}_{month:02d}.zarr"


def _file(var: str, start: str) -> Path:
    hits = list((NCAR / var).glob(f"*.ll025sc.{start}_*.nc"))
    assert len(hits) == 1, (var, start, hits)
    return hits[0]


def _read(path: Path, name: str) -> np.ndarray:
    """Whole variable, decoded from memory. One file is read at a time across all workers: the
    archive disk gives 171 MB/s to one reader but 147 MB/s to four (measured 2026-12-31)."""
    ROOT24.mkdir(parents=True, exist_ok=True)
    with open(ROOT24 / ".read.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = path.read_bytes()
    with netCDF4.Dataset("m", memory=raw) as d:
        d.set_auto_mask(False)
        assert d["latitude"][0] == 90 and d["longitude"][0] == 0
        return d[name][:]


def _analysis(var: str, year: int, month: int) -> np.ndarray:
    """(days, 24, lat, lon), hours 00-23 UTC."""
    n = calendar.monthrange(year, month)[1]
    name = var.upper() if var == "sp" else "VAR_" + var.upper()       # NCAR: VAR_2T, VAR_10U, but SP
    x = _read(_file(var, f"{year}{month:02d}0100"), name)
    assert x.shape == (24 * n, 721, 1440), x.shape
    return x.reshape(n, 24, 721, 1440)


def _accum_daily(var: str, year: int, month: int) -> np.ndarray:
    """(days, lat, lon) daily totals over the hours ending 01..24 UTC, native unit."""
    n = calendar.monthrange(year, month)[1]
    py, pm = (year, month - 1) if month > 1 else (year - 1, 12)
    with netCDF4.Dataset(_file(var, f"{py}{pm:02d}1606")) as d:      # 18 UTC run of the previous day
        d.set_auto_mask(False)
        assert str(d["utc_date"][-1]) == f"{py}{pm:02d}{calendar.monthrange(py, pm)[1]:02d}18"
        carry = d[var.upper()][-1, 6:].sum(0)                       # hours ending 01..06
    x = np.concatenate([_read(_file(var, f"{year}{month:02d}{s}"), var.upper()) for s in ("0106", "1606")])
    assert x.shape == (2 * n, 12, 721, 1440), x.shape
    out = np.empty((n, 721, 1440), np.float32)
    for d in range(n):                      # 06 UTC run: 07..18; 18 UTC run steps 1-6: 19..24
        out[d] = carry + x[2 * d].sum(0) + x[2 * d + 1, :6].sum(0)
        carry = x[2 * d + 1, 6:].sum(0)
    return out


def compute(group: str, year: int, month: int) -> dict[str, np.ndarray]:
    if group == "temp":
        t = _analysis("2t", year, month)
        return {"tasmax": t.max(1) - KELVIN, "tasmin": t.min(1) - KELVIN, "tas": t.mean(1) - KELVIN}
    if group == "pr":
        return {"pr": (_accum_daily("cp", year, month) + _accum_daily("lsp", year, month)) * 1000.0}
    if group == "rad":
        return {"rs": _accum_daily("ssrd", year, month) * 1e-6, "rl": _accum_daily("strd", year, month) * 1e-6}
    if group == "ea":
        td = _analysis("2d", year, month)
        out = np.empty((td.shape[0], 721, 1440), np.float32)
        for d in range(td.shape[0]):
            c = td[d] - KELVIN
            out[d] = (0.6108 * np.exp(17.27 * c / (c + 237.3))).mean(0)
        return {"ea": out}
    if group == "wind":
        u, v = _analysis("10u", year, month), _analysis("10v", year, month)
        out = np.empty((u.shape[0], 721, 1440), np.float32)
        for d in range(u.shape[0]):
            out[d] = np.sqrt(u[d] ** 2 + v[d] ** 2).mean(0) * C.WIND_10M_TO_2M
        return {"u2": out}
    if group == "ps":
        return {"ps": _analysis("sp", year, month).mean(1) / 1000.0}
    raise ValueError(group)


def build(group: str, year: int, month: int, root: Path = ROOT24) -> Path:
    out = store(group, year, month, root)
    if io.already_done(out):
        return out
    fields = compute(group, year, month)
    n = calendar.monthrange(year, month)[1]
    ds = xr.Dataset(
        {k: (("time", "latitude", "longitude"), np.roll(v, 720, axis=2).astype("float32")) for k, v in fields.items()},
        coords={"time": np.datetime64(f"{year}-{month:02d}-01", "ns") + np.arange(n) * np.timedelta64(1, "D"),
                "latitude": 90 - 0.25 * np.arange(721), "longitude": -180 + 0.25 * np.arange(1440)},
        attrs=dict(title="ERA5 daily fields from all 24 hourly values (L1, 24-hour version)", source=str(NCAR)))
    for k in ds.data_vars:
        assert np.isfinite(ds[k].values).all(), (k, year, month)
    part = out.with_suffix(".part")
    if part.exists():
        shutil.rmtree(part)                 # our own unfinished write
    io.write_zarr(ds.chunk({"time": -1, "latitude": C.TILE_LAT, "longitude": C.TILE_LON}), part)
    part.rename(out)
    return out
