"""Two simple ways to fill in an erased reading (Task 1).

- `perfil`: the habit. Mean per link, day of the week and time of day, learned only from what is published in the other
  months of `train`;
- `interp`: linear interpolation in time between the published readings of the same link and day. If the link has no data
  that day, the habit.
"""
import numpy as np


def perfil_semana(c, month_days):
    """Published mean per (day of the week, link, step) outside the reserved month: cubes (7, link, step)."""
    out = {}
    fuera = ~month_days
    for name, x in (("v", c["v"]), ("q", c["q"])):
        xa = np.where(c["avail"] & fuera[:, None, None], x, np.nan)
        prof = np.stack([np.nanmean(xa[c["dow"] == d], axis=0) for d in range(7)])
        fb = np.nanmean(xa, axis=(0, 2))
        out[name] = np.where(np.isnan(prof), fb[None, :, None], prof).astype(np.float32)
    return out


def perfil(c, month_days):
    """The weekly profile taken to each day of the cube."""
    return {name: x[c["dow"]] for name, x in perfil_semana(c, month_days).items()}


def interp(c, prof):
    """Interpolation in time between published readings of the same link and day; the habit if there are none."""
    avail = c["avail"]
    nt = avail.shape[2]
    idx = np.broadcast_to(np.arange(nt), avail.shape)
    prev = np.maximum.accumulate(np.where(avail, idx, -1), axis=2)
    nxt = np.minimum.accumulate(np.where(avail, idx, nt)[:, :, ::-1], axis=2)[:, :, ::-1]
    w = (idx - prev) / np.maximum(nxt - prev, 1)
    out = {}
    for name in ("v", "q"):
        xa = np.where(avail, c[name], np.nan)
        pv = np.take_along_axis(xa, np.clip(prev, 0, nt - 1), 2)
        pv[prev < 0] = np.nan
        nv = np.take_along_axis(xa, np.clip(nxt, 0, nt - 1), 2)
        nv[nxt >= nt] = np.nan
        y = np.where(np.isnan(pv), nv, np.where(np.isnan(nv), pv, pv + (nv - pv) * w))
        out[name] = np.where(np.isnan(y), prof[name], y).astype(np.float32)
    return out
