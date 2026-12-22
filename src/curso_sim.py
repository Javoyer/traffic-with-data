"""Tools of the course: a blackboard cell model, a reader of one real day, and figures.

It does not replace `gemelo.py`, the twin of the real corridor (unequal cells, calibrated bottlenecks, measured edges).
This is the classroom version: an invented road with equal cells, to watch a queue being born, growing and dissolving,
and to check the formulas of Lighthill, Whitham and Daganzo (see REFERENCES.md).

On the road:
- the motorway is cut into equal boxes of `dx` km. In each tick of `dt` s, what goes from one box to the next is the
  smaller of what wants to leave the one behind (its demand) and what fits in the one ahead (its supply);
- if it does not all fit, the bottleneck lets through a bit less than its capacity: Jin's capacity drop;
- the requested demand arrives at the entrance; what does not fit waits in a vertical queue (a reservoir);
- cars neither appear nor vanish: the count closes to machine precision.

The maths:
- triangle `q = min(v_f·k, w·(k_jam − k))`, with `w = C/(k_jam − k_c)` and `k_c = C/v_f` (Daganzo, eq. 2, p. 7);
- demand `D = min(v_f·k, C)` and supply `S = min(C, w·(k_jam − k))` (Jin, Gan and Lebacque, pp. 5–6);
- step: `q = D` if `D ≤ S`; otherwise `q = min(S, (1 − Δ)·C_ahead)` (Daganzo, eqs. 1b and 6; Jin, eq. 5);
- conservation: `n_i(t+1) = n_i(t) + y_i(t) − y_{i+1}(t)` (Daganzo, eq. 1a, p. 5);
- stability: `v_f·dt ≤ dx` and `w ≤ v_f` (Daganzo, p. 6).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import datos
import viz


# ----------------------------------------------------------------------------- figures
def guardar(fig, nombre, dpi=150):
    """Save to figures/<language>/<nombre>.png (or with the extension the name already has)."""
    path = viz.carpeta() / (nombre if Path(nombre).suffix else f"{nombre}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def espacio_tiempo_km(ax, grid, bordes_km, h0=0.0, dt_h=5 / 60, cmap=None, vmin=0.0, vmax=0.8, norm=None):
    """Space-time map with the real position: rows = links (from `bordes_km[i]` to `bordes_km[i+1]`), columns = steps of
    `dt_h` hours from `h0`. So the slope of a band is a speed in km/h.

    `grid` (links, steps) with NaN where there is no data (grey). Returns the QuadMesh for the colour bar.
    """
    grid = np.asarray(grid, float)
    x = h0 + np.arange(grid.shape[1] + 1) * dt_h
    if norm is not None:
        vmin = vmax = None
    im = ax.pcolormesh(x, np.asarray(bordes_km, float), np.ma.masked_invalid(grid), cmap=cmap or viz.SEQ,
                       vmin=vmin, vmax=vmax, norm=norm, shading="flat", rasterized=True)
    ax.grid(False)
    ax.set_xlabel(viz.texto("hora"))
    ax.set_ylabel(viz.texto("posicion"))
    return im


def eje_horas(ax, cada=1.0):
    """Ticks of the x axis as HH:MM, every `cada` hours, within the current limits."""
    lo, hi = ax.get_xlim()
    t = np.arange(np.ceil(lo / cada - 1e-9) * cada, hi + 1e-9, cada)
    ax.set_xticks(t, [f"{int(x) % 24}:{round(60 * (x % 1)):02d}" for x in t])


def recta(ax, h, x, velocidad, dur_h, **kw):
    """Draw on a space-time map a straight line leaving (h, x) at `velocidad` (km/h) for `dur_h` hours."""
    t = np.array([h, h + dur_h])
    return ax.plot(t, x + velocidad * (t - h), **kw)


# ----------------------------------------------------------------------------- one real day
def dia(panel, fecha):
    """One `train` day of a corridor, as arrays (links, 288) in the direction of traffic (increasing milepost).

    - `v`, `q`, `occ`: the unmasked truth (NaN where there is no value); `k = q/v` in veh/km (whole link);
    - `elig`: reliable reading (`is_score_eligible`); `pub`: a value is published in the masked layer;
    - `regimen`: that day's erasing regime (R1, R2 or R3);
    - per link: `links`, `mp` (km where it starts), `L` (km), `bordes` (km), `carriles` (lanes), `vf`, `C` (veh/h),
      `kc`, `kjam` (veh/km, whole link, from `fd_parameters.csv`).
    """
    order = datos.link_order(panel)
    rank = dict(zip(order.link_id, order["rank"]))
    fd = datos.network(panel)["fd"].set_index("link_id").reindex(order.link_id)
    filt = datos.ds.field("date") == fecha
    cols = ["date", "timestamp", "link_id", "speed_kmh", "flow_vph", "occupancy", "is_score_eligible"]
    tr = datos.mainline(panel, columns=cols, filt=filt)
    _, _, li, ti = datos.cube_index(tr, rank)
    shape = (len(order), datos.STEPS_PER_DAY)
    out = {}
    for name, col in (("v", "speed_kmh"), ("q", "flow_vph"), ("occ", "occupancy")):
        out[name] = np.full(shape, np.nan)
        out[name][li, ti] = tr[col].to_numpy()
    out["elig"] = np.zeros(shape, bool)
    out["elig"][li, ti] = tr.is_score_eligible.to_numpy() == 1
    mk = datos.mainline(panel, masked=True, columns=["date", "timestamp", "link_id", "speed_kmh", "mask_regime"],
                        filt=filt)
    _, _, li, ti = datos.cube_index(mk, rank)
    out["pub"] = np.zeros(shape, bool)
    out["pub"][li, ti] = mk.speed_kmh.notna().to_numpy()
    out["regimen"] = str(mk.mask_regime.iloc[0])
    out["k"] = out["q"] / np.maximum(out["v"], 1.0)
    mp, L = order.milepost.to_numpy(float), fd.length_km.to_numpy(float)
    out.update(links=order.link_id.to_numpy(), mp=mp, L=L, bordes=np.r_[mp, mp[-1] + L[-1]],
               carriles=fd.lanes.to_numpy(float), vf=fd.free_speed_kmh.to_numpy(float),
               C=fd.capacity_vph.to_numpy(float), kc=fd.critical_density.to_numpy(float),
               kjam=fd.k_jam.to_numpy(float), panel=panel, fecha=fecha)
    return out


# ----------------------------------------------------------------------------- blackboard physics
def triangulo(k, vf, C, kjam):
    """Flow of the triangular diagram: `min(v_f·k, w·(k_jam − k))`, with `w = C/(k_jam − C/v_f)`."""
    w = C / (kjam - C / vf)
    return np.minimum(vf * np.asarray(k, float), w * (kjam - np.asarray(k, float)))


def velocidad_choque(q1, k1, q2, k2):
    """Speed of a shock between state 1 (upstream) and state 2 (downstream): `(q2 − q1)/(k2 − k1)` (Lighthill and
    Whitham, eq. 6, p. 11). Negative: the shock moves backwards, against traffic."""
    return (q2 - q1) / (k2 - k1)


def carretera(largo_km=14.0, dx=0.2, carriles=3, vf=110.0, C_carril=2000.0, kjam_carril=100.0, cuellos=()):
    """A blackboard motorway in equal cells of `dx` km.

    `cuellos`: list of (start km, end km, lanes) where the motorway loses lanes. Returns the parameters of each cell:
    `x` (km of its centre), `carriles` (lanes), `vf`, `C`, `kjam`, `kc` and `w` (whole cell).
    """
    nc = int(round(largo_km / dx))
    x = (np.arange(nc) + 0.5) * dx
    lanes = np.full(nc, float(carriles))
    for x0, x1, n in cuellos:
        lanes[(x >= x0) & (x < x1)] = n
    C, kjam = C_carril * lanes, kjam_carril * lanes
    vfc = np.full(nc, float(vf))
    kc = C / vfc
    return {"dx": dx, "x": x, "bordes": np.arange(nc + 1) * dx, "nc": nc, "carriles": lanes, "vf": vfc, "C": C,
            "kjam": kjam, "kc": kc, "w": C / (kjam - kc)}


def simular(car, demanda, horas, dt_s=6.0, delta=0.0, cada_s=60.0, k0=None, incidente=None):
    """Daganzo's CTM with Jin's capacity drop, on the road `car`.

    - `demanda(t_h)`: what wants to enter at the upstream edge (veh/h) at hour `t_h`. What does not fit waits.
    - Downstream edge: free exit (the supply outside is infinite).
    - `delta`: capacity drop Δ. If what wants to pass does not fit, at most `(1 − Δ)·C` of the cell ahead passes.
    - `incidente`: (start km, end km, start hour, end hour, factor): the capacity of those cells is multiplied by
      `factor` during that time (Daganzo, p. 5: `Q_i(t)` may vary).
    - `k0`: initial density per cell; empty by default.

    Saves a snapshot every `cada_s` seconds (mean of the ticks in between). Returns `t` (h), `k` (snapshots, cells,
    veh/km), `q` (snapshots, cells + 1: flow through each boundary, veh/h; 0 is the entrance, the last one the exit),
    `v` (km/h), `espera` (cars in the entrance reservoir) and the car count: `N` inside, `entrados` (in) and `salidos`
    (out), cumulative.
    """
    dt_h = dt_s / 3600.0
    vf, C0, kj, w, L = car["vf"], car["C"], car["kjam"], car["w"], car["dx"]
    assert np.all(vf * dt_h <= L + 1e-12) and np.all(w <= vf), "stability condition: v_f·dt ≤ dx and w ≤ v_f"
    nt = int(round(horas * 3600 / dt_s))
    por_foto = int(round(cada_s / dt_s))
    nf = nt // por_foto
    k = np.zeros(car["nc"]) if k0 is None else np.asarray(k0, float).copy()
    buf, entrados, salidos = 0.0, 0.0, 0.0
    out = {n: np.zeros((nf, car["nc"])) for n in ("k",)}
    out["q"] = np.zeros((nf, car["nc"] + 1))
    out["t"] = (np.arange(nf) + 1) * cada_s / 3600.0
    for n in ("espera", "N", "entrados", "salidos"):
        out[n] = np.zeros(nf)
    k_acc, q_acc = np.zeros(car["nc"]), np.zeros(car["nc"] + 1)
    for it in range(nt):
        t_h = it * dt_h
        C = C0.copy()
        if incidente is not None:
            x0, x1, h0, h1, f = incidente
            if h0 <= t_h < h1:
                C[(car["x"] >= x0) & (car["x"] < x1)] *= f
        D = np.minimum(vf * k, C)                          # what wants to leave each cell
        S = np.minimum(C, w * np.maximum(kj - k, 0.0))     # what fits in each cell
        Cd = (1.0 - delta) * C
        qi = np.where(D[:-1] <= S[1:], D[:-1], np.minimum(S[1:], Cd[1:]))
        d = demanda(t_h)
        q0 = min(d + buf / dt_h, S[0])
        buf = max(buf + (d - q0) * dt_h, 0.0)
        qn = D[-1]
        qf = np.r_[q0, qi, qn]
        k = k + (qf[:-1] - qf[1:]) * dt_h / L               # conservation, cell by cell
        entrados += q0 * dt_h
        salidos += qn * dt_h
        k_acc += k
        q_acc += qf
        if (it + 1) % por_foto == 0:
            f = (it + 1) // por_foto - 1
            out["k"][f], out["q"][f] = k_acc / por_foto, q_acc / por_foto
            out["espera"][f], out["N"][f] = buf, float(np.sum(k * L))
            out["entrados"][f], out["salidos"][f] = entrados, salidos
            k_acc[:], q_acc[:] = 0.0, 0.0
    qc = 0.5 * (out["q"][:, :-1] + out["q"][:, 1:])
    out["v"] = np.where(out["k"] > 1e-6, qc / np.maximum(out["k"], 1e-9), vf[None, :])
    out["N0"] = 0.0 if k0 is None else float(np.sum(np.asarray(k0) * L))
    return out


def cola_cola(sim, car, umbral=0.6, x_max=None):
    """Position (km) of the tail of the queue in each snapshot: the upstream boundary of the continuous queued zone
    (`v ≤ umbral·v_f`) that reaches the nearest bottleneck below `x_max`. NaN if there is no queue."""
    en_cola = sim["v"] <= umbral * car["vf"][None, :]
    out = np.full(len(sim["t"]), np.nan)
    i_max = car["nc"] - 1 if x_max is None else int(np.searchsorted(car["x"], x_max)) - 1
    for f in range(len(out)):
        i = i_max
        while i >= 0 and not en_cola[f, i]:
            i -= 1
        if i < 0 or i_max - i > 3:  # the queue has to touch the bottleneck
            continue
        while i >= 0 and en_cola[f, i]:
            i -= 1
        out[f] = car["bordes"][i + 1]
    return out


def mapa_carretera(ax, car, valor, cmap=None, vmin=0.0, vmax=0.8, titulo=None):
    """The blackboard road seen from above, coloured by `valor` (the loss of speed, usually)."""
    cmap = cmap or viz.SEQ
    norm = mpl.colors.Normalize(vmin, vmax)
    for i in range(car["nc"]):
        h = car["carriles"][i] / car["carriles"].max()
        ax.add_patch(mpl.patches.Rectangle((car["bordes"][i], (1 - h) / 2), car["dx"], h,
                                           facecolor=cmap(norm(valor[i])), edgecolor="none"))
    ax.set_xlim(car["bordes"][0], car["bordes"][-1])
    ax.set_ylim(-0.1, 1.1)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines[["left"]].set_visible(False)
    if titulo:
        ax.set_title(titulo, loc="left", fontsize=10)
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
