# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Traffic with data · 4. The twin: the cell model on the real corridor
#
# The blackboard queue of chapter 3 obeyed the physics to the first decimal. But the blackboard knew everything: where the
# bottleneck was, how much it discharged and how many cars arrived. On the real corridor all that has to be **discovered**.
# This chapter tells how the lab's **twin** was built, a CTM of the real corridor, and how well it reproduces what is
# measured:
#
# 1. what changes from the blackboard to the motorway;
# 2. the bottlenecks, measured in the data;
# 3. how the twin was repaired, one piece of physics at a time;
# 4. the twin running: what is measured against what is simulated, and against the simplest rule;
# 5. where it goes wrong, and why.
#
# The code of the twin is in `src/gemelo.py` (cells and rules), `src/cuellos.py` (the bottlenecks) and `src/gemelo_t2.py`
# (the 30-minute forecast).

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import cuellos as CU  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import gemelo as G  # noqa: E402
import gemelo_t1 as GT1  # noqa: E402
import gemelo_t2 as GT2  # noqa: E402
import viz  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)
PANELES = ["D12_I5_N", "D7_I405_N"]
CUBOS = {p: datos.cubo_train(p) for p in PANELES}
for p, c in CUBOS.items():
    c["sentido"] = datos.sentido(p)
    c["feb"] = np.array([str(d).startswith("2031-02") for d in c["days"]])
    print(f"{p}: {len(c['links'])} links, {len(c['days'])} days ({c['feb'].sum()} of February)")

# %% [markdown]
# ## 1. From the blackboard to the motorway
#
# | | Blackboard (chapter 3) | Real corridor |
# |---|---|---|
# | Links | equal cells of 200 m | from 10 m to 7.8 km, each with its detector |
# | Parameters | the same along the whole road | $v_f$, $C$, $k_{jam}$ of each link, from `fd_parameters.csv` |
# | Bottlenecks | one, known | dozens per corridor, to be discovered |
# | What arrives | the demand we ask for | what a detector measures at the edge, with gaps and noise |
# | Ramps | none | 972 published ones, which move little and move it badly (section 3) |
#
# The cells are built like this (`gemelo.celdas`): each link is split into cells of 0.5 km at most, and those shorter than what
# a car covers in a 6 s tick (~0.2 km) are merged with the next one, so that the stability condition of chapter 3 holds. Each
# cell takes the smallest capacity of its links: the bottleneck rules. The twin works between **edges**, the links where it
# imposes what the detector measures: the first and the last of the corridor, and the few where the published parameters give
# $w > v_f$ and the model is not defined.

# %%
filas = []
for p, c in CUBOS.items():
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    lon, vf, cap, kj, kc = (fd[x].to_numpy(float) for x in ["length_km", "free_speed_kmh", "capacity_vph", "k_jam",
                                                            "critical_density"])
    L = len(lon)
    bordes = sorted({0, L - 1} | set(np.flatnonzero(cap / (kj - kc) > vf).tolist()))
    nc = sum(G.celdas(lon[b0 + 1:b1], vf[b0 + 1:b1], cap[b0 + 1:b1], kj[b0 + 1:b1], kc[b0 + 1:b1])["nc"]
             for b0, b1 in zip(bordes[:-1], bordes[1:]) if b1 - b0 > 1)
    filas.append({"corridor": p, "links": L, "km": lon.sum(), "edge links": len(bordes), "cells of the twin": nc})
pd.DataFrame(filas).set_index("corridor").round(1)

# %% [markdown]
# ## 2. The bottlenecks, measured in the data
#
# The lab locates the bottlenecks without looking at any map (`src/cuellos.py`, definitions of H1):
#
# - a **head of a queue** is a queued link whose downstream neighbour, with a reliable reading, is free;
# - the **bottleneck** is that downstream neighbour, and it is **usual** if its head link was one at least 20 times;
# - its **discharge** is the median of the flow it lets through while it has the queue behind it.
#
# They are calibrated with June–January and checked in February, a month that was not used.

# %%
filas, cal, feb = [], {}, {}
for p, c in CUBOS.items():
    cal[p] = CU.cuellos(p, c, ~c["feb"])
    feb[p] = CU.cuellos(p, c, c["feb"])
    h = cal[p][cal[p].habitual]
    b = CU.tasas_base(p)
    lect_feb = feb[p].n_cabeza.sum()
    en_hab = feb[p][feb[p].i.isin(h.i)].n_cabeza.sum()
    filas.append({"corridor": p, "usual bottlenecks": len(h),
                  "with a drop in published capacity": h.caida_capacidad.mean(),
                  "  (all the links)": b["caida_capacidad"] / b["n"],
                  "discharge / capacity (median)": h.ratio.median(), "discharging < 80%": (h.ratio < 0.8).mean(),
                  "February heads at a usual bottleneck": en_hab / lect_feb})
pd.DataFrame(filas).set_index("corridor").T.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.5, 1]})
p = "D12_I5_N"
c = CUBOS[p]
h = cal[p][cal[p].habitual]
fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
cap_l = fd.capacity_vph.to_numpy() / fd.lanes.to_numpy()
ax = axes[0]
ax.step(c["mp"], fd.capacity_vph.to_numpy(), where="post", color=viz.MISSING, lw=1, label="published capacity")
grupos = [(h.ratio >= 0.95, viz.SERIES[0], "discharges ≥ 95% of its capacity"),
          ((h.ratio >= 0.8) & (h.ratio < 0.95), viz.SERIES[3], "between 80 and 95%"),
          (h.ratio < 0.8, viz.SERIES[1], "below 80%")]
for m, col, etq in grupos:
    ax.scatter(c["mp"][h.j[m]], h.descarga[m], s=np.clip(h.n_cabeza[m] / 8, 8, 160), color=col, edgecolors=viz.INK,
               linewidths=0.3, zorder=3, label=etq)
ax.set_xlabel("kilometre of D12_I5_N")
ax.set_ylabel("veh/h (total)")
leg = ax.legend(loc="lower left", fontsize=7, markerscale=0.6)
ax.set_title("Where the bottlenecks are, and their discharge", loc="left", fontsize=10)
viz.nota(fig, "Each dot is a usual bottleneck (June–January); its size, how many times it had a queue behind it.")
ax = axes[1]
for j, p_ in enumerate(PANELES):
    m = cal[p_][cal[p_].habitual].merge(feb[p_][feb[p_].n_cabeza >= 10][["i", "ratio"]], on="i", suffixes=("", "_feb"))
    ax.scatter(m.ratio, m.ratio_feb, s=10, color=viz.SERIES[j], label=f"{p_} ({len(m)} bottlenecks)")
    print(f"{p_}: correlation of the discharge/capacity, Jun–Jan against February: {np.corrcoef(m.ratio, m.ratio_feb)[0, 1]:.3f}")
ax.plot([0.3, 1.1], [0.3, 1.1], color=viz.INK2, lw=0.6, ls=":")
ax.set_xlabel("discharge/capacity, June–January")
ax.set_ylabel("discharge/capacity, February")
ax.legend(fontsize=7)
ax.set_title("Each bottleneck discharges the same every month", loc="left", fontsize=10)
CS.guardar(fig, "ch4-bottlenecks")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **Queues are always born in the same places.** 98–99% of the head-of-queue readings of February fall at a usual bottleneck
#   of June–January (in the ten corridors, 99.3%).
# - **The bottlenecks are where physics says**: just downstream of a drop in the published capacity, much more often than any
#   other link (here, 87% and 69% of the bottlenecks against 33% and 20% of all the links; in the ten corridors, 75% of the
#   228 usual bottlenecks against 31%).
# - **Each bottleneck has its own discharge**, almost always below its published capacity (median 92.4% in the ten corridors)
#   and sometimes far below: one in five discharges less than 80%. It is the capacity drop of chapter 3, plus the share a merge
#   takes.
# - **And it repeats it every month**: the February discharge lies on the diagonal (correlation 0.97 and 0.91 in these two
#   corridors; 0.981 in the ten). It is a physical parameter of the bottleneck, not an accident of the month. That is why it can
#   be **calibrated**: measured in some months and used in another.

# %% [markdown]
# ## 3. How the twin was repaired, one piece of physics at a time
#
# The lab did not build the twin in one go. It followed an order: **first reproduce what is measured, then calibrate, then fill
# in**. Each step was a hypothesis with its rejection criterion written before measuring (H6d–H6g). The test bench: February
# 2031, the ten corridors; at each 5-minute reading the twin is given the measured state and left to run; after 15 minutes it
# is compared with what happened. The rival is **persistence**, "everything stays as it is now".
#
# | Step | Piece of physics | On the road | Error at 15 min where not free (km/h) |
# |---|---|---|---:|
# | H6d | the CTM with what is published | the bottleneck lets through its published capacity and its queue drains | 29.1 |
# | H6e | the discharge of each bottleneck (228 parameters) | each bottleneck lets through what it really does with a queue | 24.8 |
# | H6f | a cell boundary at each bottleneck | the head of the queue stops leaking (at the head: from 41.7 to 28.7) | 22.8 |
# | H6g | without the published ramps | the phantom queues disappear (in free flow: from 7.8 to 5.4) | 22.3 |
# | — | **persistence** | "everything stays as it is now" | **15.6** |
#
# Each row is a sentence about traffic:
#
# - **H6e**: with the published capacity, the twin's bottleneck let through more cars than really pass, and its queue drained in
#   minutes. Telling each bottleneck how much it discharges cut the error by 4.3 km/h, and it took one number per bottleneck:
#   with a single ratio for all of them, the error went up by 3.2 km/h.
# - **H6f**: when the head of a queue and the exit of its bottleneck fell in the same cell, that cell was half stopped and half
#   free, its mean density did not reach that of a queue, and the law of the bottleneck was not triggered. Drawing the cell
#   boundary right at the bottleneck (as Wang and Papageorgiou 2005, p. 145, ask for) repaired the head.
# - **H6g**: the published ramps do not move the mainline: when the net ramp flow of a link goes up or down, the jump in the
#   mainline flow does not follow (correlation 0.003). The simulator had ramps in those places, but with other flows. Removing
#   them got rid of false cars; in exchange, the tail of the queue fell short.
#
# And there was a mistake of the kind that teach: until H6d, the twin was running **backwards** in five corridors, because the
# published topology says that in the S and W corridors traffic goes towards decreasing kilometres, and in the data it goes
# towards increasing ones. The physics itself gave it away: the queues had their head still at the end with the higher
# kilometre. Correcting it cut the error in those corridors from 57.8 to 37.8 km/h.
#
# The final twin, that of H6g, is the one used in the rest of the series. It runs now.

# %% [markdown]
# ## 4. The twin running
#
# For each February reading, every 5 minutes from 0:00 to 23:30, the twin starts with the density measured on each link
# ($k = q/v$; where there is no reliable reading, the last one of the day) and runs for 30 minutes **without any correction**,
# with the edges frozen at their last value and the bottlenecks calibrated with June–January (`gemelo_t2.pronostico`, the same
# one used in Task 2). Its forecast at 5, 10, …, 30 minutes is compared with what was measured. The rival, persistence, repeats
# the speed measured at the start.

# %%
def ultimo_valor(x):
    """Fill each series forwards in time (last axis), without crossing from one day to the next."""
    n = x.shape[-1]
    idx = np.where(np.isfinite(x), np.arange(n), -1)
    idx = np.maximum.accumulate(idx, axis=-1)
    return np.where(idx >= 0, np.take_along_axis(x, np.maximum(idx, 0), axis=-1), np.nan)


RES = {}
for p, c in CUBOS.items():
    dias = np.flatnonzero(c["feb"])
    desc = GT1.descargas(p, c, ~c["feb"])                      # bottlenecks calibrated with June–January
    vis = c["elig"][dias]
    Kd = np.where(vis, c["q"][dias] / np.maximum(c["v"][dias], 1.0), np.nan)
    Vd = np.where(vis, c["v"][dias], np.nan)
    K_arr = ultimo_valor(Kd)                                   # the starting state: the last reading of the day
    T_ = np.arange(0, 288 - 6)                                 # starts every 5 min
    nd, L = len(dias), len(c["links"])
    K0 = K_arr[:, :, T_].transpose(0, 2, 1).reshape(-1, L)     # windows = (day, start)
    Vg = GT2.pronostico(p, c["links"], c["sentido"], K0, desc).reshape(nd, len(T_), L, 6)
    RES[p] = {"dias": dias, "T": T_, "Vg": Vg, "Vd": Vd, "desc": desc}
    print(f"{p}: {nd * len(T_):,} starts of the twin, {len(desc)} calibrated bottlenecks")

# %%
def errores(p):
    """RMSE (km/h) of the twin and of persistence at each horizon, where the truth is not free and where it is free."""
    r, c = RES[p], CUBOS[p]
    vf = c["vf"][None, None, :]
    filas = []
    for hz in range(1, 7):
        T_ = r["T"]
        verdad = r["Vd"][:, :, T_ + hz].transpose(0, 2, 1)     # (days, starts, links), like the twin
        arranque = r["Vd"][:, :, T_].transpose(0, 2, 1)
        gem = r["Vg"][:, :, :, hz - 1]
        ok = np.isfinite(verdad) & np.isfinite(arranque) & np.isfinite(gem)
        for estado, m in (("not free", ok & (verdad < 0.9 * vf)), ("free", ok & (verdad >= 0.9 * vf))):
            filas.append({"corridor": p, "minutes": 5 * hz, "state": estado, "readings": int(m.sum()),
                          "twin": np.sqrt(np.mean((gem - verdad)[m] ** 2)),
                          "persistence": np.sqrt(np.mean((arranque - verdad)[m] ** 2))})
    return pd.DataFrame(filas)


ERR = pd.concat([errores(p) for p in PANELES], ignore_index=True)
ERR[ERR.minutes.isin([5, 15, 30])].set_index(["corridor", "state", "minutes"]).round(2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, p in zip(axes, PANELES):
    e = ERR[(ERR.corridor == p) & (ERR.state == "not free")]
    ax.plot(e.minutes, e.twin, marker="o", color=viz.SERIES[2], label="twin (calibrated physics)")
    ax.plot(e.minutes, e.persistence, marker="o", color=viz.INK2, label="persistence (“everything stays the same”)")
    ax.set_xlabel("minutes after the start")
    ax.set_title(f"{p}: February readings that are not free", loc="left", fontsize=10)
    ax.set_xticks(range(5, 31, 5))
axes[0].set_ylabel("RMSE of speed (km/h)")
axes[0].legend()
CS.guardar(fig, "ch4-horizon")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **At 5 minutes it loses in both corridors**: the twin starts from a snapshot with gaps, and already in its first step it
#   departs from what is measured; persistence, at 5 minutes, is almost always right.
# - **As the horizon grows, persistence gets worse faster**, because queues move and it does not. In **`D7_I405_N`** the twin
#   catches it before 15 minutes and at 30 it clearly beats it (17.2 against 22.1 km/h). It is the corridor with the most
#   queueing of the ten, and the one where no bottleneck discharges below 80% of what is published: there, the calibrated
#   physics is the right one.
# - In **`D12_I5_N`** the twin only draws level at 30 minutes (28.1 against 28.2).
# - It is the pattern of the ten corridors (H6g): at 15 minutes, the twin wins in two and loses in the rest; overall, 22.3 km/h
#   against 15.6 for persistence.
#
# Where does it go wrong? One February day of `D12_I5_N`, with the twin restarted from what is measured every 30 minutes:

# %%
p = "D12_I5_N"
r, c = RES[p], CUBOS[p]
fecha = "2031-02-12"
d = int(np.flatnonzero(np.array([str(x) for x in c["days"][r["dias"]]]) == fecha)[0])
dia_sim = np.full((len(c["links"]), 288), np.nan)
for T0 in range(0, 282, 6):                                   # a new start every 30 min
    dia_sim[:, T0 + 1:T0 + 7] = r["Vg"][d, T0]
real = r["Vd"][d]
bordes_km = np.r_[c["mp"], c["mp"][-1] + c["length"][-1]]
h0, h1 = 12, 21
sl = slice(h0 * 12, h1 * 12)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharex=True, sharey=True)
perd = lambda v: 1 - v / c["vf"][:, None]  # noqa: E731
im0 = CS.espacio_tiempo_km(axes[0], perd(real)[:, sl], bordes_km, h0=h0)
CS.espacio_tiempo_km(axes[1], perd(dia_sim)[:, sl], bordes_km, h0=h0)
im2 = CS.espacio_tiempo_km(axes[2], (dia_sim - real)[:, sl], bordes_km, h0=h0, cmap=viz.DIV,
                           norm=TwoSlopeNorm(0, -60, 60))
for ax, tit in zip(axes, ["what was measured", "the twin, restarted every 30 min", "error: twin − measured (km/h)"]):
    ax.set_title(tit, loc="left", fontsize=10)
    ax.set_ylim(20, 72.6)
for ax in axes[1:]:
    ax.set_ylabel("")
fig.subplots_adjust(top=0.8, wspace=0.06)
viz.barra_color(fig, im0, [0.13, 0.92, 0.2, 0.015], ticks=[0, 0.4, 0.8], titulo="1 − v/v_f", marca=0.4)
viz.barra_color(fig, im2, [0.68, 0.92, 0.2, 0.015], titulo="blue = the twin is slower; red = faster")
viz.suptitulo(fig, f"{p}, {fecha}, {h0}:00 to {h1}:00", y=1.0)
CS.guardar(fig, "ch4-day")
plt.show()

# %% [markdown]
# **Reading.** The twin reproduces **where** the queues are and their **body**: the dark part in the centre matches. The errors
# gather at the **edges** of the queue: red bands (the twin is free where reality is already queued) and blue ones (the twin is
# still queued where reality has already cleared), above all at the tail of the queue, the upstream end, which is the one that
# moves. Every 30 minutes the twin is restarted from what is measured and the error begins again.
#
# ## 5. Where it goes wrong, and why
#
# Each February reading is classified by its position relative to the queue at that moment (what is measured):
#
# - **head**: queued, with the downstream neighbour free;
# - **tail**: queued, with the upstream neighbour free;
# - **body**: queued, with both neighbours queued;
# - **before the queue**: free, with the downstream neighbour queued (where the queue will arrive if it grows).

# %%
def posiciones(V, vf):
    """Class of each reading (days, links, steps) by its position relative to the measured queue."""
    q = V <= 0.6 * vf[None, :, None]
    lib = np.isfinite(V) & ~q
    abajo_lib = np.zeros_like(q)
    abajo_lib[:, :-1] = lib[:, 1:]
    arriba_lib = np.zeros_like(q)
    arriba_lib[:, 1:] = lib[:, :-1]
    abajo_q = np.zeros_like(q)
    abajo_q[:, :-1] = q[:, 1:]
    return {"head": q & abajo_lib, "tail": q & arriba_lib & ~abajo_lib, "body": q & ~abajo_lib & ~arriba_lib,
            "before the queue": lib & abajo_q}


filas = []
hz = 3  # 15 minutes
for p in PANELES:
    r, c = RES[p], CUBOS[p]
    T_ = r["T"]
    verdad = r["Vd"][:, :, T_ + hz]                          # (days, links, starts)
    arranque = r["Vd"][:, :, T_]
    gem = r["Vg"][:, :, :, hz - 1].transpose(0, 2, 1)
    ok = np.isfinite(verdad) & np.isfinite(arranque) & np.isfinite(gem)
    for nombre, m in posiciones(verdad, c["vf"]).items():
        m = m & ok
        filas.append({"corridor": p, "position": nombre, "readings": int(m.sum()),
                      "twin": np.sqrt(np.mean((gem - verdad)[m] ** 2)),
                      "bias of the twin": np.mean((gem - verdad)[m]),
                      "persistence": np.sqrt(np.mean((arranque - verdad)[m] ** 2))})
POS = pd.DataFrame(filas).set_index(["corridor", "position"])
POS.round(1)

# %% [markdown]
# **Reading.**
#
# - **In the body of the queue** its error is smallest (19 km/h in `D12_I5_N`; 11 in `D7_I405_N`, where it beats persistence)
#   and it has almost no bias: what happens inside a queue is set by the bottleneck and the triangle, and both are calibrated.
# - **At the head** it is as wrong as persistence (27–31 km/h): the head is still at the bottleneck, and the bottleneck is in
#   the right place (H6f).
# - **At the tail of the queue and just before it**, the error is largest (36–51 km/h), and the **bias** says in which
#   direction: at the tail, the twin is too fast (+17 to +31 km/h: it leaves free what is already queued) and just before it,
#   too slow (−18 to −29: it puts a queue where there isn't one yet). The tail of its queue is somewhere else.
#
# **Why.** The tail of a queue is a shock, and its speed is $U = (q_2 - q_1)/(k_2 - k_1)$ (chapter 3). The twin knows $q_2$ and
# $k_2$ (the bottleneck sets them), but it takes $q_1$, **what arrives**, from the upstream edge, which is kilometres away, and
# in between the mainline gains and loses cars through ramps whose real flow is not published. In chapter 3, an error of
# ~300 veh/h in what arrives was enough to spoil the speed of the tail; over 15 minutes, an error of 200 veh/h is half a
# kilometre of queue. **The twin has the physics right and the input wrong.**
#
# The lab tried to learn that input from the mainline itself: with the "typical" ramps of each hour (H6h) or with those of the
# day itself (H6i). Both were refuted: what changes from one day to another lives in the queues, not in cars coming in.
#
# ## Summary
#
# - The twin is the CTM of chapter 3 with the cells of the real corridor, the published parameters and three physical repairs:
#   the measured discharge of each bottleneck, a cell boundary at each bottleneck, and no published ramps.
# - The bottlenecks are the big success: always the same ones, at capacity drops, with a discharge of their own that repeats
#   every month (correlation 0.981).
# - The twin reproduces where the queues are, their head and their body. It fails at the tail, which depends on what arrives.
# - On its own, it loses to persistence in most corridors. That is why, in the tasks, the lab does not use it on its own but as
#   an **input** to a trained model (chapters 5 and 6).
#
# ## To think about
#
# 1. The twin beats persistence in `D7_I405_N`, the corridor with the most queueing. Why do you think physics helps more where
#    there are more queues? (Hint: what does persistence do when the queue moves?)
# 2. If you could place **one** more detector on the corridor to improve the twin, where would you put it: at a bottleneck, in
#    the middle of a long link or right on a ramp? Reason it out with the shock formula.
