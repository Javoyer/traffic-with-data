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
# # Traffic with data · 1. The road and its data
#
# Before any equation, we need to know what is measured. In this chapter:
#
# 1. what a detector delivers every 5 minutes, and why that is enough to talk about density;
# 2. what a whole day of a corridor looks like on a **space-time map**, and what a queue looks like on it;
# 3. when and how data go missing: those the detector loses and those Kaggle erases on purpose;
# 4. two features of these data that will guide the whole series: speed is **bimodal** (you either drive freely or sit in a
#    queue) and the reading noise is small.
#
# The example corridor is `D12_I5_N`, the I-5 northbound in Orange County: 72.6 km in 258 links. The day is Thursday 13 June
# 2030, chosen by the lab as a typical day.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)
PANEL, FECHA = "D12_I5_N", "2030-06-13"
D = CS.dia(PANEL, FECHA)
H = np.arange(288) / 12  # hour of each reading
print(f"{PANEL}, {FECHA}: {len(D['links'])} links, from {D['bordes'][0]:.1f} to {D['bordes'][-1]:.1f} km; "
      f"erasing regime {D['regimen']}")

# %% [markdown]
# ## 1. What a detector measures
#
# Under the asphalt of each link there is an induction loop: a coil of wire that notices when a car is on top of it. The
# detector does not store every car; every 5 minutes it delivers a summary:
#
# - **flow** $q$: how many cars passed, expressed per hour (if 150 passed in 5 min, $q = 1{,}800$ veh/h);
# - **mean speed** $v$, in km/h;
# - **occupancy**: the fraction of the time that some car was covering the loop.
#
# Flow and speed give the third quantity of traffic, the **density** $k$: how many cars there are per kilometre of road at
# one moment. If 1,800 cars per hour pass a point and each one drives at 90 km/h, one kilometre of road holds the cars that
# pass during the time it takes to drive it, $1/90$ h:
#
# $$k = \frac{q}{v} = \frac{1800\ \text{veh/h}}{90\ \text{km/h}} = 20\ \text{veh/km}.$$
#
# This is the relation $q = k\,v$ (Lighthill and Whitham 1955, eqs. 1–4, p. 10): flow is how many cars there are per
# kilometre times how fast they go. Chapter 2 turns it into the road's equation of state.
#
# Let's look at a whole day at two detectors: one in the longest queue of the afternoon and another that never jams.

# %%
cola = (D["v"] <= datos.QUEUE_RATIO * D["vf"][:, None]) & D["elig"]
i_cola = int(np.argmax(cola.sum(1)))                       # the link with the most queued readings that day
libres = np.flatnonzero((cola.sum(1) == 0) & (D["elig"].mean(1) > 0.7) & (D["L"] > 0.2))
i_libre = int(libres[np.argmin(np.abs(D["mp"][libres] - (D["mp"][i_cola] - 15)))])  # a free one, 15 km upstream
print(f"queued: {D['links'][i_cola]} (km {D['mp'][i_cola]:.1f}, {D['carriles'][i_cola]:.0f} lanes), "
      f"{cola[i_cola].sum()} queued readings")
print(f"free:   {D['links'][i_libre]} (km {D['mp'][i_libre]:.1f}, {D['carriles'][i_libre]:.0f} lanes)")

fig, axes = plt.subplots(3, 1, figsize=(11, 7.4), sharex=True)
for i, col, etq in ((i_libre, viz.SERIES[0], "free"), (i_cola, viz.SERIES[1], "in the afternoon queue")):
    ok = D["elig"][i]
    n = D["carriles"][i]
    for ax, x, unidad in ((axes[0], D["q"][i] / n, "flow q (veh/h/lane)"), (axes[1], D["v"][i], "speed v (km/h)"),
                          (axes[2], D["k"][i] / n, "density k = q/v (veh/km/lane)")):
        ax.plot(H, np.where(ok, x, np.nan), color=col, label=f"{D['links'][i]}, km {D['mp'][i]:.1f} ({etq})")
        ax.set_ylabel(unidad)
axes[1].axhline(datos.QUEUE_RATIO * D["vf"][i_cola], color=viz.INK2, lw=0.8, ls="--")
axes[1].text(0.2, datos.QUEUE_RATIO * D["vf"][i_cola] + 3, "queue threshold: 0.6·v_f", fontsize=7, color=viz.INK2)
axes[0].legend(loc="upper left")
axes[2].set_xlabel("hour of the day")
axes[2].set_xticks(range(0, 25, 3))
axes[0].set_title(f"One day at two detectors of {PANEL} ({FECHA})", loc="left")
viz.nota(fig, "Reliable readings only (is_score_eligible); the gaps are lost readings. Flow and density per lane.")
CS.guardar(fig, "ch1-two-detectors")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **The free detector** (blue) draws the day of the city: almost nobody in the small hours, a rise from 5 o'clock, and a
#   plateau of 1,000–1,300 cars per hour and lane until the evening. Its speed hardly moves: with little or much traffic,
#   people drive at the free speed, ~118 km/h.
# - **The queued detector** (orange) tells another story. In the afternoon its speed collapses below half the free speed,
#   and its density shoots up. But its flow does **not** rise: it stays fixed for hours. It is what the bottleneck ahead lets
#   through; cars keep arriving, but only those the bottleneck lets out can pass: about 1,250 per hour and lane. Just before
#   the queue reached it, around 13:30, as many as ~1,550 were passing: more than the bottleneck lets out. That is why the
#   queue formed.
# - That is the first lesson of traffic: **high density does not mean high flow**. Past a certain point, more cars packed
#   together pass more slowly, and per hour fewer pass, or the same number.
#
# ## 2. A whole day: the space-time map
#
# To see the whole corridor, each reading is painted as a rectangle: time runs horizontally and position vertically (the
# real kilometres, from where the cars come from at the bottom to where they are going at the top). The colour is the **loss
# of speed** $1 - v/v_f$: light if traffic is free and dark if it is slow. The lab's convention: a link is **queued** if
# $v \le 0.6\,v_f$, that is, if it loses 40% or more.
#
# With the position in kilometres, the **slope** of any band on the map is a speed: how far it moves in km divided by how
# long it takes in hours.

# %%
perdida = np.where(D["elig"], 1 - D["v"] / D["vf"][:, None], np.nan)
fig = plt.figure(figsize=(11, 8.2))
ax = fig.add_axes([0.08, 0.3, 0.9, 0.6])
im = CS.espacio_tiempo_km(ax, perdida, D["bordes"])
ax.set_xlabel("")
ax.set_title(f"{PANEL}, {FECHA}: loss of speed 1 − v/v_f (dark = queue)", loc="left")
viz.barra_color(fig, im, [0.08, 0.95, 0.3, 0.012], ticks=[0, 0.2, 0.4, 0.6, 0.8],
                titulo="0.4 = queue threshold; grey = unreliable reading", marca=0.4)
# the main queue: head (its downstream end) and tail (the upstream one), every 5 minutes
zona = (D["mp"] > 50) & (D["mp"] < 70)
cab, fin, largo = np.full(288, np.nan), np.full(288, np.nan), np.full(288, np.nan)
for t in range(288):
    en = np.flatnonzero(cola[:, t] & zona)
    if len(en) >= 2:
        cab[t], fin[t] = D["bordes"][en.max() + 1], D["mp"][en.min()]
        largo[t] = cab[t] - fin[t]
ax.plot(H + 2.5 / 60, cab, color=viz.SERIES[1], lw=1.0, label="head of the queue")
ax.plot(H + 2.5 / 60, fin, color=viz.SERIES[2], lw=1.0, label="tail of the queue")
ax.legend(loc="lower left", frameon=True)
ax2 = fig.add_axes([0.08, 0.07, 0.9, 0.16], sharex=ax)
ax2.plot(H + 2.5 / 60, largo, color=viz.INK2)
ax2.set_ylabel("length (km)")
ax2.set_xlabel("hour of the day")
ax2.set_xticks(range(0, 25, 3))
ax2.set_title("length of the main queue", loc="left", fontsize=10)
CS.guardar(fig, "ch1-space-time")
plt.show()
nace = H[np.flatnonzero(np.isfinite(largo))[0]]
t_max = int(np.nanargmax(largo))
print(f"queued that day: {cola.sum() / D['elig'].sum():.1%} of the reliable readings")
print(f"main queue: born at {int(nace)}:{round(60 * (nace % 1)):02d}; maximum {np.nanmax(largo):.1f} km at "
      f"{int(H[t_max])}:{round(60 * (H[t_max] % 1)):02d}; head between km {np.nanmin(cab):.1f} and {np.nanmax(cab):.1f}")

# %% [markdown]
# **Reading.**
#
# - The day is light almost everywhere: **the motorway is free most of the time and over most of its length**. That day,
#   only 3% of the reliable readings are queued.
# - In the afternoon **two queues** appear, with the typical triangular shape. Each one has:
#   - a **head** (orange) that is almost still: the place where cars leave the queue and speed up again. It sits just before
#     a bottleneck, a link that lets fewer cars through than the previous ones;
#   - a **tail** (green) that moves: it goes down (towards lower kilometres, against traffic) while the queue grows, and up
#     when it dissolves. The queue grows **backwards**, towards where the cars come from.
# - The main queue is born around 13:40, reaches 13 km around 17:20 and dissolves around 19:00. Its head stays at km 65–67
#   all afternoon. The lower panel gives its length every 5 minutes: it grows for about three and a half hours and dissolves
#   in an hour and a half.
#
# Chapter 3 will show why the head stays still and how fast the tail moves: it is a **shock wave**, and its speed comes from
# counting cars.

# %% [markdown]
# ## 3. When data go missing
#
# There are two ways to be left without a reading.
#
# **The detector flickers.** Each reading carries `pct_observed`, the percentage of the 5 minutes during which the detector
# was working. The lab takes it as **reliable** (`is_score_eligible`) if it is at least 75% and it has values. Over the whole
# corridor, about 1 in 4 readings is not. But the gaps are short.

# %%
def rachas(ok):
    """Length (in readings) of each run of False in each row."""
    out = []
    for fila in ~ok:
        d = np.diff(np.r_[0, fila.astype(int), 0])
        out += list(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
    return np.array(out)


huecos = rachas(D["elig"])
print(f"reliable readings: {D['elig'].mean():.1%}")
print(f"gaps: {len(huecos):,}; of 1 reading (5 min): {np.mean(huecos == 1):.0%}; "
      f"of more than 1 hour: {np.mean(huecos > 12):.2%}")

# %% [markdown]
# Three out of four gaps (77%) are a single 5-minute reading, and almost none lasts more than an hour: **no detector is
# completely broken**. It is an even flicker, the same in all 10 corridors (76.4% of reliable readings).
#
# **Kaggle erases on purpose.** For Task 1, the competition publishes each day with a percentage of the reliable readings
# erased at random: 20% (regime R1), 30% (R2) or 50% (R3), depending on the day. The exam is to guess what was erased. This
# is what really happened and what is published, for two hours of the queue:

# %%
publicado = np.where(D["pub"] & D["elig"], perdida, np.nan)
borrado = D["elig"] & ~D["pub"]
print(f"regime {D['regimen']}: erased {borrado.sum():,} of {D['elig'].sum():,} reliable readings "
      f"({borrado.sum() / D['elig'].sum():.1%})")
t0, t1 = int(15.5 * 12), int(17.5 * 12)
sel = (D["mp"] > 48) & (D["mp"] < 70)
b = np.r_[D["mp"][sel], D["mp"][sel][-1] + D["L"][sel][-1]]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, g, tit in ((axes[0], perdida, "what happened (all the reliable readings)"),
                   (axes[1], publicado, f"what is published (regime {D['regimen']})")):
    im = CS.espacio_tiempo_km(ax, g[sel, t0:t1], b, h0=t0 / 12)
    ax.set_title(tit, loc="left", fontsize=10)
axes[1].set_ylabel("")
for ax in axes:
    CS.eje_horas(ax, 0.5)
fig.subplots_adjust(top=0.8, wspace=0.12)
viz.barra_color(fig, im, [0.13, 0.92, 0.25, 0.015], ticks=[0, 0.4, 0.8], titulo="1 − v/v_f; grey = no data", marca=0.4)
CS.guardar(fig, "ch1-mask")
plt.show()

# %% [markdown]
# **Reading.** On the right, each grey rectangle is a reading we do not see. The queue can still be recognised, but with
# holes, and some of them fall right on the edge of the queue, where the link goes from free to stopped. That is the hard
# part of Task 1 (chapter 5): inside the queue or in free traffic, the erased reading is much like the ones before and
# after; at the edge, it is not.

# %% [markdown]
# ## 4. Either free, or in a queue
#
# Put together all the reliable speeds of the corridor's nine months of `train` (some 15 million readings) and a feature
# appears that will guide the whole series.

# %%
C = datos.cubo_train(PANEL)
rel = (C["v"] / C["vf"][None, :, None])[C["elig"]]
print(f"{rel.size:,} reliable readings")
print(f"free (v ≥ 0.925·v_f): {np.mean(rel >= 0.925):.1%}; queued (v ≤ 0.6·v_f): {np.mean(rel <= 0.6):.1%}; "
      f"between 0.65 and 0.925·v_f: {np.mean((rel >= 0.65) & (rel < 0.925)):.2%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(rel, bins=np.arange(0, 1.1, 0.0125), color=viz.SERIES[0])
axes[0].set_yscale("log")
axes[0].axvspan(0.65, 0.925, color=viz.SERIES[1], alpha=0.12, lw=0)
axes[0].axvline(0.6, color=viz.INK, lw=0.8, ls="--")
axes[0].text(0.79, 3e5, "valley:\n0.65–0.925", ha="center", fontsize=8, color=viz.SERIES[1])
axes[0].text(0.585, 3e5, "queue\nthreshold", ha="right", fontsize=7, color=viz.INK2)
axes[0].set_xlabel("relative speed v/v_f")
axes[0].set_ylabel("readings (log scale)")
axes[0].set_title("Nine months of speeds: two mountains", loc="left")
# when there is a queue: day of the week × hour
en_cola = C["elig"] & (C["v"] <= 0.6 * C["vf"][None, :, None])
frac = np.array([[en_cola[C["dow"] == d][:, :, h * 12:(h + 1) * 12].sum() /
                  max(C["elig"][C["dow"] == d][:, :, h * 12:(h + 1) * 12].sum(), 1) for h in range(24)] for d in range(7)])
im = axes[1].imshow(100 * frac, aspect="auto", cmap=viz.SEQ, vmin=0, vmax=np.ceil(100 * frac.max()))
axes[1].set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
axes[1].set_xticks(range(0, 24, 3))
axes[1].set_xlabel("hour of the day")
axes[1].grid(False)
axes[1].set_title("% of readings in a queue", loc="left")
fig.colorbar(im, ax=axes[1], fraction=0.04)
CS.guardar(fig, "ch1-bimodal-timetable")
plt.show()
print(f"queued in the afternoon (14–19 h) on weekdays: {100 * frac[:5, 14:19].mean():.1f}%; "
      f"at the weekend: {100 * frac[5:, 14:19].mean():.1f}%; in the small hours (1–5 h): {100 * frac[:, 1:5].mean():.2f}%")

# %% [markdown]
# **Reading.**
#
# - **Speed is bimodal**: one huge mountain next to the free speed (from 0.95 to 1.02 of $v_f$) and another, much smaller, of
#   queues (from 0.15 to 0.45 of $v_f$, with several peaks: each bottleneck has its own queue speed). Between the two there
#   is a **valley**: between 65% and 92.5% of the free speed (some 75–108 km/h) there is only 0.14% of the readings, although
#   that range is a third of the axis. A link almost never stays at 90 km/h: it is either free or queued. That is why it
#   doesn't matter exactly where the queue threshold is put between 0.5 and 0.65: the label hardly changes. Chapter 2 gives
#   the physical explanation of the valley.
# - **Queues have a timetable.** They gather in the afternoon (from 14 to 19 h, 17% of the weekday readings are queued) and
#   there are none in the small hours. In this simulator, weekends jam *more* than weekdays (24%); in real traffic it is
#   usually the other way round. It is an oddity of the simulator to keep in mind, not a fact about the road.

# %% [markdown]
# ## 5. How wrong is a detector?
#
# Every measurement has noise. To separate the detector's noise from the real change in traffic, the lab uses the
# **variogram**: for readings $\ell$ steps apart on the same link,
#
# $$\gamma(\ell) = \tfrac12\,\mathbb{E}\big[(x_{t+\ell} - x_t)^2\big].$$
#
# If each reading is the real traffic plus an independent noise of variance $\sigma^2$, then
# $\gamma(\ell) = \sigma^2 + g(\ell)$, where $g$ is how much the real traffic changes in $\ell$ steps, with $g(0) = 0$. The
# noise is what is left when extrapolating to $\ell = 0$. If traffic changes in jumps (like a random walk,
# $g(\ell) \propto \ell$), two points are enough: $\sigma^2 = 2\gamma(1) - \gamma(2)$.
#
# Here we compare **what is measured** with that **measurement model** (real traffic plus white noise), separating free
# readings ($v \ge 0.9\,v_f$) from queued ones ($v \le 0.6\,v_f$).

# %%
def variograma(x, estado, l):
    """½·mean of (x[t+l] − x[t])² over reliable pairs in the same state, on the same link and day."""
    ok = estado[:, :, l:] & estado[:, :, :-l]
    d = (x[:, :, l:] - x[:, :, :-l])[ok]
    return 0.5 * np.mean(d.astype(float) ** 2)


rel3 = C["v"] / C["vf"][None, :, None]
filas = []
for nombre, est in (("free", C["elig"] & (rel3 >= 0.9)), ("queued", C["elig"] & (rel3 <= 0.6))):
    for magnitud, x in (("speed (km/h)", C["v"]), ("flow (veh/h/lane)", C["q"] / C["lanes"][None, :, None])):
        g1, g2 = variograma(x, est, 1), variograma(x, est, 2)
        filas.append({"state": nombre, "quantity": magnitud, "γ(1)": g1, "γ(2)": g2,
                      "noise σ": np.sqrt(max(2 * g1 - g2, 0)), "real change in 5 min": np.sqrt(max(g2 - g1, 0))})
ruido = pd.DataFrame(filas).set_index(["state", "quantity"])
ruido.round(1)

# %% [markdown]
# **Reading.**
#
# - **In free flow**, the speed noise is around 1 km/h: the detector is good. The flow per lane has a noise of a few tens of
#   cars per hour, which is what you would expect from counting cars for only 5 minutes.
# - **In a queue**, the speed noise is almost zero and what dominates is the **real change**: the queue really does move from
#   one reading to the next. If speed jumps a lot inside a queue, it isn't a bad detector; it is the queue.
# - These numbers are the one-corridor version of what the lab measured in all ten (0.8–1.7 km/h and 16–32 veh/h per lane in
#   free flow). They put a **ceiling** on any reconstruction: nobody can guess the noise. They will be back in chapter 5 (the
#   ceiling of Task 1) and in chapter 8 (the wall of noise).
#
# ## Summary
#
# - A detector gives flow and speed every 5 minutes; their quotient is the density, $k = q/v$.
# - On the space-time map, a queue is a dark triangle with its head still at a bottleneck and its tail moving against
#   traffic. Inside the queue, the flow stays fixed: the bottleneck sets it.
# - Data are missing for two reasons: the detector's flicker (short gaps, ~1 in 4 readings) and Kaggle's erasing (20, 30 or
#   50%).
# - Speed is bimodal: free or queued, with a valley between 0.65 and 0.925 of the free speed. The reading noise is small:
#   ~1 km/h and ~17 cars per hour and lane in free flow.
#
# ## To think about
#
# 1. On the space-time map, what would one particular car look like as it enters the queue, goes through it and leaves? What
#    slope would its path have in each part? (Hint: the slope of the path is its speed.)
# 2. The head of the queue stays at the same kilometre for hours, although the cars in it change all the time. What other
#    phenomena do you know where a pattern stays still while matter flows through it?
