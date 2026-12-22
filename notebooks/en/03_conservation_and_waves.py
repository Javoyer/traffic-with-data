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
# # Traffic with data · 3. Conservation, waves and the cell model
#
# Chapter 2 gave the equation of state: each density has its flow. The dynamics is missing: how density changes with time.
# One more idea is enough, the oldest in physics: **cars neither appear nor vanish**. With it:
#
# 1. the **continuity equation** comes from counting cars in a box;
# 2. together with the triangle, it gives the **LWR** model (Lighthill, Whitham and Richards, 1955–56), with its **waves**
#    and its **shocks**;
# 3. the bottleneck is written as **demand and supply**, with the **capacity drop**;
# 4. everything fits in a twenty-line program, Daganzo's **cell transmission model** (CTM), in which you can watch a queue
#    being born, growing and dissolving;
# 5. and it is compared with a real queue.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import TwoSlopeNorm

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import cuellos as CU  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Counting cars in a box
#
# Take a piece of motorway between kilometres $x$ and $x + \Delta x$. There are $N(t)$ cars inside. During a short time
# $\Delta t$, $q(x)\,\Delta t$ cars come in at the back and $q(x + \Delta x)\,\Delta t$ go out at the front. Since there are
# no other doors (no ramps, for now):
#
# $$N(t + \Delta t) = N(t) + \Delta t\,\big[\,q(x) - q(x + \Delta x)\,\big].$$
#
# It is the bookkeeping of a warehouse: today's stock = yesterday's + what came in − what went out. Daganzo uses it as it is,
# cell by cell (1993, eq. 1a, p. 5).
#
# Now shrink the box. With $N = k\,\Delta x$, dividing by $\Delta t\,\Delta x$ and letting both go to zero, the quotients
# become derivatives:
#
# $$\frac{\partial k}{\partial t} + \frac{\partial q}{\partial x} = 0.$$
#
# The derivatives are **partial** because $k$ and $q$ depend on two variables, position and time: $\partial k/\partial t$ is
# how the density changes at a fixed point of the road (what a detector sees), and $\partial q/\partial x$ is how the flow
# changes along the road at one moment (what an aerial photo would see). The equation says something very concrete: **if more
# goes out than comes in, density falls**. It is the continuity equation, the same one that conserves the mass of a fluid or
# electric charge.
#
# With ramps, the equation gains a term of sources and sinks: what comes in through the on-ramps minus what goes out through
# the off-ramps (Helbing 2001, eq. 110). Task 3 of the competition scores exactly this bookkeeping.

# %% [markdown]
# ## 2. Closing the equation: waves
#
# One equation with two unknowns, $k$ and $q$, is not enough. This is where chapter 2 comes in: flow is a function of density,
# $q = Q(k)$. By the chain rule, $\partial q/\partial x = Q'(k)\,\partial k/\partial x$, and we get
#
# $$\frac{\partial k}{\partial t} + Q'(k)\,\frac{\partial k}{\partial x} = 0.$$
#
# This is the **LWR model**. To read it, try a solution of the form $k(x, t) = f(x - c\,t)$: any density profile that moves
# without changing shape at speed $c$. Substituting, $-c f' + Q'(k) f' = 0$, so
#
# $$c = Q'(k) = \frac{dq}{dk}.$$
#
# **Changes in density travel at the speed of the slope of the diagram** (Lighthill and Whitham 1955, eq. 7, p. 11). With the
# triangle there are only two slopes:
#
# - in **free flow**, $c = +v_f$: a change travels forwards, with the cars (you can see a platoon that enters go past the
#   detectors at 117 km/h);
# - in **congestion**, $c = -w$: a change travels **backwards**, against the cars, at ~25 km/h. A braking at the head of a
#   queue arrives 2 km further back 5 minutes later.
#
# This already says something useful for Task 1: to guess a blind detector, the neighbour that brings the information is the
# one **upstream** if traffic is free, and the one **downstream** if it is queued.
#
# ## 3. Shocks: the front of a queue
#
# When a free state $(k_1, q_1)$ catches up with a congested one $(k_2, q_2)$ further on, the density jumps at a front: a
# **shock**. It is the tail of a queue. At what speed $U$ does it move? Once again, we count cars: those crossing the front
# per hour, seen from the front, must be the same on both sides. On one side they go at $v_1$ and the front at $U$, so
# $k_1 (v_1 - U) = q_1 - k_1 U$ cross it; on the other, $q_2 - k_2 U$. Setting them equal,
#
# $$U = \frac{q_2 - q_1}{k_2 - k_1}$$
#
# (Lighthill and Whitham 1955, eq. 6, p. 11; Daganzo 1993, eq. 4, p. 12). It is the **slope of the chord** joining the two
# states on the diagram. If more cars reach the queue than leave it ($q_1 > q_2$), $U < 0$ and the queue grows backwards; if
# fewer arrive, $U > 0$ and it shrinks.

# %% [markdown]
# ## 4. The bottleneck: demand and supply
#
# At the boundary between two links, how many cars pass? Jin, Gan and Lebacque (2013, pp. 5–6) write it with two functions of
# the triangle:
#
# - the **demand** of the link behind, what it would like to send: $D(k) = \min\{v_f\,k,\ C\}$. In free flow, everything it
#   carries; in a queue, its capacity;
# - the **supply** of the link ahead, what it can take: $S(k) = \min\{C,\ w\,(k_{jam} - k)\}$. In free flow, its capacity; in
#   a queue, the space it has left.
#
# The smaller of the two passes: $q = \min\{D_{behind},\ S_{ahead}\}$. If the link ahead is a **bottleneck** (fewer lanes,
# less capacity) and the demand does not fit, a queue forms behind it.
#
# And one detail that matters: **once the queue has formed, the bottleneck lets through somewhat less than its capacity**.
# Cars leave the queue accelerating and leave gaps. This is the **capacity drop**. Jin writes it like this (eq. 5, p. 6): if
# the demand fits, all of it passes; if it does not, at most $(1 - \Delta)\,C$ passes. Measured at two real bottlenecks in
# Toronto, the drop is 4–10% (Cassidy and Bertini 1999); at the 228 bottlenecks of these data, the median discharge with a
# queue is 92.4% of the published capacity, $\Delta \approx 0.076$ (chapter 4).
#
# ## 5. The cell model (CTM)
#
# Daganzo (1993, eqs. 1b and 6) turns all of the above into an algorithm. The motorway is cut into cells of length $\Delta x$
# and time into ticks $\Delta t$. In each tick:
#
# 1. at each boundary between cells, $q = \min\{D_{behind},\ S_{ahead}\}$ passes (with the capacity drop if it does not fit);
# 2. each cell updates its cars with the bookkeeping of section 1.
#
# The only condition is that no car skips a cell in one tick: $v_f\,\Delta t \le \Delta x$ (Daganzo's stability condition, of
# the CFL kind, p. 6). With 200 m cells and $v_f$ = 110 km/h, the tick is 6 s. The code is in `src/curso_sim.py`
# (`simular`); its heart is four lines:
#
# ```python
# D = np.minimum(vf * k, C)                          # what wants to leave each cell
# S = np.minimum(C, w * np.maximum(kj - k, 0.0))     # what fits in each cell
# qi = np.where(D[:-1] <= S[1:], D[:-1], np.minimum(S[1:], (1 - delta) * C[1:]))
# k = k + (q_in - q_out) * dt / dx                   # conservation, cell by cell
# ```
#
# That is all. Neither the waves nor the shocks are programmed: **they come out on their own** (Daganzo, p. 13).

# %% [markdown]
# ## 6. A blackboard queue
#
# An invented motorway, 16 km long with 3 lanes, that loses one between km 12 and 13.6: a bottleneck. Per lane, $v_f$ =
# 110 km/h, $C$ = 2,000 veh/h and $k_{jam}$ = 100 veh/km, so the motorway carries up to 6,000 veh/h and the bottleneck 4,000.
# The demand arriving at the entrance is that of a rush hour: 3,000 veh/h, rising to 4,400 in half an hour, holding for an
# hour and a half and falling again. The capacity drop is that of the lab's twin, $\Delta$ = 0.044.

# %%
car = CS.carretera(largo_km=16, dx=0.2, carriles=3, vf=110, C_carril=2000, kjam_carril=100, cuellos=[(12.0, 13.6, 2)])
BASE, PICO, DELTA = 3000.0, 4400.0, 0.044


def hora_punta(t, base=BASE, pico=PICO):
    """Demand at the entrance (veh/h): base, rises from 0.5 to 1 h, peak until 2.5 h, falls until 3 h."""
    return float(np.interp(t, [0, 0.5, 1.0, 2.5, 3.0, 99], [base, base, pico, pico, base, base]))


K0 = np.full(car["nc"], BASE / 110)  # starts with the base demand already on the road, in free flow
sim = CS.simular(car, hora_punta, horas=5.0, delta=DELTA, cada_s=60, k0=K0)
print(f"{car['nc']} cells of {car['dx'] * 1000:.0f} m; 6 s tick; w = {car['w'][0]:.2f} km/h")
print(f"conservation: |cars inside − (initial + in − out)| maximum = "
      f"{np.max(np.abs(sim['N'] - (sim['N0'] + sim['entrados'] - sim['salidos']))):.1e} cars")

# %% [markdown]
# The first check is the bookkeeping: over five hours of simulation, the cars inside the road are exactly those that came in
# minus those that went out, up to the computer's rounding. The model conserves cars **by construction**.
#
# Now, the predictions of section 3, made by hand before looking at the simulation:

# %%
w3, kj3, cap_b = car["w"][0], car["kjam"][0], car["C"][int(12.5 / 0.2)]
q_cola = (1 - DELTA) * cap_b                      # what leaves the bottleneck with a queue
k_cola = kj3 - q_cola / w3                        # the queue, on the congested branch of 3 lanes
k_pico, k_base = PICO / 110, BASE / 110           # what arrives, in free flow
U_crece = CS.velocidad_choque(PICO, k_pico, q_cola, k_cola)
U_baja = CS.velocidad_choque(BASE, k_base, q_cola, k_cola)
print(f"state of the queue: q = {q_cola:,.0f} veh/h, k = {k_cola:.1f} veh/km, v = {q_cola / k_cola:.1f} km/h")
print(f"speed of the tail of the queue, from the formula: growing {U_crece:+.2f} km/h; dissolving {U_baja:+.2f} km/h")

xf = CS.cola_cola(sim, car, x_max=12.0)
t = sim["t"]
fases = {"grows": (1.3, 2.4, U_crece), "dissolves": (3.2, 4.1, U_baja)}
for nombre, (a, b, U) in fases.items():
    g = (t > a) & (t < b) & np.isfinite(xf)
    pend = np.polyfit(t[g], xf[g], 1)[0]
    print(f"  {nombre}: the tail of the simulated queue moves at {pend:+.2f} km/h (formula: {U:+.2f})")

# %%
perd = 1 - sim["v"] / car["vf"][None, :]
fig = plt.figure(figsize=(11, 7.4))
ax = fig.add_axes([0.08, 0.36, 0.88, 0.54])
im = CS.espacio_tiempo_km(ax, perd.T, car["bordes"], h0=0.0, dt_h=1 / 60)
ax.axhspan(12.0, 13.6, color=viz.SERIES[1], alpha=0.06, lw=0)
ax.text(0.05, 12.8, "bottleneck: 2 lanes", fontsize=8, color=viz.SERIES[1], va="center")
for nombre, (a, b, U) in fases.items():
    g = (t > a) & (t < b) & np.isfinite(xf)
    CS.recta(ax, t[g][0], xf[g][0], U, t[g][-1] - t[g][0], color=viz.SERIES[1], lw=1.5, ls="--")
ax.text(1.2, 6.3, f"shock formula:\n{U_crece:+.1f} km/h", fontsize=8, color=viz.SERIES[1])
ax.text(3.45, 6.0, f"{U_baja:+.1f} km/h", fontsize=8, color=viz.SERIES[1])
ax.set_xlabel("")
ax.set_title("A blackboard queue: loss of speed 1 − v/v_f (dark = queue)", loc="left")
viz.barra_color(fig, im, [0.08, 0.95, 0.3, 0.012], ticks=[0, 0.4, 0.8], titulo="1 − v/v_f", marca=0.4)
ax2 = fig.add_axes([0.08, 0.07, 0.88, 0.2], sharex=ax)
ax2.plot(t, [hora_punta(x) for x in t], color=viz.INK2, label="demand at the entrance")
ax2.plot(t, sim["q"][:, int(12.0 / 0.2)], color=viz.SERIES[0], label="flow entering the bottleneck")
ax2.plot(t, sim["q"][:, int(13.6 / 0.2)], color=viz.SERIES[2], ls="--", label="flow leaving the bottleneck")
ax2.axhline(cap_b, color=viz.SERIES[1], lw=0.7, ls=":")
ax2.text(0.02, cap_b + 60, "capacity of the bottleneck", fontsize=7, color=viz.SERIES[1])
ax2.set_ylim(2000, 4800)
ax2.set_ylabel("veh/h")
ax2.set_xlabel("hour of the simulation")
ax2.legend(loc="lower center", fontsize=7, ncol=3)
CS.guardar(fig, "ch3-blackboard-queue")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **The queue is born at the bottleneck**, when the arriving demand exceeds the 4,000 veh/h that fit in two lanes. Its head
#   stays still at km 12, where the two lanes begin, for the whole rush hour.
# - **The tail of the queue is a shock**: it moves back at −5.6 km/h while 4,400 veh/h arrive, and comes in at +7.1 km/h when
#   3,000 arrive again. The dashed straight lines are the formula $U = (q_2 - q_1)/(k_2 - k_1)$ written before simulating:
#   the simulation follows them to the first decimal. The CTM knows nothing about shocks; it makes them on its own.
# - **The bottom panel is the capacity drop in action**: before the queue, the bottleneck gets to pass its 4,000 veh/h; once
#   the queue has formed, only 3,824 ($(1 - \Delta) C$). The difference between what arrives and what leaves stays in the
#   queue, and that is why it grows.
# - The shape is that of chapter 1: a triangle with its head still and a tail that goes out and comes back. The blackboard
#   queue dissolves faster than it grew because at the end the difference between what leaves and what arrives is larger
#   (824 against 576 veh/h).
#
# The same thing, as density profiles at five moments:

# %%
instantes = [0.75, 1.5, 2.5, 3.5, 4.5]
fig, axes = plt.subplots(len(instantes), 1, figsize=(10, 7.6), sharex=True)
for ax, h in zip(axes, instantes):
    f = int(np.argmin(np.abs(t - h)))
    ax.fill_between(car["x"], 0, sim["k"][f] / car["carriles"], step="mid", color=viz.SERIES[0], alpha=0.25, lw=0)
    ax.step(car["x"], sim["k"][f] / car["carriles"], where="mid", color=viz.SERIES[0])
    ax.axhline(car["kc"][0] / 3, color=viz.INK2, lw=0.6, ls=":")
    ax.axvspan(12.0, 13.6, color=viz.SERIES[1], alpha=0.06, lw=0)
    ax.set_ylim(0, 60)
    ax.set_ylabel("veh/km/lane", fontsize=7)
    ax.text(0.1, 45, f"t = {int(h)}:{round(60 * (h % 1)):02d} h", fontsize=8, color=viz.INK)
axes[0].text(15.9, car["kc"][0] / 3 + 2, "critical density", fontsize=7, color=viz.INK2, ha="right")
axes[-1].set_xlabel("position (km); traffic moves to the right")
axes[0].set_title("The density along the road at five moments", loc="left")
CS.guardar(fig, "ch3-profiles")
plt.show()

# %% [markdown]
# Before the rush hour the density is low and uniform. At 1:30 there is a step: behind the bottleneck, a queue of ~40 veh/km
# per lane; ahead, free traffic. At 2:30 the queue takes up almost 8 km. At 3:30 it is shrinking from the back, and at 4:30
# nothing is left. At the bottleneck itself (shaded) the density per lane is higher than ahead: the same cars fit in two
# lanes.
#
# And in motion (it is saved as a GIF in `figures/en/ch3-queue.gif`):

# %%
fig, (axr, axk) = plt.subplots(2, 1, figsize=(8, 3.6), gridspec_kw={"height_ratios": [1, 2.2]}, sharex=True)
fotos = list(range(0, len(t), 3))
ln, = axk.step(car["x"], sim["k"][0] / car["carriles"], where="mid", color=viz.SERIES[0])
axk.axhline(car["kc"][0] / 3, color=viz.INK2, lw=0.6, ls=":")
axk.set_ylim(0, 60)
axk.set_xlim(0, 16)
axk.set_ylabel("veh/km/lane")
axk.set_xlabel("position (km)")
reloj = axr.text(0.0, 1.25, "", fontsize=9, color=viz.INK, transform=axr.transAxes)


def dibujar(f):
    axr.clear()
    CS.mapa_carretera(axr, car, np.clip(perd[f], 0, 0.8))
    axr.set_xlim(0, 16)
    reloj = axr.text(0.0, 1.15, f"t = {int(t[f])}:{int(round(60 * (t[f] % 1))):02d} h · demand "
                     f"{hora_punta(t[f]):,.0f} veh/h · dark = slow", fontsize=8, color=viz.INK, transform=axr.transAxes)
    ln.set_ydata(sim["k"][f] / car["carriles"])
    return ln, reloj


anim = FuncAnimation(fig, dibujar, frames=fotos, blit=False)
anim.save(viz.carpeta() / "ch3-queue.gif", writer=PillowWriter(fps=10), dpi=80)
plt.close(fig)
print(f"GIF: {len(fotos)} frames, {(viz.carpeta() / 'ch3-queue.gif').stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# ![The blackboard queue in motion](../../figures/en/ch3-queue.gif)
#
# ## 7. Three experiments
#
# ### 7a. How much does the capacity drop matter?
#
# The same rush hour with three drops: none, that of the twin (4.4%) and the median measured at the bottlenecks of these data
# (7.6%). We measure the maximum length of the queue, how long it lasts and the **car-hours in the queue**: the sum, over all
# the cars, of the time they spent in it.

# %%
filas = []
for d in (0.0, 0.044, 0.076):
    s_ = CS.simular(car, hora_punta, horas=6.0, delta=d, cada_s=60, k0=K0)
    en = (s_["v"] <= 0.6 * car["vf"][None, :])
    largo = en.sum(1) * car["dx"]
    horas_cola = np.sum((s_["k"] * car["dx"])[en]) / 60
    q2 = (1 - d) * cap_b
    filas.append({"drop Δ": d, "discharge of the bottleneck (veh/h)": q2, "maximum length (km)": largo.max(),
                  "duration (h)": en.any(1).sum() / 60, "car-hours in the queue": horas_cola,
                  "U while growing (km/h)": CS.velocidad_choque(PICO, k_pico, q2, kj3 - q2 / w3)})
caida = pd.DataFrame(filas).set_index("drop Δ")
caida.round(2)

# %% [markdown]
# **Reading.** With the same demand, going from no drop to the median of these data (the bottleneck lets through 7.6% less
# with a queue) stretches the maximum queue from 6.6 to 10.6 km, and multiplies the car-hours in the queue by 2.5. A small
# capacity drop has a large effect because what makes the queue grow is the **difference** between what arrives and what
# leaves, and that difference is small: here, 400 veh/h without a drop against 704 with the median drop.
#
# ### 7b. A wave inside the queue
#
# During the queue, at 1:45, an incident closes half the motorway just after the bottleneck for 10 minutes. In congestion,
# section 2 predicts that this disturbance travels **backwards at $w$**.

# %%
inc = (13.6, 14.0, 1.75, 1.75 + 10 / 60, 0.5)
sim_i = CS.simular(car, hora_punta, horas=5.0, delta=DELTA, cada_s=60, k0=K0, incidente=inc)
dk = (sim_i["k"] - sim["k"]) / car["carriles"][None, :]
fig, ax = plt.subplots(figsize=(10, 4.4))
im = CS.espacio_tiempo_km(ax, dk.T, car["bordes"], h0=0, dt_h=1 / 60, cmap=viz.DIV, norm=TwoSlopeNorm(0, -30, 30))
i12 = int(round(12.0 / car["dx"])) - 1                  # last 3-lane cell before the bottleneck
t_entra = t[np.flatnonzero(dk[:, i12] > 5)[0]]          # when the disturbance enters the queue
CS.recta(ax, t_entra, 12.0, -w3, 0.25, color=viz.INK, lw=1.2, ls="--")
ax.text(t_entra + 0.28, 10.0, f"slope −w = −{w3:.1f} km/h", fontsize=8, color=viz.INK)
ax.set_xlim(1.4, 3.6)
ax.set_ylim(4, 16)
ax.set_title("What a 10-min incident changes in the density (red = more cars per km)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.03, label="Δk (veh/km/lane)")
CS.guardar(fig, "ch3-incident-wave")
plt.show()

# %% [markdown]
# **Reading.** The red band is the disturbance: more cars per km behind the incident. First it fills the bottleneck
# (km 12–13.6) and, on entering the queue, it travels backwards through it exactly with slope $-w$ (the dashed straight
# line). Ahead of the incident (km 14–16, blue), while it lasts, fewer cars pass. When the band reaches the tail of the queue,
# around km 6, it pushes it back: the queue ends up longer than without the incident (the red band that follows the tail) and
# takes longer to dissolve (the band on the right). It is what a driver in a queue feels when, for no apparent reason,
# everybody brakes: the news of something that happened kilometres ahead, minutes earlier.
#
# ### 7c. The bistable band
#
# Now a **constant** demand of 3,900 veh/h: less than the capacity of the bottleneck (4,000), but more than it discharges with
# a queue (3,824). Is there a queue or not? It is simulated twice: as it is, and with a 5-minute braking at the bottleneck at
# 1:00.

# %%
constante = lambda t_: 3900.0  # noqa: E731
K0b = np.full(car["nc"], 3900.0 / 110)
sin = CS.simular(car, constante, horas=4.0, delta=DELTA, cada_s=60, k0=K0b)
con = CS.simular(car, constante, horas=4.0, delta=DELTA, cada_s=60, k0=K0b, incidente=(12.0, 13.6, 1.0, 1.0 + 5 / 60, 0.7))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, s_, tit in ((axes[0], sin, "without a disturbance"), (axes[1], con, "with a 5-min braking at 1:00")):
    im = CS.espacio_tiempo_km(ax, (1 - s_["v"] / car["vf"][None, :]).T, car["bordes"], dt_h=1 / 60)
    ax.set_title(tit, loc="left", fontsize=10)
    ax.set_xlabel("hour of the simulation")
axes[1].set_ylabel("")
CS.guardar(fig, "ch3-bistable")
plt.show()
for nombre, s_ in (("without a disturbance", sin), ("with braking", con)):
    en = s_["v"] <= 0.6 * car["vf"][None, :]
    print(f"{nombre}: queue at 4:00, {en[-1].sum() * car['dx']:.1f} km")

# %% [markdown]
# **Reading.** With exactly the same demand, without a disturbance the road stays free for the four hours, and with a 5-minute
# braking a queue forms that **does not dissolve**: once formed, the bottleneck discharges only 3,824 veh/h and 3,900 keep
# arriving. Between the discharge with a queue and the capacity there is a **bistable band** (Jin, Gan and Lebacque,
# pp. 11–12): both states are possible and a disturbance decides. It will be back in chapter 6, because it explains part of
# why it is so hard to predict where a queue is born.

# %% [markdown]
# ## 8. What is measured: the queue of 13 June
#
# The blackboard queue follows the shock formula to the first decimal. What about the real queue of chapter 1 (`D12_I5_N`,
# 13 June 2030)? We measure the speed of its tail in each phase and compare it with the formula, using the states measured on
# each side: the free links just before the tail (what arrives) and the first links inside the queue. We use **total** flows
# and densities, not per lane: cars are conserved in total, and the number of lanes changes from one link to another.

# %%
D = CS.dia("D12_I5_N", "2030-06-13")
H = np.arange(288) / 12
cola = (D["v"] <= 0.6 * D["vf"][:, None]) & D["elig"]
zona = (D["mp"] > 50) & (D["mp"] < 70)
fin = np.array([np.flatnonzero(cola[:, t_] & zona).min() if (cola[:, t_] & zona).sum() >= 2 else -1 for t_ in range(288)])
x_fin = np.where(fin >= 0, D["mp"][np.maximum(fin, 0)], np.nan)
filas = []
for nombre, (a, b) in {"grows (14:00–17:10)": (14.0, 17.2), "dissolves (17:25–19:00)": (17.4, 19.0)}.items():
    g = (H >= a) & (H < b) & np.isfinite(x_fin)
    medida = np.polyfit(H[g], x_fin[g], 1)[0]
    est = []
    for t_ in np.flatnonzero(g):
        i = fin[t_]
        arriba = [j for j in range(i - 4, i) if j >= 0 and D["elig"][j, t_] and not cola[j, t_]]
        dentro = [j for j in range(i, i + 4) if D["elig"][j, t_] and cola[j, t_]]
        if arriba and dentro:
            est.append([D["q"][arriba, t_].mean(), D["k"][arriba, t_].mean(), D["q"][dentro, t_].mean(),
                        D["k"][dentro, t_].mean()])
    q1, k1, q2, k2 = np.mean(est, axis=0)
    filas.append({"phase": nombre, "measured (km/h)": medida, "formula (km/h)": CS.velocidad_choque(q1, k1, q2, k2),
                  "q arriving (veh/h)": q1, "q in the queue (veh/h)": q2, "k arriving (veh/km)": k1, "k in the queue (veh/km)": k2,
                  "Δq needed (veh/h)": medida * (k2 - k1)})
real = pd.DataFrame(filas).set_index("phase")
real.round(1)

# %% [markdown]
# **Reading.**
#
# - **While dissolving**, the formula gets the direction and the order of magnitude right: the tail of the real queue moves
#   forward at +7.0 km/h and the formula with the measured states gives +4.6.
# - **While growing, it fails**: the tail moves back at −3.3 km/h, but the flows measured on the two sides are almost equal
#   (7,161 against 7,056 veh/h), and the formula gives −0.9. To move back at −3.3 km/h, some 400 veh/h more must reach the
#   queue than leave it, and the detectors see 105.
# - In both phases, the count is short by **some 300 veh/h, 4% of the flow**. It is the difference between a queue that grows
#   and one that stays still, and it is about what a single ramp between the detector and the tail of the queue adds or
#   takes away.
# - The lab measured it at scale (H2): applied to thousands of queues with the flows measured every 5 minutes, the formula
#   predicts a median movement of the tail of 1.7 km in 30 minutes, when the real one is 0.3 km, and with no correlation
#   between the two. **The physics is right; what is missing is measuring what arrives with the precision the physics
#   demands.** It is the first appearance of the wall of information (chapter 8).
#
# ### The capacity drop, at a real bottleneck
#
# The lab located the bottlenecks of each corridor in the data (`src/cuellos.py`): a **usual bottleneck** is the link just
# downstream of the head of a queue that appears at least 20 times, and its **discharge** is the median of the flow it lets
# through while the queue exists. It is compared with the most that passed through it without a queue, at the bottleneck of
# the 13 June queue.

# %%
C = datos.cubo_train("D12_I5_N")
cu = CU.cuellos("D12_I5_N", C, np.arange(len(C["days"])))
hab = cu[cu.habitual].copy()
print(f"usual bottlenecks in D12_I5_N: {len(hab)}; discharge/published capacity: median {hab.ratio.median():.3f}")
c0 = hab[(hab.link_cuello.isin(D["links"][(D["mp"] > 64) & (D["mp"] < 68)]))].sort_values("n_cabeza").iloc[-1]
j = int(c0.j)
en_cola_cab = CU.cola(C)[:, int(c0.i)]
q_j = C["q"][:, j]
libre_j = C["elig"][:, j] & ~en_cola_cab & ~CU.cola(C)[:, j]
print(f"bottleneck {c0.link_cuello} (km {C['mp'][j]:.1f}, {C['lanes'][j]:.0f} lanes; head {c0.link}): "
      f"published capacity {c0.cap_cuello:,.0f} veh/h")
print(f"  without a queue, 99th percentile of the flow: {np.percentile(q_j[libre_j], 99):,.0f} veh/h")
print(f"  with a queue behind, median flow: {c0.descarga:,.0f} veh/h  → drop Δ ≈ "
      f"{1 - c0.descarga / np.percentile(q_j[libre_j], 99):.3f} from the maximum without a queue")
d0 = list(C["days"]).index("2030-06-13")
fig, ax = plt.subplots(figsize=(10, 3.4))
ok = C["elig"][d0, j]
ax.plot(H, np.where(ok, q_j[d0], np.nan), color=viz.SERIES[0], label=f"flow at the bottleneck {c0.link_cuello}")
sombra = np.isfinite(x_fin)  # the main queue of 13 June exists
ax.fill_between(H, 0, 1, where=sombra, transform=ax.get_xaxis_transform(), color=viz.SERIES[1], alpha=0.12, lw=0,
                label="there is a queue behind the bottleneck")
ax.axhline(c0.cap_cuello, color=viz.INK2, ls=":", lw=0.8)
ax.text(23.8, c0.cap_cuello + 80, "published capacity", fontsize=7, color=viz.INK2, ha="right")
ax.axhline(c0.descarga, color=viz.SERIES[1], ls="--", lw=0.8)
ax.text(0.2, c0.descarga + 80, "discharge with a queue (nine-month median)", fontsize=7, color=viz.SERIES[1])
ax.set_xticks(range(0, 25, 3))
ax.set_xlabel("hour of the day (13 June 2030)")
ax.set_ylabel("veh/h (total)")
ax.legend(loc="lower center", fontsize=7)
ax.set_title("The capacity drop at a real bottleneck", loc="left")
CS.guardar(fig, "ch3-real-bottleneck")
plt.show()

# %% [markdown]
# **Reading.**
#
# - In the morning the bottleneck carries what reaches it, and the flow rises with the hour. When the queue forms behind it
#   (shaded, from 13:40 to 19:00), its flow **stays fixed** for five hours at ~6,250 veh/h: what the bottleneck lets through
#   with a queue. It is 79% of its published capacity (7,949 veh/h).
# - The drop from the most that passed through it without a queue is small (3%). With 5-minute readings it is hard to
#   measure; Cassidy and Bertini measured it with cumulative curves every 20–30 s. What can be measured well is the
#   **discharge** of each bottleneck: at the 228 usual bottlenecks of the ten corridors it has a median of 92.4% of the
#   published capacity, one in five discharges below 80% (like this one), and it repeats from one month to the next with a
#   correlation of 0.981 (chapter 4). It is the parameter that will matter most when building the twin.
#
# ## Summary
#
# - **Conservation**: $\partial k/\partial t + \partial q/\partial x = 0$. It comes from counting cars in a box.
# - **LWR**: with $q = Q(k)$, changes in density travel at $Q'(k)$: at $+v_f$ in free flow and at $-w$ in congestion.
# - **Shocks**: the tail of a queue moves at $U = (q_2 - q_1)/(k_2 - k_1)$. It grows if more arrives than leaves.
# - **Bottlenecks**: $\min\{D, S\}$ passes; with a queue, at most $(1 - \Delta)C$. Between that discharge and the capacity,
#   the road is bistable.
# - **CTM**: four lines of code reproduce all of the above and conserve cars exactly.
# - **With real data**, the physics gets the shape and the speed of the fronts right when the differences in flow are large,
#   and falls short when they depend on a few hundred cars per hour that are not measured well.
#
# ## To think about
#
# 1. In section 6, the queue dissolves faster than it grows. Could you design a rush hour (on the same road) in which it grows
#    fast and dissolves slowly? Use the shock formula before simulating.
# 2. The CTM demands $v_f\,\Delta t \le \Delta x$. What would happen physically, in the model, if a car could skip a whole cell
#    in one tick? (Hint: think about which cell's supply it "sees".)
# 3. In the bistable band, which state would you choose as "normal" if you were the motorway's engineer? What could you do so
#    that a disturbance does not break the flow? (This is how traffic lights on the on-ramps, *ramp metering*, came about.)
