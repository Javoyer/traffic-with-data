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
# # Traffic with data · 2. The fundamental diagram
#
# A gas has its equation of state: density and temperature give you the pressure. The road has its own, and it is simpler:
# **each density has its speed**, and therefore its flow. It is called the **fundamental diagram** of traffic. In this
# chapter:
#
# 1. the simplest shape that works, a **triangle** with three numbers that have a physical meaning;
# 2. what is measured, against the published triangle and against a curve learned from the data;
# 3. why speed is bimodal (the valley of chapter 1), read on the diagram;
# 4. where the data depart from the triangle.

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
PANEL = "D12_I5_N"
C = datos.cubo_train(PANEL)
fd = datos.network(PANEL)["fd"].set_index("link_id").reindex(C["links"])
n = fd.lanes.to_numpy()
VF, CAP, KC, KJ = (fd[c].to_numpy(float) for c in ("free_speed_kmh", "capacity_vph", "critical_density", "k_jam"))
W = CAP / (KJ - KC)
E = C["elig"]
K = C["q"] / np.maximum(C["v"], 1.0)  # total density of the link, veh/km
print(f"{PANEL}: {len(C['links'])} links, {len(C['days'])} days of train, {E.sum():,} reliable readings")

# %% [markdown]
# ## 1. The shape: a triangle
#
# Think of one lane, and of what happens as it fills up with cars.
#
# - **Almost empty**, each driver goes at the speed they want, the **free speed** $v_f$. Double the density and you double
#   the flow: $q = v_f\,k$. It is a straight line from the origin with slope $v_f$.
# - **Completely full**, with the cars at a standstill bumper to bumper, the density is the **jam density**, $k_{jam}$, and
#   the flow is zero.
# - **In between**, the flow rises with density up to a maximum, the **capacity** $C$, and then falls: more cars, packed
#   closer, pass more slowly, and per hour fewer pass.
#
# The simplest model that does all three is a triangle (Daganzo 1993, eq. 2, p. 7, and eq. 5, p. 19):
#
# $$q = Q(k) = \min\{\,v_f\,k,\; w\,(k_{jam} - k)\,\}.$$
#
# The left branch is **free traffic**; the right one, **congested** traffic. They cross at the **critical density**
# $k_c = C/v_f$, and the slope of the congested branch is
#
# $$w = \frac{C}{k_{jam} - k_c}.$$
#
# $w$ has units of speed, and it is not the speed of any car: it is the speed at which **a disturbance travels backwards**
# inside a queue (chapter 3). Dividing $Q$ by $k$ gives the speed of the cars:
#
# $$v(k) = \frac{Q(k)}{k} = \begin{cases} v_f & \text{if } k \le k_c,\\[2pt] w\left(\dfrac{k_{jam}}{k} - 1\right) & \text{if } k > k_c. \end{cases}$$
#
# In free flow, speed does not depend on density; in congestion, it falls from $v_f$ to 0 as you go from $k_c$ to $k_{jam}$.
#
# **The numbers of this corridor.** `fd_parameters.csv` publishes $v_f$, $C$, $k_c$ and $k_{jam}$ for each link (for the
# whole link; here, per lane):

# %%
por_carril = pd.DataFrame({"v_f (km/h)": VF, "C (veh/h/lane)": CAP / n, "k_c (veh/km/lane)": KC / n,
                           "k_jam (veh/km/lane)": KJ / n, "w (km/h)": W})
print(por_carril.describe(percentiles=[0.1, 0.5, 0.9]).loc[["min", "10%", "50%", "90%", "max"]].round(1).to_string())
w_med, kj_med = np.median(W), np.median(KJ / n)
print(f"\ntime from one car to the next as the disturbance passes: T = 1/(w·k_jam) = "
      f"{3600 / (w_med * kj_med):.2f} s")

# %% [markdown]
# Each number is a sentence about traffic:
#
# - $v_f$ ≈ 117 km/h: with a clear road, people drive at about 117 km/h (it is a simulated California motorway).
# - $C$ ≈ 2,100 veh/h per lane: no more than about 35 cars per minute pass along a lane, one every 1.7 s.
# - $k_{jam}$ = 100 veh/km per lane: at a standstill, each car takes up 10 m (some 5 of car and 5 of gap).
# - $k_c$ ≈ 18 veh/km per lane: capacity is reached with one car every 56 m, still at free speed.
# - $w$ ≈ 25.6 km/h: inside a queue, a braking travels backwards at about 26 km/h, 2.1 km every 5 minutes.
# - Since there are $k_{jam}$ cars per km in the queue, the disturbance goes from one car to the next in
#   $T = 1/(w\,k_{jam})$ ≈ **1.4 s**: it is the "effective reaction time" of the line of cars (Bando et al. 1996, eq. 25,
#   p. 10; the calculation is the lab's). It is not a driver's reflex time (~0.1 s), but how long the line takes to pass the
#   braking on.

# %%
i0 = int(np.argmin(np.abs(VF - np.median(VF)) + np.abs(CAP / n - np.median(CAP / n))))
vf, cap, kc, kj = VF[i0], CAP[i0] / n[i0], KC[i0] / n[i0], KJ[i0] / n[i0]
k = np.linspace(0, kj, 400)
q = CS.triangulo(k, vf, cap, kj)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(k, q, color=viz.SERIES[1], lw=2)
ax.fill_between(k[k <= kc], 0, q[k <= kc], color=viz.SERIES[0], alpha=0.08, lw=0)
ax.fill_between(k[k >= kc], 0, q[k >= kc], color=viz.SERIES[1], alpha=0.08, lw=0)
ax.annotate(f"slope v_f = {vf:.0f} km/h", (kc * 0.45, vf * kc * 0.45), (kc * 0.6, cap * 0.3), fontsize=8,
            arrowprops=dict(arrowstyle="->", color=viz.INK2))
ax.annotate(f"slope −w = −{cap / (kj - kc):.1f} km/h", (kc + 0.5 * (kj - kc), cap / 2), (kc + 0.55 * (kj - kc), cap * 0.75),
            fontsize=8, arrowprops=dict(arrowstyle="->", color=viz.INK2))
ax.axhline(cap, color=viz.INK2, lw=0.6, ls=":")
ax.axvline(kc, color=viz.INK2, lw=0.6, ls=":")
ax.text(kc + 1, cap * 1.02, f"capacity C = {cap:,.0f}", fontsize=8, color=viz.INK2)
ax.text(kc + 1, 60, f"k_c = {kc:.1f}", fontsize=8, color=viz.INK2)
ax.text(kj - 1, 60, f"k_jam = {kj:.0f}", fontsize=8, color=viz.INK2, ha="right")
ax.text(kc * 0.3, cap * 0.85, "free", color=viz.SERIES[0], fontsize=9, fontweight="bold")
ax.text(kj * 0.6, cap * 0.9, "congested", color=viz.SERIES[1], fontsize=9, fontweight="bold")
ax.set_xlabel("density k (veh/km/lane)")
ax.set_ylabel("flow q (veh/h/lane)")
ax.set_title("The triangle: flow against density", loc="left")
ax.set_ylim(0, cap * 1.12)
ax = axes[1]
vk = np.where(k > 0, q / np.maximum(k, 1e-9), vf)
ax.plot(k, vk, color=viz.SERIES[1], lw=2)
ax.axvline(kc, color=viz.INK2, lw=0.6, ls=":")
ax.set_xlabel("density k (veh/km/lane)")
ax.set_ylabel("speed v = q/k (km/h)")
ax.set_title("The same law, as speed", loc="left")
viz.nota(fig, f"Parameters of a typical link of {PANEL} ({C['links'][i0]}), per lane, from fd_parameters.csv.")
CS.guardar(fig, "ch2-triangle")
plt.show()

# %% [markdown]
# ## 2. What is measured against the triangle
#
# Each 5-minute reading gives a point $(k, q)$ with $k = q/v$. Nine months of one link give tens of thousands of points. They
# are painted as a cloud (darker, more readings) together with two models:
#
# - **the physical one**: the triangle with the published parameters of that link, with nothing fitted;
# - **the trained one**: the median of the measured flow in each band of density, a curve learned from the data that knows no
#   physics.
#
# Two links are compared: the one that jams most in the corridor and one that almost never does.

# %%
cola = E & (C["v"] <= 0.6 * VF[None, :, None])
frac_cola = cola.sum((0, 2)) / np.maximum(E.sum((0, 2)), 1)
i_cola = int(np.argmax(frac_cola))
cand = np.flatnonzero((frac_cola < 0.002) & (E.mean((0, 2)) > 0.7) & (np.abs(VF - VF[i_cola]) < 3))
i_libre = int(cand[np.argmin(np.abs(C["mp"][cand] - C["mp"][i_cola]))])


def curva_aprendida(kk, qq, bordes):
    """Median flow in each band of density, with at least 200 readings (otherwise it is not known: NaN)."""
    c = 0.5 * (bordes[1:] + bordes[:-1])
    m = np.array([np.median(qq[(kk >= a) & (kk < b)]) if np.sum((kk >= a) & (kk < b)) >= 200 else np.nan
                  for a, b in zip(bordes[:-1], bordes[1:])])
    return c, m


fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, i, etq in ((axes[0], i_libre, "almost never queued"), (axes[1], i_cola, "the one that jams most")):
    ok = E[:, i]
    kk, qq = K[:, i][ok] / n[i], C["q"][:, i][ok] / n[i]
    viz.diagrama_fundamental(ax, kk, qq, fd.iloc[i], gridsize=60)
    c, m = curva_aprendida(kk, qq, np.arange(0, 101, 2.5))
    ax.plot(c, m, color=viz.SERIES[2], lw=1.6, marker="o", ms=2.5, label="learned curve (median)")
    ax.set_xlim(0, 100)
    ax.set_title(f"{C['links'][i]}, km {C['mp'][i]:.1f}: {etq} ({100 * frac_cola[i]:.1f}% queued)", loc="left",
                 fontsize=10)
axes[1].set_ylabel("")
axes[0].legend(loc="upper right")
viz.nota(fig, "Nine months of train, reliable readings, per lane. Cloud: how many readings fall in each cell (log scale).")
CS.guardar(fig, "ch2-measured-triangle")
plt.show()

# %% [markdown]
# And the calculation for the whole corridor. The competition measures how well a set of readings follows the triangle with
# `S_FD` $= 1 - \sum|q - Q(k)| / \sum |q|$, per lane (the validity term of Task 3). We also look, on the congested branch, at
# the ratio between the measured flow and the one the triangle gives for that density.

# %%
Qt = np.where(K <= KC[None, :, None], VF[None, :, None] * K, W[None, :, None] * np.maximum(KJ[None, :, None] - K, 0))
s_fd = 1 - np.abs(C["q"] - Qt)[E].sum() / np.abs(C["q"])[E].sum()
cong = E & (K > KC[None, :, None])
r = (C["q"] / Qt)[cong]
print(f"S_FD of the real readings of {PANEL}: {s_fd:.3f}")
print(f"readings on the congested branch: {cong.sum():,} ({cong.sum() / E.sum():.1%})")
print(f"  measured flow / flow of the triangle: median {np.median(r):.4f}; from 10 to 90%: "
      f"{np.percentile(r, 10):.3f}–{np.percentile(r, 90):.3f}")

# %% [markdown]
# **Reading.**
#
# - **The published triangle describes the data almost exactly**: `S_FD` = 0.990, and on the congested branch the measured
#   flow is that of the triangle with a median of 1.000. The learned curve, which knows no physics, lands on top of the
#   triangle wherever there are data.
# - **This does not happen in real traffic.** On real motorways, the congested cloud spreads in two dimensions: the same
#   density goes with very different flows (Helbing 2001, p. 9). That it does not spread here is the fingerprint of a
#   **first-order** simulator: the simulator's cars obey a law $q = Q(k)$ with no memory. It is the lab's strongest argument
#   for building the twin with a first-order model.
# - **What the learned curve cannot see**: on the link that jams most, the congested cloud does not reach capacity. There is
#   a gap between the peak of the triangle and the cloud. The learned curve doesn't know what is there, because there are no
#   data; the triangle says what there *would* be. That is what separates a law from an interpolation.
#
# ## 3. The valley of the speed, read on the triangle
#
# In chapter 1 the relative speed came out bimodal: between 0.65 and 0.925 of $v_f$ there were almost no readings. The
# diagram explains it. On the congested branch, speed depends on the flow the queue carries. Solving
# $q = w(k_{jam} - k)$ for $k$ and dividing,
#
# $$\frac{v}{v_f} = \frac{1}{v_f}\,\frac{q\,w}{w\,k_{jam} - q}.$$
#
# With the typical parameters, a queue that carries 90% of capacity moves at 0.62 of $v_f$; one that carries 98%, at 0.9.
# **The valley is the congested states that carry more than ~90% of capacity.**

# %%
rel = C["v"] / VF[None, :, None]
qC = C["q"] / CAP[None, :, None]
grupos = {"queued (v ≤ 0.6·v_f)": E & (rel <= 0.6), "in the valley (0.65–0.925)": E & (rel >= 0.65) & (rel < 0.925),
          "free (v ≥ 0.925·v_f)": E & (rel >= 0.925)}
filas = []
for nombre, m in grupos.items():
    filas.append({"group": nombre, "readings": int(m.sum()), "on the congested branch": np.mean((K > KC[None, :, None])[m]),
                  "q/C, median": np.median(qC[m]), "q/C, p10": np.percentile(qC[m], 10),
                  "q/C, p90": np.percentile(qC[m], 90)})
print(pd.DataFrame(filas).set_index("group").round(3).to_string())

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ff = np.linspace(0.3, 1.0, 200)
for i_ in (i0,):
    vr = (ff * CAP[i_]) * W[i_] / (W[i_] * KJ[i_] - ff * CAP[i_]) / VF[i_]
ok = cong
cmap = viz.SEQ.copy()
cmap.set_bad((0, 0, 0, 0))  # cells without readings: transparent
h = ax.hist2d(qC[ok], rel[ok], bins=[np.linspace(0.3, 1.05, 80), np.linspace(0, 1.05, 80)], cmap=cmap,
              norm=plt.matplotlib.colors.LogNorm(), rasterized=True)
ax.plot(ff, vr, color=viz.SERIES[1], lw=2, label="congested branch of the triangle (typical link)")
ax.axhspan(0.65, 0.925, color=viz.SERIES[1], alpha=0.08, lw=0)
ax.text(0.32, 0.79, "valley of the speed", fontsize=8, color=viz.SERIES[1])
ax.set_xlabel("flow / capacity of the link, q/C")
ax.set_ylabel("relative speed v/v_f")
ax.set_title("In congestion, the flow the queue carries sets the speed", loc="left")
ax.legend(loc="upper left")
ax.grid(False)
fig.colorbar(h[3], ax=ax, fraction=0.04, label="readings")
CS.guardar(fig, "ch2-valley")
plt.show()

# %% [markdown]
# **Reading.**
#
# - All the readings on the congested branch follow the curve: the speed of a queue is set by the flow it carries.
# - The readings in the valley are **on the congested branch** and carry between 91 and 99% of capacity: they are queues at
#   almost full throughput, and they are very rare (21 thousand against 791 thousand queued ones; the colour is on a log
#   scale).
# - Real queues carry quite a lot less: between 50 and 80% of the capacity of their link. Why? Because **the flow of a queue
#   is set by the bottleneck ahead of it**, not by the link it sits on. And bottlenecks let through less than the links that
#   feed them: they have fewer lanes, or a merge that takes its share, and besides, once the queue has formed, they discharge
#   somewhat below their capacity (the **capacity drop**, chapter 3).
# - That is why speed is bimodal: a link is either free, at $v_f$, or in the queue of a bottleneck that feeds it with quite a
#   lot less than it could carry, and then it is slow. The states in between would need a queue fed at almost full capacity,
#   and that hardly ever happens. It is the data version of the "incomplete diagram" of Jin, Gan and Lebacque (p. 14).

# %% [markdown]
# ## 4. Where the triangle is off
#
# The published triangle is not perfect on every link. The cleanest test is the small hours: from 1 to 4 h there is almost no
# traffic and everybody should be driving at $v_f$. We compare, link by link, the median of $v/v_f$ in those hours in this
# corridor and in `D7_I10_W`, where the lab found the largest deviation (H7).

# %%
def libre_de_madrugada(c):
    """Median per link of v/v_f in the reliable readings from 1 to 4 h."""
    sel = slice(12, 48)
    vr = np.where(c["elig"][:, :, sel], c["v"][:, :, sel] / c["vf"][None, :, None], np.nan)
    return np.nanmedian(vr.transpose(1, 0, 2).reshape(vr.shape[1], -1), axis=1)


C2 = datos.cubo_train("D7_I10_W")
mad = {PANEL: libre_de_madrugada(C), "D7_I10_W": libre_de_madrugada(C2)}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
for j, (p, m) in enumerate(mad.items()):
    axes[0].hist(m, bins=np.arange(0.8, 1.05, 0.005), color=viz.SERIES[j], alpha=0.8, label=p)
    print(f"{p}: median {np.nanmedian(m):.3f}; links below 0.95: {np.sum(m < 0.95)} of {len(m)}; "
          f"minimum {np.nanmin(m):.3f}")
axes[0].set_xlabel("v/v_f in the small hours (median per link)")
axes[0].set_ylabel("links")
axes[0].legend()
axes[0].set_title("Is the published v_f right?", loc="left", fontsize=10)
axes[1].plot(C2["mp"], mad["D7_I10_W"], color=viz.SERIES[1], marker="o", ms=3, lw=0.8)
axes[1].axhline(1, color=viz.INK2, lw=0.6, ls=":")
axes[1].set_xlabel("kilometre of D7_I10_W")
axes[1].set_ylabel("v/v_f in the small hours")
axes[1].set_title("D7_I10_W, link by link", loc="left", fontsize=10)
CS.guardar(fig, "ch2-deviations")
plt.show()

# %% [markdown]
# **Reading.** In `D12_I5_N` every link runs at its published $v_f$ in the small hours (median 1.00; the slowest, at 0.97). So
# does `D7_I10_W`, except for three links in a row around km 12, which run at 0.88–0.90 of their published $v_f$ **even with
# an empty road**: their real free speed is lower than the published one. Nobody is braking; the parameter is wrong. It is
# the kind of deviation the twin of chapter 4 inherits: with the published $v_f$, it would go too fast on those links.
#
# ## Summary
#
# - The fundamental diagram is the road's equation of state: $q = \min\{v_f k,\ w(k_{jam} - k)\}$. Three numbers fix it, each
#   with its sentence: the free speed, the capacity and the space per stopped car; the wave $w$ and the 1.4 s between cars
#   follow from them.
# - The data follow the published triangle almost exactly (`S_FD` 0.990; in congestion, ratio 1.000). The simulator is
#   first-order.
# - Speed is bimodal because queues carry the flow their bottleneck lets through, well below capacity; the states in between
#   would need queues at full capacity.
# - The triangle fails where a published parameter is wrong, like the $v_f$ of a few links of `D7_I10_W`.
#
# ## To think about
#
# 1. A diagram with a straight free branch means that all drivers go at the same free speed, whether there is 1 car per km or
#    17. Does that seem realistic to you? What shape would the free branch have if each driver had their own desired speed?
# 2. If a city's cars were shorter (for example, all of them small electric ones), which parameters of the triangle would
#    change, and in which direction? Would the speed of the wave $w$ change?
