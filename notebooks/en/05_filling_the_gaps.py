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
# # Traffic with data · 5. Filling in what was erased (Task 1)
#
# **The road's question**: a detector did not send its reading, or Kaggle erased it. What would it have shown?
#
# It is Task 1 of the competition, the one with the most weight (0.35, plus another 0.15 for Task 3, which judges it with
# physics). It is **offline**: to fill in a reading you may use the whole published month, before and after. This chapter
# compares four ways of filling in, from the most naive to the one that ended up on the leaderboard:
#
# 1. **habit**: what that detector usually shows at that time on that day of the week;
# 2. **interpolation**: a straight line between the reading before and the one after, at the same detector;
# 3. **the twin**: the physics of chapter 4 running through the whole day and correcting itself with what is visible;
# 4. **the trained model**: a LightGBM that learned from eight months how a gap is filled, with and without the twin as an
#    input.
#
# The bench is the lab's: February 2031, with the official masks of `train`, on corridor `D12_I5_N`. The two LightGBMs are not
# retrained here: their predictions are read from `results/` (trained with June–January).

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
sys.path.insert(0, str(ROOT / "vendor" / "trafficflowbench" / "src"))
import baselines as B  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import gemelo as G  # noqa: E402
import gemelo_t1 as GT1  # noqa: E402
import viz  # noqa: E402
from task1.baseline_task1_historical_mean import station_lanes  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)
P = "D12_I5_N"
c = datos.cubo_train(P)
c["sentido"] = datos.sentido(P)
mes = np.array([str(d)[:7] for d in c["days"]])
FEB, ENE = mes == "2031-02", mes == "2031-01"
carriles = pd.Series(station_lanes(datos.REL / "corridors" / P)).reindex(c["links"]).fillna(pd.Series(c["lanes"],
                                                                                                     index=c["links"]))
LAN = carriles.to_numpy(float)
obj = c["target"] & c["elig"]                         # erased readings that score
print(f"{P}: Task 1 targets in February: {obj[FEB].sum():,}; in January: {obj[ENE].sum():,}")
print("February regimes:", pd.Series(c["regime"][FEB]).value_counts().sort_index().to_dict())

# %% [markdown]
# ## 1. How it is scored
#
# For each erasing regime (R1, R2, R3), the competition computes the root mean square error (RMSE) of the speed and of the flow
# per lane on the reliable erased readings, and turns them into a score between 0 and 1:
#
# $$S_{state} = 0.54\,\max\!\left(0,\ 1 - \frac{\mathrm{RMSE}_v}{25\ \text{km/h}}\right) + 0.46\,\max\!\left(0,\ 1 - \frac{\mathrm{RMSE}_q}{600\ \text{veh/h/lane}}\right).$$
#
# Being wrong by 2.5 km/h in speed costs about as much as being wrong by 60 cars per hour and lane in flow; the two weigh almost
# the same. Then the three regimes are averaged.

# %%
def s_state(pv, pq, m):
    """S_state averaged over the regimes, on the readings `m` (days, links, steps)."""
    notas, rv, rq = [], [], []
    for r in ("R1", "R2", "R3"):
        mm = m & (c["regime"] == r)[:, None, None]
        if not mm.any():
            continue
        ev = np.sqrt(np.mean((pv - c["v"])[mm] ** 2))
        eq = np.sqrt(np.mean(((pq - c["q"]) / LAN[None, :, None])[mm] ** 2))
        notas.append(0.54 * max(0, 1 - ev / 25) + 0.46 * max(0, 1 - eq / 600))
        rv.append(ev)
        rq.append(eq)
    return np.mean(notas), np.mean(rv), np.mean(rq)

# %% [markdown]
# ## 2. Four ways of filling in
#
# **Habit** (`baselines.perfil`): the mean of what is published on that link, at that time and on that day of the week, in the
# other months. It is the "average Tuesday".
#
# **Interpolation** (`baselines.interp`): a straight line between the last reading published before the gap and the first one
# after it, at the same detector. Traffic hardly changes in 5 minutes (chapter 1), so it is usually right.
#
# **The twin** (`gemelo_t1.filtro` and `gemelo.suavizar`, H6k). In two passes:
#
# - **forwards** (the *filter*): the twin of chapter 4 runs through the whole day from 0:00 and, at the start of each reading,
#   takes the measured density in the cells that are visible. Where a reading is erased, it deduces it from the neighbours and
#   from how waves travel;
# - **backwards** (the *smoother*): when the detector is seen again, it says how wrong the twin was, and that error is spread
#   along the gap in a straight line.
#
# And the twin **is only believed by a fraction** $\lambda$: the reconstruction is
# $\text{interpolation} + \lambda\,(\text{twin} - \text{interpolation})$. It is the idea of a Kalman filter with a small gain
# (Wang and Papageorgiou 2005, eq. 13): trust the model only as far as it knows something the data don't say. $\lambda$ is
# learned in January, per **type of gap**, by what the same detector showed before and after:
#
# - **front**: queued on one side and not on the other (the front of a queue crossed the detector inside the gap);
# - **queue**: not free on both sides;
# - **free**: the rest.

# %%
def tipo_y_largo(c):
    """Type of gap (0 free, 1 queue, 2 front) and length of the gap (readings) of each cell, from what is published."""
    av = c["avail"]
    nt = av.shape[2]
    idx = np.broadcast_to(np.arange(nt), av.shape)
    prev = np.maximum.accumulate(np.where(av, idx, -1), axis=2)
    nxt = np.minimum.accumulate(np.where(av, idx, nt)[:, :, ::-1], axis=2)[:, :, ::-1]
    v = np.where(av, c["v"], np.nan)
    rel = v / c["vf"][None, :, None]
    ra = np.where(prev >= 0, np.take_along_axis(rel, np.clip(prev, 0, nt - 1), 2), np.nan)
    rd = np.where(nxt < nt, np.take_along_axis(rel, np.clip(nxt, 0, nt - 1), 2), np.nan)
    frente = (ra <= 0.6) != (rd <= 0.6)
    frente &= np.isfinite(ra) & np.isfinite(rd)
    cola = (ra < 0.9) & (rd < 0.9) & ~frente
    tipo = np.where(frente, 2, np.where(cola, 1, 0))
    largo = np.minimum(nxt, nt) - np.maximum(prev, -1) - 1
    return tipo, largo


TIPO, LARGO = tipo_y_largo(c)
NOMBRES = {0: "free", 1: "queue", 2: "front"}
prof = B.perfil(c, FEB)
interp = B.interp(c, prof)

GEM = {}
for nombre, m, cal in (("January", ENE, ~(ENE | FEB)), ("February", FEB, ~FEB)):
    dias = np.flatnonzero(m)
    desc = GT1.descargas(P, c, cal)                            # bottlenecks calibrated without that month or February
    Vf, Qf = GT1.filtro(P, c, dias, desc)
    vis = (c["avail"] & c["elig"])[dias]
    borde = ~np.isfinite(Vf)
    Vs = np.clip(G.suavizar(np.where(borde, 0.0, Vf), c["v"][dias], vis), 1.0, None)
    Qs = np.clip(G.suavizar(np.where(borde, 0.0, Qf), c["q"][dias], vis), 0.0, None)
    GEM[nombre] = {"dias": dias, "v": np.where(borde, np.nan, Vs), "q": np.where(borde, np.nan, Qs)}

# λ per type of gap, fitted by least squares on the erased readings of January
LAM = {}
d = GEM["January"]["dias"]
for x in ("v", "q"):
    for t_, nombre in NOMBRES.items():
        m = obj[d] & (TIPO[d] == t_) & np.isfinite(GEM["January"][x])
        a = (GEM["January"][x] - interp[x][d])[m]
        b = (c[x][d] - interp[x][d])[m]
        LAM[(x, nombre)] = float(np.clip(np.sum(a * b) / np.sum(a * a), 0, 1))
print("λ learned in January (how much to believe the twin):")
print(pd.Series(LAM).unstack().round(2).to_string())

# %% [markdown]
# The $\lambda$ already say a lot.
#
# - **For speed**, inside a queue and in free flow, almost zero: there, the twin knows nothing that the straight line doesn't.
#   **In the gaps with a front, 0.46**: the twin knows something the straight line ignores, *when* the front crossed the
#   detector. They are the same ones the lab got for this corridor (0.46, 0.01 and 0.04; in the ten, 0.33–0.64 at the fronts and
#   0.00–0.11 inside the queue; H6k).
# - **For flow**, the twin also helps in free traffic (0.64). In free flow the waves of flow travel with the cars at $v_f$
#   (chapter 3): a platoon that passed the detector behind passes this one a little later, and the twin knows it.
#
# Now we build the four reconstructions of February, and read the two of the LightGBM.

# %%
def leer_control(nombre):
    """Saved February prediction from `results/` for this corridor, as cubes (v, q)."""
    df = pd.read_parquet(ROOT / "results" / f"task1_{nombre}_{P}_2031-02.parquet")
    di = np.flatnonzero(FEB)[0] + df.day.to_numpy() - 1
    li = df.link_id.astype(str).map({x: i for i, x in enumerate(c["links"])}).to_numpy()
    ti = df.step.to_numpy()
    out = {x: np.full(c["v"].shape, np.nan, np.float32) for x in ("v", "q")}
    out["v"][di, li, ti] = df.speed_kmh.to_numpy()
    out["q"][di, li, ti] = df.flow_vph.to_numpy()
    return out


d = GEM["February"]["dias"]
gemelo = {x: interp[x].copy() for x in ("v", "q")}
for x in ("v", "q"):
    lam = np.vectorize(lambda t_: LAM[(x, NOMBRES[t_])])(TIPO[d])
    g = GEM["February"][x]
    gemelo[x][d] = np.where(np.isfinite(g), interp[x][d] + lam * (g - interp[x][d]), interp[x][d])
METODOS = {"habit": prof, "interpolation": interp, "twin (H6k)": gemelo,
           "LightGBM (v1)": leer_control("lightgbm"), "LightGBM + twin (H6l)": leer_control("lightgbm_twin")}
mf = obj & FEB[:, None, None]
for nombre, pr in METODOS.items():
    falta = np.isnan(pr["v"][mf]).sum()
    assert falta == 0, f"{nombre}: missing {falta} predictions"
print(f"five reconstructions of the {mf.sum():,} reliable erased readings of February")

# %% [markdown]
# ## 3. What is measured against what is reconstructed
#
# The ceiling: no reconstruction can guess the detector's **reading noise** (chapter 1). With the noise measured by the
# variogram on this corridor, separating free and queued, and weighting by the state of the erased readings of February, we get
# the ceiling of `S_state` for this corridor.

# %%
def var_ruido(x, est):
    """σ² = 2γ(1) − γ(2) from the variogram (chapter 1), on reliable pairs in the same state."""
    g = [0.5 * np.mean((x[:, :, l:] - x[:, :, :-l])[est[:, :, l:] & est[:, :, :-l]].astype(float) ** 2) for l in (1, 2)]
    return max(2 * g[0] - g[1], 0.0)


rel = c["v"] / c["vf"][None, :, None]
qlan = c["q"] / LAN[None, :, None]
libre, encola = c["elig"] & (rel >= 0.9), c["elig"] & (rel <= 0.6)
fr = np.mean(rel[mf] <= 0.6)
sv = np.sqrt((1 - fr) * var_ruido(c["v"], libre) + fr * var_ruido(c["v"], encola))
sq = np.sqrt((1 - fr) * var_ruido(qlan, libre) + fr * var_ruido(qlan, encola))
techo = 0.54 * (1 - sv / 25) + 0.46 * (1 - sq / 600)
print(f"noise: σ_v ≈ {sv:.2f} km/h, σ_q ≈ {sq:.1f} veh/h/lane → ceiling of S_state ≈ {techo:.3f} in {P}")

filas = []
for nombre, pr in METODOS.items():
    s, ev, eq = s_state(pr["v"], pr["q"], mf)
    nl = mf & (rel < 0.9)
    filas.append({"method": nombre, "S_state": s, "RMSE speed (km/h)": ev, "RMSE flow (veh/h/lane)": eq,
                  "RMSE speed, not free": np.sqrt(np.mean((pr["v"] - c["v"])[nl] ** 2))})
TAB = pd.DataFrame(filas).set_index("method")
TAB.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
col = [viz.MISSING, viz.INK2, viz.SERIES[2], viz.SERIES[0], viz.SERIES[6]]
ax = axes[0]
ax.barh(TAB.index[::-1], TAB.S_state[::-1], color=col[::-1])
ax.axvline(techo, color=viz.SERIES[1], ls="--", lw=1)
ax.text(techo, -0.65, f"noise ceiling ≈ {techo:.3f}", color=viz.SERIES[1], fontsize=7, ha="right")
ax.set_xlim(0.6, 1.0)
for i, v in enumerate(TAB.S_state[::-1]):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlabel("S_state (February)")
ax.set_title(f"The Task 1 score in {P}", loc="left", fontsize=10)
ax = axes[1]
for j, (nombre, pr) in enumerate(METODOS.items()):
    if nombre == "habit":
        continue
    xs, ys = [], []
    for t_, tn in NOMBRES.items():
        m = mf & (TIPO == t_)
        xs.append(tn)
        ys.append(np.sqrt(np.mean((pr["v"] - c["v"])[m] ** 2)))
    ax.plot(xs, ys, marker="o", color=col[j], label=nombre)
ax.set_ylabel("RMSE of speed (km/h)")
ax.set_title("The error by type of gap", loc="left", fontsize=10)
ax.legend(fontsize=7)
CS.guardar(fig, "ch5-scores")
plt.show()
for t_, tn in NOMBRES.items():
    print(f"gaps of type {tn}: {np.mean(TIPO[mf] == t_):.2%} of the erased readings")

# %% [markdown]
# **Reading.**
#
# - **Habit loses to everything**: each day is different, and the "average Tuesday" doesn't know whether there is a queue today.
# - **Interpolation is already close to the ceiling**: traffic hardly changes in 5 minutes, and there is almost always a reading
#   of the same detector 5 or 10 minutes away.
# - **The twin improves on interpolation** (0.913 → 0.921), and for speed the gain is in the **gaps with a front** (from 28.7 to
#   24.8 km/h): there, the straight line draws a slow braking where there was a step, and the twin, which sees the neighbours,
#   knows when the front arrived.
# - **The LightGBM beats both** (0.941): it learned from eight months how a gap is filled using what comes before, what comes
#   after and the neighbours. **With the twin as an input it gains a bit more** (0.944; at the fronts, from 17.2 to 16.0 km/h).
#   Together they reconstruct better than either one alone.
# - The gaps with a front are 0.7% of what is erased, and those inside a queue, 3.5%. That is why physics, which helps most
#   there, moves the average score little: free traffic rules it (96%).
# - The **ceiling** of this corridor is ≈ 0.968 (noise of 0.9 km/h and 17 veh/h per lane); the LightGBM with the twin has 0.024
#   left. In the ten corridors, the ceiling is ≈ 0.956.
#
# ## 4. Two gaps with a front, seen up close
#
# We look in February for two long gaps (3 readings or more) with a front inside: the one where the twin improves most on the
# straight line, and the one where the straight line is most wrong.

# %%
cand = mf & (TIPO == 2) & (LARGO >= 3)
mejora = np.where(cand, np.abs(interp["v"] - c["v"]) - np.abs(gemelo["v"] - c["v"]), -np.inf)
peor = np.where(cand, np.abs(interp["v"] - c["v"]), -1)
casos = {"where the twin helps most": np.unravel_index(np.argmax(mejora), mejora.shape),
         "where the straight line is most wrong": np.unravel_index(np.argmax(peor), peor.shape)}
H = np.arange(288) / 12
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
for ax, (tit, (dd, ll, tt)) in zip(axes, casos.items()):
    t0, t1 = max(tt - 14, 0), min(tt + 14, 287)
    sl = slice(t0, t1 + 1)
    pub = c["avail"][dd, ll] & c["elig"][dd, ll]
    ax.plot(H[sl], c["v"][dd, ll, sl], color=viz.INK, lw=2.2, label="what happened")
    ax.scatter(H[sl][pub[sl]], c["v"][dd, ll, sl][pub[sl]], color=viz.INK, s=18, zorder=4, label="what is published")
    hueco = ~c["avail"][dd, ll]
    for nombre, j in (("interpolation", 1), ("twin (H6k)", 2), ("LightGBM + twin (H6l)", 4)):
        pr = METODOS[nombre]["v"][dd, ll]
        ax.plot(H[sl], np.where(hueco[sl], pr[sl], np.nan), color=col[j], marker="o", ms=3, label=nombre)
    ax.axhline(0.6 * c["vf"][ll], color=viz.INK2, lw=0.6, ls=":")
    CS.eje_horas(ax, 0.5)
    ax.set_title(f"{tit}\n{c['links'][ll]} (km {c['mp'][ll]:.1f}), {c['days'][dd]}", loc="left", fontsize=9)
axes[0].set_ylabel("speed (km/h)")
axes[0].legend(fontsize=7, loc="best")
CS.guardar(fig, "ch5-gap-with-front")
plt.show()

# %% [markdown]
# **Reading.** The black dots are what is published; the thick line, what really happened (with breaks where the reading is not
# reliable). Inside the gap, the **straight line** joins what came before with what came after and draws a slow, even change,
# when the front passed all at once.
#
# - **On the left**, the twin saw the front go past the neighbouring detectors and draws the step close to the moment it
#   happened.
# - **On the right**, the twin stays glued to the straight line: the front arrived at the end of an hour-long gap, and the twin
#   did not see it coming (or put the tail of the queue somewhere else, chapter 4). The LightGBM with the twin, which also knows
#   how long these queues usually last, gets closer.
#
# The twin is not always right; it is right often enough for believing half of it ($\lambda$ ≈ 0.46) to be the best on average.
#
# ## 5. The longer the gap, the more physics is needed

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 288)]
etq = ["1", "2", "3–4", "5–8", "9+"]
for j, (nombre, pr) in enumerate(METODOS.items()):
    if nombre == "habit":
        continue
    ys = [np.sqrt(np.mean((pr["v"] - c["v"])[mf & (LARGO >= a) & (LARGO <= b) & (rel < 0.9)] ** 2)) for a, b in bins]
    ax.plot(etq, ys, marker="o", color=col[j], label=nombre)
ax.set_xlabel("length of the gap (5-min readings)")
ax.set_ylabel("RMSE of speed, not free (km/h)")
ax.legend(fontsize=7)
ax.set_title("The error where traffic is not free, by length of the gap", loc="left", fontsize=10)
CS.guardar(fig, "ch5-gap-length")
plt.show()
print({e: int((mf & (LARGO >= a) & (LARGO <= b)).sum()) for e, (a, b) in zip(etq, bins)})

# %% [markdown]
# **Reading.** With a gap of one reading, all the methods do about as well: what comes before and after is 5 minutes away. The
# longer the gap, the further the straight line drifts, because more things can happen inside, and the more it helps to know how
# waves travel.
#
# ## 6. In the ten corridors, and on the leaderboard
#
# The above is one corridor. In all ten, with the same February bench, the lab measured:
#
# | Reconstruction | `S_state` | Where not free (km/h) | Hypothesis |
# |---|---:|---:|---|
# | interpolation in time | 0.911 | 7.13 | simple rule |
# | twin with $\lambda$ per type of gap | 0.917 | 6.54 | H6k, confirmed |
# | LightGBM | 0.9330 | 5.03 | `v1` |
# | LightGBM + twin | 0.9354 | 4.74 | H6l, confirmed |
# | LightGBM + twin, with three times the sample | 0.9369 | 4.54 | H13, confirmed |
# | ceiling of the reading noise | ≈ 0.956 | | variogram |
#
# - On the **public leaderboard** (March), Task 1 of `v6` scored ≈ 0.91–0.92: March is another road, with another seed of the
#   simulator. The lab closed part of that fall by showing the LightGBM the published readings of the month itself: it hides
#   part of what is published at random and learns to reconstruct it (it is offline, so it is allowed). On the March bench, from
#   0.9233 to 0.9261 (H21) and to 0.9271 with three masks (H23); on the public board, `v13` and `v14`.
# - **Task 3** (`S_physics`) is not submitted: it is computed from what is filled in here. One third is how well the triangle is
#   followed (chapter 2, ~0.99 without doing anything special) and two thirds, the bookkeeping of cars of chapter 3 between
#   readings. That bookkeeping compares changes in cars that are to a large extent **reading noise**: even an oracle that knew
#   the noiseless state would score ~0.66. It is one of the walls of chapter 8.
#
# ## Summary
#
# - Filling in an erased reading is, above all, looking at what the same detector showed just before and just after:
#   interpolation already gets close to the noise ceiling.
# - Physics brings **the moment when a front crosses the detector**: in the gaps with a front, the twin cuts the error of the
#   straight line; inside a queue or in free flow it knows nothing more ($\lambda \approx 0$).
# - The trained model beats both, and with the twin as an input it gains a bit more. The average score moves little because the
#   fronts are less than 1% of what is erased.
#
# ## To think about
#
# 1. The twin's $\lambda$ at the fronts comes out close to 0.5 and not to 1. What does it mean that "you should only believe half
#    of it"? What does the twin get wrong when it gets the moment of the front right?
# 2. The competition erases at random. If instead it always erased the readings of a detector from 17:00 to 19:00, which method
#    would lose the most and which the least? And if it erased a whole detector for the whole day?
