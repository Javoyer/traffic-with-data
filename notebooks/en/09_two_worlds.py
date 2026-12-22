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
# # Traffic with data · 9. The best of both worlds
#
# Chapter 8 ended at three walls. There the lab did what is done in physics when a theoretical framework gets stuck: leave it aside for
# a while and look at the data with a tool that knows nothing about the phenomenon. A neural network saw the whole corridor, without
# conservation, without a triangle and without bottlenecks, and learned on its own. Then the two worlds were compared phase by phase.
#
# This chapter tells what each one brought, in six steps:
#
# 1. two ways of looking at the same road, and what each one scored;
# 2. what a model that knows no physics finds;
# 3. what changed in the new months and what did not;
# 4. physics explains what the network found;
# 5. where each one wins, and what comes from joining them;
# 6. the ending: what April said, and what was missing.
#
# The numbers that are not recomputed come from the lab's data science line, and the text says which measurement each one comes from.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import cuellos as CU  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)
RES = ROOT / "results"  # the lab's result tables: D31 and D32

# %% [markdown]
# ## 1. Two ways of looking at the same road
#
# | | The twin (chapter 4) | The network |
# |---|---|---|
# | What it knows before looking | that cars are conserved, the triangle of each link, where the bottlenecks are and how much each one discharges | nothing: readings, order of the links and time of day |
# | How many numbers it fits | one discharge per bottleneck and little else, all with a physical meaning | 4.4 million weights, none with a meaning |
# | How it looks | cell by cell, moving forward in time | a corridor's whole day as a link × time image |
# | How it learns | it is calibrated with nine months of `train` | it erases readings at random and learns to guess them |
#
# The network is a **U-Net**, an architecture born for segmenting medical images: it compresses the image, expands it again and at each
# scale looks at a larger neighbourhood. Here the image has one pixel per link and per 5 minutes. For the queues in progress (Task 2)
# another network over the corridor was used, which sees the hour before $T$.
#
# Each version submitted to the public leaderboard changed a single thing from the previous one, as in chapter 8:

# %%
versiones = pd.DataFrame([
    ("v14", 0.85350, "the last one of chapter 8", "physics"),
    ("v18", 0.85728, "more surrounding readings in Task 1 (H29); this is the physical version", "physics"),
    ("ds1", 0.86325, "the queues in progress, with the corridor's network instead of the LightGBM with the twin", "network"),
    ("ds2", 0.86516, "Task 1 with deeper trees and more seeds (D15)", "trees"),
    ("ds4", 0.86707, "Task 1 half and half: trees and a U-Net brought to the level of the month (D26, D29)", "network"),
], columns=["version", "public", "what changed", "kind"])
versiones["gain"] = versiones.public.diff()
print(versiones[["version", "public", "gain", "what changed"]].to_string(index=False, float_format=lambda x: f"{x:+.5f}"
                                                                         if abs(x) < 0.5 else f"{x:.5f}"))

# %% [markdown]
# **Reading.** From the physical version (`v18`) to the best one (`ds4`) there is +0.0098. By task (D31): +0.0060 come from the queues in
# progress and +0.0038 from filling in what was erased and its conservation (Tasks 1 and 3). The birth of queues and the trips are
# identical in the two versions: no network improved there (chapter 8, walls 1 and 3).
#
# Two of those steps come from public notebooks: looking at more surrounding readings, from
# [anubisyy](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517), and mixing trees with a U-Net, from
# [yeashusemwal](https://www.kaggle.com/code/yeashusemwal/trafficflowbench-trees-u-net-cnn-lb-0-87). The lab's networks are its own.
#
# That the network scores higher does not say *why*. For that we have to look at what it found and where it is right.
#
# ## 2. What a model that knows no physics finds
#
# Before the network, a simpler test (D1): give an algorithm **only the speeds** of a corridor, without telling it what the free speed is
# or what a queue is, and ask it to group them. A **Gaussian mixture** assumes that the data come from several bells and looks for how
# many there are, where they are and how much each one weighs. The number of bells is chosen by the BIC criterion, which rewards a good fit
# and punishes each extra bell.

# %%
P = "D12_I5_N"
rng = np.random.default_rng(0)


def mezcla(c, visible, n=200_000):
    """Gaussian mixture over the visible speeds of the corridor, from 1 to 6 bells, chosen by BIC."""
    v = c["v"][visible]
    v = v[~np.isnan(v)]
    s = rng.choice(v, min(n, len(v)), replace=False).reshape(-1, 1)
    ms = [GaussianMixture(k, random_state=0, max_iter=80).fit(s) for k in range(1, 7)]
    m = ms[int(np.argmin([x.bic(s) for x in ms]))]
    o = np.argsort(m.means_.ravel())
    return pd.DataFrame({"mean (km/h)": m.means_.ravel()[o], "width (km/h)": np.sqrt(m.covariances_.ravel()[o]),
                         "weight": m.weights_[o]}), s.ravel()


ct = datos.cubo_train(P)
cm = datos.cubo_split(P, "validation")
G_tr, s_tr = mezcla(ct, ct["elig"])
G_mar, s_mar = mezcla(cm, cm["elig"] & cm["avail"])
print(f"{P}, median v_f {np.median(ct['vf']):.0f} km/h; the competition's queue is v ≤ {datos.QUEUE_RATIO * np.median(ct['vf']):.0f}")
print("\nJune–February (train):\n" + G_tr.round(2).to_string(index=False))
print("\nMarch (what is published, which the fit did not see):\n" + G_mar.round(2).to_string(index=False))

# %% [markdown]
# **Reading.**
#
# - Without knowing what a queue is, the mixture separates **two worlds**. Three narrow bells around 114–119 km/h are free flow: 94% of the
#   readings, shared among links with different $v_f$. The other three are slow.
# - Two of the slow ones are **narrow**, at 24 and 43 km/h, 4.5–5 km/h wide. The third, at 66 km/h and 15 km/h wide, is the passage from one
#   world to the other.
# - In March, which the fit did not see, they come back almost in the same place: 23 and 42 km/h.
# - The two narrow ones are the firm result. The wide one depends on the software: with a newer version of scikit-learn (1.10), the fit
#   stops at a slightly worse solution, with the narrow ones almost in place (24.6 and 42.1) and the wide one at 57.5 km/h.
#
# On the road: a queue is not a continuum of slow speeds. It comes in **levels**, and each corridor has its own.
#
# In the lab, the corridor's network gave two more clues (D1 and D7):
#
# - **the direction, yes**: to see a queue come in it looks somewhat more downstream, and to see it go out, upstream (57.5% of its
#   attention): what dissolves a queue is that people stop arriving;
# - **the speed of the wave, no**: neither in what the network looks at nor at the edges of the slow runs does the $w$ ≈ 25 km/h of
#   chapter 2 appear.
#
# A state counts as **emergent** if it meets three conditions: it comes out without using physics, it repeats in months the fit did not see,
# and it matches something physical already measured. The slow levels meet the first two. The third is section 4. Before that, a question:
# if March is another road (chapter 8), why don't the levels change?
#
# ## 3. What changed in the new months and what did not
#
# The data science line found something that physics had not looked for (D28). In March and April, each link comes with another cruising
# speed. Here it is measured on the ten corridors, together with the discharge of each bottleneck (chapter 4). To compare, each month of
# `train` is measured against the rest of `train`, and March and April, against all of `train`. In March and April only what is published
# is used.
#
# - **Free level** of a link: the median of its speeds above $0.85\,v_f$.
# - **Discharge** of a bottleneck: the median of the flow it lets through while its head link is queued (chapter 4). A bottleneck only
#   counts if that month it was the head of a queue at least 20 times.
# - For section 4, the **speed of the head link** while it is the head of a queue.
#
# It is the longest cell of the chapter (about 2 minutes): it reads all ten corridors.

# %%
MIN_N = CU.MIN_CABEZA  # 20 times a head of a queue: a usual bottleneck


def visible(c):
    """In March and April, the reliable readings published with a value (in `train`, all the reliable ones are used)."""
    return c["elig"] & c["avail"] & ~np.isnan(c["v"]) & ~np.isnan(c["q"])


def nivel_libre(c, dias):
    lib = c["elig"][dias] & (c["v"][dias] > 0.85 * c["vf"][None, :, None])
    return np.nanmedian(np.where(lib, c["v"][dias], np.nan), axis=(0, 2))


def cabezas(c, hab):
    """Median speed of the head link of each bottleneck while it is the head of a queue, and how many times it was."""
    Q, E = CU.cola(c), c["elig"]
    out = {}
    for i, j in hab.j.items():
        H = Q[:, i] & E[:, j] & ~Q[:, j]
        out[i] = (float(np.median(c["v"][:, i][H])) if H.any() else np.nan, int(H.sum()))
    return out


t0 = time.time()
NIV, DES, CAB = [], [], []
for p in datos.PANELS:
    c = datos.cubo_train(p)
    meses = np.array([str(d)[:7] for d in c["days"]])
    todos = np.ones(len(meses), bool)
    cu = CU.cuellos(p, c, todos)
    hab = cu[cu.habitual].set_index("i")
    for m in sorted(set(meses)):
        dm = meses == m
        NIV.append(pd.DataFrame({"panel": p, "month": m, "group": "between months of train",
                                 "change": nivel_libre(c, dm) - nivel_libre(c, ~dm)}))
        a, b = CU.cuellos(p, c, dm).set_index("i"), CU.cuellos(p, c, ~dm).set_index("i")
        for i in hab.index.intersection(a.index[a.n_cabeza >= MIN_N]).intersection(b.index):
            DES.append({"panel": p, "month": m, "group": "between months of train", "change": a.descarga[i] / b.descarga[i] - 1})
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    Cap, KJ, VF = (fd[x].to_numpy(float) for x in ("capacity_vph", "k_jam", "free_speed_kmh"))
    W = Cap / (KJ - Cap / VF)  # the congested wave of each link, km/h
    i = hab.index.to_numpy()
    qd = hab.descarga.to_numpy()
    hab = hab.assign(w=W[i], v_star=qd / (KJ[i] - qd / W[i]))  # the triangle of the head link, with the discharge of the bottleneck
    for k, (v, n) in cabezas(c, hab).items():
        CAB.append({"panel": p, "group": "train", "i": k, "v_obs": v, "n": n, "v_star": hab.v_star[k],
                    "n_train": int(hab.n_cabeza[k]), "discharge": hab.descarga[k]})
    lib_tr = nivel_libre(c, todos)
    del c
    for s, grupo in (("validation", "March"), ("private", "April")):
        x = datos.cubo_split(p, s)
        x["elig"] = visible(x)
        NIV.append(pd.DataFrame({"panel": p, "month": grupo, "group": grupo,
                                 "change": nivel_libre(x, np.ones(len(x["days"]), bool)) - lib_tr}))
        a = CU.cuellos(p, x, np.ones(len(x["days"]), bool)).set_index("i")
        for k in hab.index.intersection(a.index[a.n_cabeza >= MIN_N]):
            DES.append({"panel": p, "month": grupo, "group": grupo, "change": a.descarga[k] / hab.descarga[k] - 1})
        for k, (v, n) in cabezas(x, hab).items():
            CAB.append({"panel": p, "group": grupo, "i": k, "v_obs": v, "n": n, "v_star": hab.v_star[k],
                        "n_train": int(hab.n_cabeza[k]), "discharge": hab.descarga[k]})
        del x
    print(f"  {p} ({time.time() - t0:.0f} s)", flush=True)
NIV, DES, CAB = pd.concat(NIV, ignore_index=True), pd.DataFrame(DES), pd.DataFrame(CAB)

# %%
GRUPOS = ["between months of train", "March", "April"]
resumen = pd.DataFrame({
    "free level: typical change per link (km/h)": NIV.groupby("group").change.apply(lambda x: np.nanmedian(np.abs(x))),
    "links": NIV.groupby("group").change.count(),
    "discharge: typical change per bottleneck": DES.groupby("group").change.apply(lambda x: np.median(np.abs(x))),
    "bottlenecks × month": DES.groupby("group").size(),
}).reindex(GRUPOS)
resumen.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
col = {"between months of train": viz.INK2, "March": viz.SERIES[1], "April": viz.SERIES[2]}
for ax, T, x, bins, tit, etq in (
        (axes[0], NIV, "change", np.linspace(-5, 5, 81), "The free level of each link does change",
         "change in the free level of a link (km/h)"),
        (axes[1], DES.assign(change=100 * DES.change), "change", np.linspace(-6, 6, 61),
         "The discharge of each bottleneck does not", "change in the discharge of a bottleneck (%)")):
    for g in GRUPOS:
        y = T.loc[T.group == g, x].dropna()
        ax.hist(np.clip(y, bins[0], bins[-1]), bins=bins, density=True, histtype="step", lw=1.6, color=col[g],
                label=f"{g} ({len(y):,})")
    ax.set_xlabel(etq)
    ax.set_yticks([])
    ax.set_title(tit, loc="left", fontsize=10)
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
viz.nota(fig, "Each month of train against the rest of train; March and April (what is published) against all of train. Discharge: "
              "usual bottlenecks that were the head of a queue ≥ 20 times that month. The extremes pile up at the edge.")
CS.guardar(fig, "ch9-invariant")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **The free level does change.** Between two months of `train`, that of a link moves by a hundredth of a km/h: it is the sampling. In
#   March and April it moves by 0.8 km/h, some 60 times more, and each link on its own (D28). The simulator changed the cruising speed of
#   each link.
# - **The discharge of the bottlenecks hardly does.** A typical bottleneck changes by 0.5% in March and April, against 0.3% between months of
#   `train`.
#
# On the road: March brings another way of driving on the free road, but each bottleneck lets through the same as in January.
#
# For the network, which learned only from `train`, the new level was noise: it followed 7% of the jump. It stopped being noise when the lab
# brought it to the level of each link with what is published of the month (D29). For physics, the law of the queue had not changed. That is
# what the next section measures.
#
# ## 4. Physics explains what the network found
#
# The question of section 2, said with physics: **how fast does a queue go?** In chapter 2, the flow of a queue fell exactly on the congested
# branch of the triangle, $q = w\,(k_{jam} - k)$. And in chapter 4, a queue carries the flow its bottleneck lets through: its discharge
# $q_d$. Putting the two together, the density of the queue is $k = k_{jam} - q_d/w$ and its speed
#
# $$v^* = \frac{q_d}{k_{jam} - q_d/w}.$$
#
# If each bottleneck always discharges the same (section 3), each one fixes **one** queue speed. A road with a few active bottlenecks would
# then have a few slow levels, which is what the mixture found. This is the condition 3 that D1 left open. Before measuring, three
# predictions were written (D33):
#
# 1. in ≥ 70% of the usual bottlenecks of `train`, the median speed of the head link, while it is the head of a queue, is within 5 km/h of
#    $v^*$;
# 2. the same in March and in April, **with the discharge of `train`**: physics predicts a month it did not see;
# 3. in `D12_I5_N`, each slow level of the mixture (weight ≥ 0.05) falls within 5 km/h of the $v^*$ of one of the three bottlenecks with the
#    most queueing.

# %%
TOL = 5.0
CAB["error"] = CAB.v_obs - CAB.v_star
pred = []
for g in ("train", "March", "April"):
    x = CAB[(CAB.group == g) & (CAB.n >= (MIN_N if g == "train" else 5))].dropna(subset=["v_obs"])
    pred.append({"group": g, "bottlenecks": len(x), "within 5 km/h": (x.error.abs() <= TOL).mean(),
                 "median error (km/h)": x.error.median(), "|error| median (km/h)": x.error.abs().median()})
PRED = pd.DataFrame(pred).set_index("group")
print(PRED.round(3).to_string())
print(f"\nPrediction 1 (train ≥ 70%): {'met' if PRED.loc['train', 'within 5 km/h'] >= 0.7 else 'not met'}")
print(f"Prediction 2 (March and April ≥ 70%): {'met' if (PRED.loc[['March', 'April'], 'within 5 km/h'] >= 0.7).all() else 'not met'}")

# %%
top = CAB[(CAB.panel == P) & (CAB.group == "train")].sort_values("n_train", ascending=False).head(3)
top.insert(0, "bottleneck", [1, 2, 3])
lentos = G_tr[G_tr["mean (km/h)"] < 75].copy()
lentos["weight within the slow ones"] = lentos.weight / lentos.weight.sum()
lentos["distance to the nearest v* (km/h)"] = [float(np.min(np.abs(top.v_star.to_numpy() - m))) for m in lentos["mean (km/h)"]]
print(f"the three bottlenecks with the most queueing in {P} (n_train: times a head of a queue in train):\n"
      + top[["bottleneck", "n_train", "discharge", "v_star", "v_obs"]].round(1).to_string(index=False))
print("\nslow levels of the mixture:\n" + lentos.round(2).to_string(index=False))
escrita = lentos[lentos.weight >= 0.05]
print("\nPrediction 3, as it was written (weight ≥ 0.05 over all the readings): "
      + ("it cannot be evaluated, no slow level gets there" if escrita.empty else
         "met" if (escrita["distance to the nearest v* (km/h)"] <= TOL).all() else "not met"))
d1 = lentos[lentos["weight within the slow ones"] >= 0.05]
print("Read like D1, with the weight within the slow ones (after the fact): "
      + ("met" if (d1["distance to the nearest v* (km/h)"] <= TOL).all() else "not met"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
x = np.linspace(5, 90, 400)
bins = np.arange(5, 91, 1.5)
h, _ = np.histogram(s_tr, bins=bins)
h = h / (len(s_tr) * 1.5)  # density over all the readings, like the weights of the mixture
ax.bar(bins[:-1], h, width=1.5, align="edge", color=viz.MISSING, alpha=0.8, lw=0)
for _, g in G_tr[G_tr["mean (km/h)"] < 75].iterrows():
    y = g.weight * np.exp(-0.5 * ((x - g["mean (km/h)"]) / g["width (km/h)"]) ** 2) / (g["width (km/h)"] * np.sqrt(2 * np.pi))
    ax.plot(x, y, color=viz.SERIES[0], lw=1.4)
ax.set_ylim(0, 1.3 * h[bins[:-1] < 75].max())
for k, (_, r) in enumerate(top.iterrows()):
    ax.axvline(r.v_star, color=viz.SERIES[1], lw=1.2, ls="--")
    ax.text(r.v_star + 0.6, ax.get_ylim()[1] * (0.93 - 0.08 * k), f"v* bottleneck {k + 1}", fontsize=8, color=viz.SERIES[1])
ax.set_xlabel("speed (km/h); above 90, free flow, outside the chart")
ax.set_yticks([])
ax.set_title(f"{P}: slow bells of the mixture (blue)\nand v* of its three "
             "busiest bottlenecks (orange)", loc="left", fontsize=10)
ax = axes[1]
for g, mk in (("train", "o"), ("March", "s"), ("April", "^")):
    y = CAB[(CAB.group == g) & (CAB.n >= (MIN_N if g == "train" else 5))]
    ax.scatter(y.v_star, y.v_obs, s=14, marker=mk, alpha=0.7, lw=0,
               color={"train": viz.INK2, "March": viz.SERIES[1], "April": viz.SERIES[2]}[g], label=g)
lim = [0, 80]
ax.plot(lim, lim, color=viz.INK, lw=0.8)
ax.fill_between(lim, [l - TOL for l in lim], [l + TOL for l in lim], color=viz.SERIES[0], alpha=0.08, lw=0)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("v* of the triangle with the discharge of train (km/h)")
ax.set_ylabel("speed measured at the head of the queue (km/h)")
ax.set_title("All the bottlenecks: measured against v*", loc="left", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="upper left")
viz.nota(fig, "Blue band: ±5 km/h. v* = q_d / (k_jam − q_d / w) with the published triangle of the head link and the discharge "
              "of the bottleneck measured in train. March and April: bottlenecks that were a head ≥ 5 times in what is published.")
CS.guardar(fig, "ch9-levels")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **Predictions 1 and 2, met.**
#   - In 92% of the 237 usual bottlenecks, the head of the queue goes within 5 km/h of what the triangle gives with the discharge of the
#     bottleneck. The typical error is 0.7 km/h.
#   - In March and in April, with the discharge of `train`, 95 and 90%. Physics predicts how fast a queue will go in a month it did not see.
#   - It is not a complete surprise after chapter 2, where the flow of a queue fell on the congested branch. What is new is that this flow is
#     that of its bottleneck, and that this is enough to fix a level.
# - **Prediction 3, badly framed.** It asked for a weight ≥ 0.05 over all the readings, and in this corridor the queue is 6% of them, so no
#   slow level gets there (0.03, 0.02 and 0.01). As it was written, it cannot be evaluated.
#   - Read as in D1, with the weights within the slow ones, it is not met either. The wide bell at 66 km/h belongs to no bottleneck: it is the
#     passage between queue and free.
#   - The two narrow ones do fall close: the one at 24.4 km/h, 3.2 from bottleneck 3, and the one at 42.6, 2.7 from bottleneck 1.
#   - The three bottlenecks discharge almost the same (6,250–6,310 veh/h) and still fix different speeds: what changes is the triangle of their
#     head link.
#   - The histogram shows it better than the mixture: it has sharp peaks right at the three $v^*$ (17.7, 27.5 and 40 km/h). The mixture, with
#     only six bells for the whole corridor, joins the first two into a wide one at 24 km/h.
#   - All this is a reading, not a test: it was looked at after knowing the result.
#
# On the road: **a queue goes at the speed its bottleneck allows.** The levels the mixture found blindly are bottlenecks seen through the
# triangle. And they do not change from month to month because the discharge doesn't.
#
# This is condition 3 of an emergent state: it is met at each bottleneck, although the corridor's test was badly written. The world of data found
# the pattern; that of physics said what it was.
#
# ## 5. Where each one wins, and what comes from joining them
#
# The lab hid again one in five of the published readings of March and April, with their truth, and compared five ways of filling them in (D31).
# Each cell was given the **phase** its detector was living through, read from what is published on the same link: free; dense with no queue
# nearby; the 30 minutes before the queue arrives; the arrival front; the body of the queue; the departure front; the 30 minutes after it
# leaves; and "stop-and-go". The five ways:
#
# - the **straight line** between the previous reading and the next one of the same detector (chapter 5);
# - the **twin alone**: pure physics;
# - the **LightGBM of `v18`**, with the twin as an input: the physical version;
# - the **U-Net alone**: no physics;
# - **`ds4`**: half trees and half U-Net.
#
# The whole calculation takes a few minutes and retrains models, so here its results are loaded, saved in `results/`.

# %%
FASES = ["free", "dense", "before", "arrival", "body", "departure", "after", "stop_and_go"]
NOMBRE = {"free": "free", "dense": "dense, no queue nearby", "before": "30 min before the queue", "arrival": "arrival front",
          "body": "body of the queue", "departure": "departure front", "after": "30 min after", "stop_and_go": "stop-and-go"}
BRAZOS = {"line": "straight line", "twin": "twin alone", "v18": "v18 (physics)", "net": "U-Net alone", "ds4": "ds4"}
E = pd.read_csv(RES / "task1_phases.csv")
E = E[E.model.isin(BRAZOS)]
rv = E.pivot_table(index=["month", "phase"], columns="model", values="rmse_speed_kmh").rename_axis(columns=None)
celdas = E[E.model == "ds4"].pivot_table(index="phase", columns="month", values="cells")
tab = rv.xs("2031-03", level="month").reindex(FASES)[list(BRAZOS)].rename(columns=BRAZOS)
tab.insert(0, "cells", (celdas["2031-03"] / celdas["2031-03"].sum()).reindex(FASES).map("{:.1%}".format))
print("Speed error (km/h) in the re-hidden cells of March, by phase:\n" + tab.rename(index=NOMBRE).rename_axis(None).round(2).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(FASES))[::-1]
ax = axes[0]
mk = {"line": ("|", viz.INK2), "twin": ("x", viz.SERIES[1]), "v18": ("o", viz.SERIES[3]), "net": ("s", viz.SERIES[6]),
      "ds4": ("D", viz.SERIES[0])}
for b, (m, cl) in mk.items():
    ax.scatter(tab[BRAZOS[b]], y, marker=m, color=cl, s=36, label=BRAZOS[b], zorder=3)
ax.set_xscale("log")
ax.set_xlim(0.9, 160)
ax.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
ax.minorticks_off()
ax.set_yticks(y, [NOMBRE[f] for f in FASES], fontsize=8)
ax.set_xlabel("speed error in March (km/h, log scale)")
ax.set_title("Each way of filling in, phase by phase", loc="left", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="center right")
ax = axes[1]
for k, (mes, cl) in enumerate((("2031-03", viz.SERIES[1]), ("2031-04", viz.SERIES[2]))):
    r = (rv.xs(mes, level="month").ds4 / rv.xs(mes, level="month").v18).reindex(FASES)
    ax.barh(y + (0.2 if k == 0 else -0.2), r, height=0.38, color=cl, label={"2031-03": "March", "2031-04": "April"}[mes])
ax.axvline(1, color=viz.INK, lw=0.8)
ax.set_xlim(0.6, 1.05)
ax.set_yticks(y, [])
ax.set_xlabel("error of ds4 / error of v18")
ax.set_title("Where they part: at the edges of the queue", loc="left", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="lower right")
viz.nota(fig, "D31: 20% of what is published of March and April, hidden again, with its truth; trees and networks without seeing what "
              "was re-hidden. Below 1 = ds4 is less wrong than the physical version.")
CS.guardar(fig, "ch9-phases")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **Where traffic stays in its phase, they agree.**
#   - In free flow, which is 95% of the cells, `ds4` is wrong by 0.92 times what the physical version is.
#   - Inside the queue, 0.87–0.94 times. There, the U-Net alone is the one that loses (2.31 against 1.98 km/h): the speed stays glued to its
#     level, and the trees, with the surrounding readings, follow it better.
# - **Where it changes phase, they part.**
#   - In the 30 minutes before, at the two fronts and in the 30 minutes after, `ds4` is wrong by 0.71–0.82 times what `v18` is. They are 1.1% of
#     the cells and 34% of the error of the physical version.
#   - They all blur the front: they put the fall in speed halfway between two readings. The network, which sees the whole corridor, blurs it half
#     as much.
# - **The twin alone loses to the straight line almost everywhere**: in the body it is wrong by 3.5 times as much. It wins only at the departure
#   front (22.0 against 24.8 km/h) and in stop-and-go.
#
# With section 4 it makes sense. When a queue dissolves is set by the discharge of its bottleneck, which is measured. When a queue reaches a link
# is set by what arrives, which isn't.
#
# The queues in progress (Task 2) tell the same story. For each link of a window, what it does between its last reading before $T$ and the following
# 30 minutes, and what fraction of those cells each model marks as a queue:

# %%
CASOS = {"stays_free": "stays free", "queue_arrives": "the queue arrives", "queue_stays": "the queue stays", "queue_leaves": "the queue leaves"}
K = pd.read_csv(RES / "task2_cases.csv").set_index("case").loc[list(CASOS)].rename(index=CASOS)
print(pd.DataFrame({"cells": K["share"].map("{:.1%}".format), "physical version marks": K.marked_v18.map("{:.1%}".format),
                    "network marks": K.marked_net.map("{:.1%}".format)}).rename_axis(None).to_string())

# %% [markdown]
# **Reading.** It is the same pattern as in Task 1: the difference is at the edges.
#
# - Where the queue stays, both mark 98%.
# - When the queue reaches a new link, the network sees it 74% of the time and the physical version, 46%.
# - When the queue leaves, the network keeps marking a queue where there no longer is one 22% of the time; physics, 40%.
#
# Nobody separates the birth of a new queue: neither of the two knows the demand that will arrive (chapter 8, wall 1).
#
# ### Joining them
#
# The best version is neither of the two worlds alone. Three things were learned on joining them:
#
# **The network needed physics to score in conservation.** Task 3 judges whether cars are conserved from one link to the next, and that depends on
# the density $k = q/v$. The first U-Net learned $v$ and $q$ separately; at low speed, a small error in $v$ blows up in $q/v$. When the density was
# added to what it has to get right (D26), and it was mixed half and half with the trees, this happened (February, the reserved month of `train`):

# %%
d26 = pd.DataFrame([
    ("trees (D23)", 0.94373, 0.74392),
    ("U-Net alone, only v and q (D3)", 0.94172, 0.68405),
    ("U-Net ×3 alone, with density (D26)", 0.94684, 0.73683),
    ("half trees, half U-Net with density (D26)", 0.94798, 0.75178),
], columns=["model", "S_state (reconstruction)", "S_physics (conservation)"]).set_index("model")
d26["0.35·S_state + 0.15·S_physics"] = 0.35 * d26.iloc[:, 0] + 0.15 * d26.iloc[:, 1]
d26.round(5)

# %% [markdown]
# **Reading.**
#
# - Alone and without density, the network reconstructs almost like the trees, but conserves much worse: `S_physics` 0.684 against 0.744.
# - With the density in what it has to get right, it draws level with the trees on the Task 1 part.
# - Together, half and half, they go up +0.0027 over either of the two. What the network does well (the edges) and what the trees do well (the body
#   and conservation) do not get in each other's way.
#
# **The twin had got the parameter right and the structure wrong** (D32). March and April came with another capacity per link (section 3), so the lab
# recalibrated the twin with what is published of each month. The story predicted that it would improve at the departure front, which is where the
# discharge rules. It improved, but somewhere else and for another reason:

# %%
E32 = pd.read_csv(RES / "task1_phases_twin.csv")
r32 = E32.pivot_table(index=["month", "phase"], columns="model", values="rmse_speed_kmh").rename_axis(columns=None)
d32 = pd.DataFrame({f"{n}, {m}": (r32.xs(mes, level="month")[b] / r32.xs(mes, level="month").twin_train).reindex(FASES)
                    for b, n in (("twin_month", "discharges of the month"), ("twin_fewer", "fewer bottlenecks, those of train"))
                    for mes, m in (("2031-03", "March"), ("2031-04", "April"))}).rename(index=NOMBRE).rename_axis(None)
print("Error of the twin against the twin of train (below 1 = better):\n" + d32.round(3).to_string())

# %% [markdown]
# **Reading.** The twin recalibrated with the month is wrong by 11–16% less in the body of the queue, but hardly changes at the departure front. And
# the improvement does not come from the month: keeping as many bottlenecks as the month lets us see, chosen among the most frequent ones of `train`,
# gives the same. The twin had too many bottlenecks that almost never become active, and each one made queues that did not exist. The discharge was
# right (section 3); what failed was **which bottlenecks to believe in**.
#
# **Each one brought its own.** `ds4` is half trees, which read the surrounding readings and learn from what is published of the month itself, and half
# U-Net, which sees the whole corridor. Inside the queue the side of the trees rules; at the edges, that of the network. Assigning a model to each
# phase would gain little: at the edges, the network alone is wrong by only 0 to 7% less than the mixture, and the edges are 1% of the cells.

# %% [markdown]
# ## 6. The ending: what April said
#
# The competition closed on 7 November 2026. The final ranking does not use March but **April**, whose scores nobody had seen. Before the close, the
# lab wrote down what it expected of `ds4`: between 0.868 and 0.870, with a margin of ±0.025.
#
# Kaggle lets you keep submitting versions after the close. Those scores **do not count**, and the place they carry is imaginary: the one that score
# would have had against a ranking that is already frozen, in which the others do not improve. They are good for something else: finding out what the
# lab was missing. The ideas of `ds5` and `ds7` come from what other teams told when it was over.

# %%
finales = pd.DataFrame([
    ("v18", 0.85728, 0.85955, 270, "the physical version"),
    ("ds1", 0.86325, 0.86669, 135, "the queues in progress, with the corridor's network"),
    ("ds2", 0.86516, 0.86859, 126, "Task 1 with deeper trees"),
    ("ds4", 0.86707, 0.87022, 117, "Task 1 half and half, trees and U-Net: THE FINAL ONE"),
    ("ds5", 0.87206, 0.87440, 94, "the queue network learns only from windows like those that are asked"),
    ("ds7", 0.87599, 0.87896, 74, "in Task 1, a network that goes through the day there and back (GRU)"),
    ("ds8", 0.87649, 0.87988, 73, "the GRU alone, without trees"),
    ("ds9", 0.87798, 0.88102, 69, "the trees come back, only where the whole corridor goes dark"),
], columns=["version", "public (March)", "final (April)", "place", "what changed"])
finales["counts"] = ["yes"] * 4 + ["no: late"] * 4
print(finales.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

# %%
fig, ax = plt.subplots(figsize=(11, 3.9))
x = np.arange(len(finales))
ax.plot(x, finales["public (March)"], color=viz.INK2, marker="o", ms=4, lw=1, ls=":", label="public (March)")
ax.plot(x[:4], finales["final (April)"][:4], color=viz.SERIES[0], marker="o", ms=7, lw=2, label="final (April), before the close")
ax.plot(x[4:], finales["final (April)"][4:], color=viz.SERIES[0], marker="o", ms=7, lw=2, mfc=viz.SURFACE,
        label="April, late submission: does not count")
for i, r in finales.iterrows():
    ax.text(i, r["final (April)"] + 0.0016, f"{r['final (April)']:.3f}\n#{r.place}", ha="center", fontsize=8,
            fontweight="bold" if r.version == "ds4" else "normal", color=viz.INK)
ax.axvline(3.5, color=viz.SERIES[1], lw=1, ls="--")
ax.text(3.55, 0.8565, "close: 7 November", fontsize=8, color=viz.SERIES[1])
ax.set_xticks(x, finales.version)
ax.set_ylim(0.855, 0.888)
ax.set_ylabel("score (S_total)")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("The final score, and what was missing", loc="left")
viz.nota(fig, "Place among 802 teams with the April score. To the right of the line, the place is imaginary: the "
              "ranking was already frozen.")
CS.guardar(fig, "ch9-final")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **The result that counts is 0.87022, 117th of 802**, with `ds4`. It fell within what was written. The physical version alone, with 0.85955, would
#   have come 270th. From one to the other there is +0.0107 in April and +0.0098 in March: what was learned held in a new month.
# - **What was missing was not a larger model, but a better look at what is asked.**
#   - **Which queues to learn from** (`ds5`, +0.0042). The competition only asks about queues in progress that are about to change. Half of the
#     windows the network was learning from (51.5%) were stable queues, which are never asked about, and from them it learned that queues stay as
#     they are. The idea is that of the
#     [team in 83rd place](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/residual-gbdt-ensemble-physics-post-processing-an).
#   - **How to go through the day** (`ds7`, +0.0046). A GRU that goes through each link from the small hours to the night and back, and that listens to
#     its neighbours in each pass. It is smaller than the U-Net (0.58 million weights against 4.4), and it has the shape of the twin's filter and
#     smoother (chapter 5), learned from the data. The idea is that of the
#     [team in 24th place](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/24th-place-solution-bidirectional-gru-ensembles-a).
#   - **Where everything goes dark** (`ds8` and `ds9`, +0.0021 between the two). In each Task 2 window, the whole corridor stops being published for 90
#     minutes, and 1.9% of what Task 1 scores falls there. Outside those blackouts, the GRU does better alone; inside, where nobody sees anything, the
#     average with the trees is less wrong. It was in the organizer's documentation from the first day.
# - **On the birth of queues, nothing: 0.** From `v18` to `ds9` there is +0.0215, about half from the queues in progress (+0.0113) and half from Task 1
#   (+0.0102). But that wall was not entirely a wall: the
#   [team in 8th place](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/8th-place-solution-per-month-masked-u-net-and-per)
#   says it gets 0.83 of IoU where the lab stayed at ≈ 0.73. The lab does not know yet what that team saw.

# %% [markdown]
# ## What you take away
#
# - **Physics brings what doesn't change; data, what can't be seen.** Conservation, the triangle and the discharge of each bottleneck also hold in
#   months nobody saw. What reaches the road each day is not measured, and there a trained model reads the traces it leaves on the corridor.
# - **When the cause is measured, calculation is enough.** A queue goes at the speed its bottleneck allows: the triangle and a discharge predict it with
#   a typical error of 0.7 km/h in the months of `train`, and of 0.8 and 1.2 in March and April, which it had not seen. You don't need a
#   network for that.
# - **When the cause is hidden, the trained model wins.** Where the edge of a queue is depends on what arrives. The network, which sees the whole
#   corridor, places it better than the calibrated twin.
# - **A pattern that comes out of the data becomes knowledge when physics explains it.** The slow levels were numbers from a Gaussian mixture; with the
#   triangle, they are bottlenecks.
# - **Joining them asks both sides to give way.** The network needed density in order to conserve cars, and the twin needed the data to tell it which
#   bottlenecks not to believe in.
# - **Before improving the model, you have to know what is being asked.** Half of what was missing was not in the network, but in which queues it was
#   shown and on which cells it was scored.
#
# ## To think about
#
# 1. The network found which way information travels in a queue, but not how fast (the $w$ of chapter 2). What would you give it so that it could find it:
#    more data, another architecture or the equation?
# 2. In March the free level of each link changed and the discharge of the bottlenecks did not. If you were the simulator, which parameter would you
#    have touched to get that? (Hint: look at which branch of the triangle depends on which parameter.)
# 3. Think of another system you know: the climate, an epidemic, a market. Which part has a law that doesn't change, and which part depends on
#    something that is not measured? Where would you use equations and where a trained model?
