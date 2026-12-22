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
# # Traffic with data · 8. What physics explains, and where it ends
#
# Seven chapters later, the question from the beginning: **how well can we know what is happening on a motorway where we are not
# looking?** This chapter closes the physical view in three parts (chapter 9 tells what happened when looking at the data without
# physics):
#
# 1. where the lab's points on the leaderboard came from, version by version;
# 2. what physics explains, with the numbers of the series;
# 3. the **three walls** that are not about physics (information, noise and identifiability) and that set the ceiling.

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
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402
from task4.build_task4_odme_artifacts import load_operator, released_counts  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)

# %% [markdown]
# ## 1. Where the points came from
#
# Each version submitted to the public leaderboard (March 2031) changed a single thing from the previous one, so the difference in
# score is what that change is worth. The figures are those of the lab's record; `v4` and `v5` were built but not submitted, and
# `v11` and `v12` only change April, which is not visible on the public board.

# %%
versiones = pd.DataFrame([
    ("v0", 0.55343, "official baseline", "—"),
    ("v1", 0.79409, "framing each task properly: LightGBM in Task 1, queue rules, ODME with the counts of the month", "framing"),
    ("v2", 0.79809, "a LightGBM for the onset", "trained model"),
    ("v3", 0.80388, "a LightGBM for the queues in progress", "trained model"),
    ("v6", 0.80742, "the twin as an input (Tasks 1 and 2: H6l, H10) and more sample (H13)", "physics as an input"),
    ("v7", 0.80867, "the onset without the habit of train (H16)", "how to mark the onset"),
    ("v8", 0.81161, "marking 4 links in the onset instead of 3 (E7)", "how to mark the onset"),
    ("v9", 0.81371, "marking 5 links (E7)", "how to mark the onset"),
    ("v10", 0.85142, "marking the links with p ≥ 0.4 (H17)", "how to mark the onset"),
    ("v11–v12", 0.85142, "April also learns from March (H18, H20); only the private score changes", "new month"),
    ("v13", 0.85308, "Task 1 learns from what is published of the month itself (H21)", "new month"),
    ("v14", 0.85350, "…with three masks instead of one (H23)", "new month"),
], columns=["version", "public", "what changed", "kind"])
versiones["gain"] = versiones.public.diff()
print(versiones[["version", "public", "gain", "what changed"]].to_string(index=False, float_format=lambda x: f"{x:+.5f}"
                                                                         if abs(x) < 0.5 else f"{x:.5f}"))

# %%
tipos = ["framing", "trained model", "physics as an input", "how to mark the onset", "new month"]
etiquetas = {"framing": "framing each\ntask properly", "trained model": "trained\nmodels",
             "physics as an input": "the twin\nas an input*", "how to mark the onset": "how to mark\nthe onset",
             "new month": "learning from\nthe new month"}
suma = versiones.groupby("kind", sort=False).gain.sum().reindex(tipos)
fig, ax = plt.subplots(figsize=(11, 4.2))
base = versiones.public.iloc[0]
ax.bar(0, base, color=viz.MISSING)
ax.text(0, base + 0.005, f"{base:.3f}", ha="center", fontsize=8)
nivel = base
cols = [viz.SERIES[0], viz.SERIES[3], viz.SERIES[2], viz.SERIES[6], viz.SERIES[4]]
for j, (t, s) in enumerate(suma.items(), start=1):
    ax.bar(j, s, bottom=nivel, color=cols[j - 1])
    ax.text(j, nivel + s + 0.005, f"+{s:.4f}", ha="center", fontsize=8)
    nivel += s
ax.bar(len(tipos) + 1, nivel, color=viz.INK2)
ax.text(len(tipos) + 1, nivel + 0.005, f"{nivel:.4f}", ha="center", fontsize=8)
ax.set_xticks(range(len(tipos) + 2), ["official\nbaseline (v0)"] + [etiquetas[t] for t in tipos] + ["v14"], fontsize=8)
ax.set_ylim(0.5, 0.9)
ax.set_ylabel("public score (S_total)")
ax.set_title("Where the lab's points on the public leaderboard came from", loc="left")
viz.nota(fig, "* v3 → v6 also includes three times the sample for Task 1 (H13); the twin's part is ≈ 0.002.")
CS.guardar(fig, "ch8-gains")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **Almost everything came from framing each task properly** (+0.24): filling in with what comes before and after at the same
#   detector, marking the queue where it usually is, and solving the trips with the counts of the month itself. It is chapters 5, 6
#   and 7 in their simplest version.
# - **The second jump was a rule, not a model** (+0.044, almost all of it from H17): marking in the onset the links the model
#   considers likely, instead of a fixed number. The model already knew how many links a queue being born takes up. The rule is that
#   of [anubisyy's public notebook](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517) (chapter 6).
# - **Physics as an input added little in points** (≈ +0.003 with the sample; ≈ +0.002 the twin alone). But it said where to look and
#   where not to (section 2).
# - **Learning from the new road** (+0.002): March and April are other scenarios of the simulator; showing the model what is published
#   of the month itself closed part of the fall.
#
# ## 2. What physics explains
#
# | What physics says | What the series measured | Chapter |
# |---|---|---|
# | Each density has its flow (the fundamental diagram) | The data follow the published triangle: `S_FD` 0.990, and in congestion the measured flow is that of the triangle (median 1.000) | 2 |
# | First order, with no visible anticipation | 85.6% of the edges of queues are abrupt at 5 min (H7); the congested cloud does not spread | 2 |
# | Queues are born just upstream of a bottleneck | 75% of the 228 usual bottlenecks are at a capacity drop, against 31% of the links; 99.3% of the February heads fall at a usual bottleneck | 4 |
# | With a queue, the bottleneck discharges somewhat less (capacity drop) | Median 92.4% of the published capacity; each bottleneck repeats its discharge every month (correlation 0.981) and in March (ratio 1.001, with the direction right) | 3, 4 |
# | Cars are conserved; changes travel at $+v_f$ and $-w$; shocks, at $(q_2-q_1)/(k_2-k_1)$ | The blackboard CTM conserves to $10^{-9}$ and its queue tail moves at −5.57 and +7.08 km/h against −5.56 and +7.09 from the formula | 3 |
# | The twin propagates a queue that already exists | It gets the body and the head right; on the corridor with the most queueing it beats persistence at 15 and 30 min | 4 |
# | Physics knows when a front crosses | In the gaps with a front it is believed by half ($\lambda$ ≈ 0.46); as an input, it improves the LightGBM (Tasks 1 and 2) | 5, 6 |
# | A queue is a block: fixed head, straight tail, cars that accumulate | Six physical features are worth as much as 378 raw numbers in the ongoing windows (0.7943 against 0.7956 on the March bench; H25), and together they add +0.0052. It does not show on the public board: it is played out in 40 windows | 6 |
#
# Physics gets **the shape** of the phenomenon right: where queues are born, how they move inside, how fast the waves travel, how much
# each bottleneck lets through. What it cannot do is make up what is not measured.

# %% [markdown]
# ## 3. The three walls
#
# ### Wall 1: information
#
# Whether a bottleneck breaks down in the next 30 minutes depends on **the demand that arrives**, and that demand is not seen with the
# precision it would take:
#
# - a front moves at $U = \Delta q/\Delta k$; an error of 200 veh/h in what arrives is half a kilometre in 15 minutes (chapter 3: the
#   real queue of 13 June was short by ~300 veh/h);
# - half an hour before, the bottleneck that will break down is not more loaded than the others (H1: AUC 0.614; chapter 6: 0.65). And
#   giving the model the load of each link does not fix the change of road: in March it does not go up (H28, −0.007 with the flow
#   instead of the speed), and neither does looking at where there was a queue on the three previous days (H27, −0.013);
# - the twin with the edges frozen sees 4.7% of the queues being born; with the typical growing demand, 9.8% (H11, E6). What decides is
#   the demand of *that* day;
# - and the simulator **draws a different seed for the scenario of each test month**: according to its configuration
#   (`config/synthetic_release_v1.json`), those of validation and private are chosen at random and kept by the organizers. The habit of
#   `train` only transfers in part (onset fell from ≈ 0.95 on the bench to ≈ 0.73 on the public board).
#
# On the blackboard (chapter 6) it was seen in its pure form: two days identical until $T$, one with a queue at $T+30$ and the other
# without it. With the bistable band of chapter 3, not even knowing the demand would always be enough.
#
# ### Wall 2: noise
#
# Each detector measures with a small error: ~1 km/h and ~17 cars per hour and lane in free flow (chapter 1). For reconstructing speeds
# that is not much (the ceiling of Task 1 is at ≈ 0.956), but Task 3 scores **conservation**: how many cars each link gains or loses
# between two readings, $\Delta N = N(t+5) - N(t)$ with $N = (q/v)\,L$. And that change is small. How much of it is noise? With the
# variogram of chapter 1 applied to $N$:

# %%
P = "D12_I5_N"
c = datos.cubo_train(P)
N = c["q"] / np.maximum(c["v"], 1.0) * c["length"][None, :, None]
rel = c["v"] / c["vf"][None, :, None]
filas = []
for nombre, est in (("free", c["elig"] & (rel >= 0.9)), ("queued", c["elig"] & (rel <= 0.6))):
    g = [0.5 * np.nanmean((N[:, :, l:] - N[:, :, :-l])[est[:, :, l:] & est[:, :, :-l]] ** 2) for l in (1, 2)]
    ruido = max(2 * g[0] - g[1], 0.0)
    filas.append({"readings": nombre, "typical change between readings, |ΔN| (cars)": np.sqrt(2 * g[0]),
                  "noise of N, σ (cars)": np.sqrt(ruido), "share of the change that is noise": ruido / g[0]})
RU = pd.DataFrame(filas).set_index("readings")
RU.round(2)

# %% [markdown]
# **Reading.**
#
# - A typical link holds few cars, and **between two readings they change by less than one** in free flow (0.7 root mean square). The
#   reading noise of $N$ is 0.3 cars: **more than a third of the variance of the change (37%) is noise**. In a queue the real change is
#   larger and the noise weighs less (21%).
# - The bookkeeping of Task 3 compares measured changes that carry that noise inside, and that is why it has a low ceiling: even an
#   oracle that knew the noiseless state would score ~0.66 in conservation; with the smoothed truth, the same (H9). No physics can fix
#   it: noise cannot be guessed.
# - (This calculation assumes that real traffic changes in jumps; if it changed smoothly, the noise would come out larger. The lab's
#   first estimate, "more than half of the change is noise", used a smoothing that also removes real change and was probably inflated.)
#
# ### Wall 3: identifiability
#
# In chapter 7, the matrix that turns trips into counts was wide: 35 counts and 630 trips. Its **singular values** say how many
# directions of the trips the counts see: as many as there are non-zero singular values.

# %%
pid, lid, A, paths = load_operator(datos.REL / "corridors" / "D12_I405_S" / "network")
cnt = released_counts(datos.REL, "D12_I405_S", "train")
li = {l: i for i, l in enumerate(lid)}
Am = A[[li[l] for l in cnt.link_id if l in li]]
sv = np.linalg.svd(Am, compute_uv=False)
print(f"{Am.shape[0]} counts × {Am.shape[1]} trips: {np.sum(sv > 1e-9)} non-zero singular values; "
      f"{Am.shape[1] - np.sum(sv > 1e-9)} invisible directions")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axes[0]
ax.bar(["edges\nfrozen (H11)", "typical demand\nthat grows (E6)"], [4.7, 9.8], color=[viz.SERIES[2], viz.SERIES[2]])
ax.axhline(100, color=viz.INK2, ls=":", lw=0.8)
for i, v in enumerate([4.7, 9.8]):
    ax.text(i, v + 2, f"{v}%", ha="center", fontsize=9)
ax.set_ylim(0, 105)
ax.set_ylabel("% of the queues being born")
ax.set_title("1. Information: the twin\ndoes not see queues being born", loc="left", fontsize=10)
ax = axes[1]
r = RU.loc[["free", "queued"]]
ax.bar(r.index, 100 * r["share of the change that is noise"], color=viz.SERIES[1])
for i, v in enumerate(100 * r["share of the change that is noise"]):
    ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
ax.set_ylim(0, 105)
ax.set_ylabel("% of the change in cars between readings")
ax.set_title("2. Noise: how much of the change\nin cars is reading noise", loc="left", fontsize=10)
ax = axes[2]
ax.semilogy(np.arange(1, len(sv) + 1), sv, "o", color=viz.SERIES[0], ms=4)
ax.axvspan(len(sv) + 0.5, Am.shape[1], color=viz.SERIES[1], alpha=0.12, lw=0)
ax.text(Am.shape[1] * 0.55, sv.max() / 3, f"{Am.shape[1] - len(sv)} directions\nthe counts\ncannot see", ha="center",
        fontsize=8, color=viz.SERIES[1])
ax.set_xscale("log")
ax.set_xlim(0.8, Am.shape[1])
ax.set_xlabel("direction (out of 630 possible)")
ax.set_ylabel("singular value")
ax.set_title("3. Identifiability: what\nthe counts can fix", loc="left", fontsize=10)
CS.guardar(fig, "ch8-walls")
plt.show()

# %% [markdown]
# **Reading.** Three walls, three natures:
#
# 1. **Information**: what decides the future (the demand of the next 30 minutes) is not in today's data. You can know where queues
#    *usually* are born; not whether this one will be born today.
# 2. **Noise**: what conservation scores (the change in cars in 5 minutes) is smaller than the error with which it is measured. You can
#    reach the ceiling; not go past it.
# 3. **Identifiability**: the counts of a linear corridor do not contain the split of the trips. Only 35 of the 630 directions are
#    visible; the prior decides the others.
#
# None of the three is a failure of the model. A better model, physical or trained, runs into the same wall.
#
# ## 4. Where the points are left
#
# With the lab's probes (submitting the best version with one task swapped for the baseline's), `v14` splits like this on the public
# board:

# %%
reparto = pd.DataFrame({
    "weight": [0.50, 0.30, 0.20],
    "achieved (v14)": [0.4290, 0.30 * 0.75, 0.1988],
    "known ceiling": [0.35 * 0.956 + 0.15 * 0.77, 0.30, 0.20],
}, index=["Tasks 1 and 3 (hidden present)", "Task 2 (the future)", "Task 4 (the trips)"])
reparto["left to the full weight"] = reparto.weight - reparto["achieved (v14)"]
reparto["left to the ceiling"] = reparto["known ceiling"] - reparto["achieved (v14)"]
print(reparto.round(3).to_string())
print(f"\ntotal: {reparto['achieved (v14)'].sum():.4f} (with S_queue rounded to 0.75; the public score is 0.85350)")

# %% [markdown]
# **Reading.**
#
# - **Tasks 1 and 3**: 0.07 are missing, but almost all of it is noise. Up to the honest ceiling (≈ 0.956 in Task 1 and ≈ 0.77 in
#   conservation) there are some 0.02 left.
# - **Task 2**: 0.075 are missing, and it is where the most room is left, because its labels have no noise. But what is missing is almost
#   all behind the wall of information: where a queue is born today and when it dissolves at the end of the afternoon. The top of the
#   leaderboard (≈ 0.92) gets almost all of its extra points here.
# - **Task 4**: 0.994; there is nothing left to gain without outside information.
#
# ## What you take away
#
# - **The physics of a motorway fits in two ideas**: cars are conserved, and each density has its flow. From there come the waves, the
#   shocks, the queues that grow backwards and a twenty-line program that reproduces them.
# - **Data can be questioned with physics**: the triangle says that the simulator is first-order; the bottlenecks show up in the data on
#   their own, where the geometry says; the capacity drop can be measured and repeats every month.
# - **A physical model does not compete with a trained one; it gives it what it doesn't know**: the moment when a front crosses, how a
#   queue will move. Together they beat either one alone.
# - **And you have to know where each model ends**: before looking for more points, ask whether what is missing is in the data. Sometimes
#   it isn't (tomorrow's demand), sometimes it is noise (the change in cars in 5 minutes), and sometimes the problem has no single
#   solution (the trips). Recognising a wall is a result too.
#
# ## To think about
#
# 1. Of the three walls, which would you knock down with a new sensor, which with more data of the same kind, and which cannot be knocked
#    down? Reason each one out.
# 2. The largest jump after framing the tasks properly did not come from a better model, but from changing how a probability was turned into
#    a decision (to mark a link or not). Do you know other problems where the same thing happens (medical diagnosis, spam filters,
#    alerts)?
# 3. If you had to design the competition so that physics counted for more, what would you change: the resolution of the data, the tasks or
#    the metric?
