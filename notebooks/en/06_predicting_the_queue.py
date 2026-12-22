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
# # Traffic with data · 6. Predicting the queue (Task 2)
#
# **The road's question**: it is 17:00. Which links will be jammed at 17:30?
#
# It is Task 2 (weight 0.30). Unlike Task 1, it is **online**: for a window with origin $T$, only what is known up to $T$ may be
# used, for training too. There are two kinds of window, half and half:
#
# - **ongoing**: there is already a queue at $T$. The question is how it will move;
# - **onset**: there has been no queue in the last hour. The question is where one will be born.
#
# In this chapter:
#
# 1. the metric, the IoU, explained;
# 2. queues in progress: persistence, the twin and a trained model, with and without the twin;
# 3. queues being born: habit, the trained model and the rule that gave the most points in the whole lab (H17);
# 4. why the birth of a queue is so hard to predict: the demand that will arrive cannot be seen.
#
# The bench is the lab's: windows **made** from `train` with the official selection rule (`src/ventanas.py`), on two corridors,
# `D12_I5_N` and `D7_I405_N`. The models are trained with June–January and tested in February.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import gemelo_t1 as GT1  # noqa: E402
import gemelo_t2 as GT2  # noqa: E402
import ventanas as V  # noqa: E402
import viz  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)
PANELES = ["D12_I5_N", "D7_I405_N"]
PARAMS = dict(objective="binary", learning_rate=0.05, min_data_in_leaf=100, verbose=-1, num_threads=4, seed=0)
C, W_ON, W_GO = {}, {}, {}
for p in PANELES:
    c = V.cubo_colas(p)
    c["feb"] = np.array([str(d).startswith("2031-02") for d in c["days"]])
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    c["cap"], c["lanes"] = fd.capacity_vph.to_numpy(float), fd.lanes.to_numpy(float)
    c["desc"] = GT1.descargas(p, c, ~c["feb"])        # bottlenecks calibrated without February
    C[p] = c
    W_ON[p], W_GO[p] = V.onset_sinteticas(c), V.ongoing_sinteticas(c, p)
    print(f"{p}: {len(W_ON[p])} onset windows ({(W_ON[p].mes == '2031-02').sum()} in February), "
          f"{len(W_GO[p])} ongoing ({(W_GO[p].mes == '2031-02').sum()} in February)")

# %% [markdown]
# ## 1. The metric: the IoU
#
# For each window, the competition compares two sets of cells (link, reading) of the horizon $T+5, \dots, T+30$: those marked as
# a queue, $P$, and those that are really queued ($v \le 0.6\,v_f$), $R$. The score is the **Intersection over Union**:
#
# $$\mathrm{IoU} = \frac{|P \cap R|}{|P \cup R|}.$$
#
# It is 1 if you get the queued cells exactly right, and 0 if you hit none. It punishes both mistakes at once: **marking too
# much** makes the union larger, and **marking too little** makes the intersection smaller. If there is no queue and nothing is
# marked, the window scores 1. Only the cells with a reliable reading count.

# %%
R_ = np.zeros((8, 6), bool)
R_[2:6, 2:] = True
P1, P2, P3 = R_.copy(), np.zeros_like(R_), np.zeros_like(R_)
P1[2:6, :] = True                          # marked too much
P2[3:5, 3:] = True                         # marked too little
P3[1:5, 2:] = True                         # wrong place
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
cm = ListedColormap([viz.SURFACE, viz.SERIES[1], viz.SERIES[0], viz.SERIES[6]])
for ax, (tit, P_) in zip(axes, [("perfect", R_), ("marks too much", P1), ("marks too little", P2),
                                ("shifted by one link", P3)]):
    ax.imshow(R_ * 1 + P_ * 2, cmap=cm, vmin=0, vmax=3, origin="lower", aspect="auto")
    iou = (P_ & R_).sum() / (P_ | R_).sum()
    ax.set_title(f"{tit}: IoU = {iou:.2f}", loc="left", fontsize=9)
    ax.set_xticks(range(6), [f"+{5 * (i + 1)}" for i in range(6)], fontsize=7)
    ax.set_yticks([])
    ax.grid(False)
axes[0].set_ylabel("links")
viz.nota(fig, "Orange: real queue not marked. Blue: marked without a queue. Violet: hit (marked and queued). "
         "x axis: minutes after T.")
CS.guardar(fig, "ch6-iou")
plt.show()

# %% [markdown]
# Shifting a queue of four links by a single link already costs 0.4 of IoU; marking 50% too much, 0.33; marking a bit more than a
# third of the queue, 0.62.
#
# ## 2. Queues in progress (ongoing)
#
# Three predictors, from less to more:
#
# - **persistence**: each link repeats its last known state up to $T$ for the 30 minutes;
# - **the twin**: the 30-minute forecast of chapter 4, from the density of each link at $T$, with the edges frozen and the
#   bottlenecks calibrated; it is a queue where it predicts $v \le 0.6\,v_f$;
# - **a small LightGBM** that, for each link near a queue and each step of the horizon, estimates the probability of a queue from
#   what is known at $T$ (whether it is queued, its speed, the age of the reading, the neighbours, the position, the hour and
#   habit), and marks it if it is above 0.5. With and without the twin's forecast as one more input.
#
# The lab's LightGBM is richer (22 features); this one is a classroom version, trained here in a few seconds with two corridors.

# %%
def estado_en_T(c, d, t):
    """Speed, density and age (readings) of the last reliable value ≤ T of each link: history and published row at T."""
    ok = c["elig"][d, :, t - 12:t + 1].copy()
    ok[:, -1] &= c["avail"][d, :, t]
    idx = np.where(ok, np.arange(13), -1).max(1)
    L = len(idx)
    v = np.where(idx >= 0, c["v"][d, np.arange(L), t - 12 + np.maximum(idx, 0)], np.nan)
    q = np.where(idx >= 0, c["q"][d, np.arange(L), t - 12 + np.maximum(idx, 0)], np.nan)
    return v, q / np.maximum(v, 1.0), np.where(idx >= 0, 12 - idx, 99)


filas, GO = [], {}
for pno, p in enumerate(PANELES):
    c, w = C[p], W_GO[p]
    est = [estado_en_T(c, r.d, r.t) for r in w.itertuples()]
    vl, K0, edad = (np.array(x) for x in zip(*est))
    Vg = GT2.pronostico(p, c["links"], c["sentido"], K0, c["desc"])   # (windows, links, 6)
    GO[p] = {"vl": vl, "Vg": Vg}
    L = len(c["links"])
    for k, r in enumerate(w.itertuples()):
        cl = vl[k] <= 0.6 * c["vf"]
        cerca = np.zeros(L, bool)
        for i in np.flatnonzero(cl):
            cerca[max(0, i - 15):i + 16] = True
        ii = np.flatnonzero(cerca)
        for h in range(6):
            filas.append(pd.DataFrame({
                "panel": p, "pno": pno, "k": k, "mes": r.mes, "i": ii, "step": h + 1, "queue_T": cl[ii],
                "v_T": vl[k][ii] / c["vf"][ii], "age": edad[k][ii], "queue_upstream": np.r_[False, cl[:-1]][ii],
                "queue_downstream": np.r_[cl[1:], False][ii], "pos": ii / L, "hour": r.t / 12, "dow": c["dow"][r.d],
                "habit": V.p_hist(c, r.d, r.t + h + 1)[ii], "v_twin": Vg[k, ii, h] / c["vf"][ii],
                "y": c["Q"][r.d, ii, r.t + h + 1], "e": c["elig"][r.d, ii, r.t + h + 1]}))
X = pd.concat(filas, ignore_index=True)
RAS = ["pno", "step", "queue_T", "v_T", "age", "queue_upstream", "queue_downstream", "pos", "hour", "dow", "habit"]
tr, te = X[(X.mes != "2031-02") & X.e], X[X.mes == "2031-02"].copy()
for nombre, ras in (("LightGBM", RAS), ("LightGBM + twin", RAS + ["v_twin"])):
    m = lgb.train({**PARAMS, "num_leaves": 63}, lgb.Dataset(tr[ras], tr.y.astype(int)), num_boost_round=300)
    te[nombre] = m.predict(te[ras])
    if nombre == "LightGBM + twin":
        imp = pd.Series(m.feature_importance("gain"), ras)
print(f"training rows: {len(tr):,}; test rows (February): {len(te):,}")
print(f"weight of the twin in the LightGBM + twin: {imp['v_twin'] / imp.sum():.1%} of the gain")

out = []
for p in PANELES:
    c, w = C[p], W_GO[p]
    L = len(c["links"])
    for k, r in enumerate(w.itertuples()):
        if r.mes != "2031-02":
            continue
        fila = {"panel": p, "k": k,
                "persistence": V.iou_horizonte(c, r.d, r.t, np.repeat((GO[p]["vl"][k] <= 0.6 * c["vf"])[:, None], 6, 1)),
                "twin": V.iou_horizonte(c, r.d, r.t, np.nan_to_num(GO[p]["Vg"][k] <= 0.6 * c["vf"][:, None]).astype(bool))}
        g = te[(te.panel == p) & (te.k == k)]
        for nombre in ("LightGBM", "LightGBM + twin"):
            Pm = np.zeros((L, 6), bool)
            Pm[g.i.to_numpy(), g.step.to_numpy() - 1] = g[nombre].to_numpy() >= 0.5
            fila[nombre] = V.iou_horizonte(c, r.d, r.t, Pm)
        out.append(fila)
ONG = pd.DataFrame(out)
tabla = ONG.groupby("panel")[["persistence", "twin", "LightGBM", "LightGBM + twin"]].mean()
tabla.loc["mean of the two"] = tabla.mean()
print(f"{len(ONG)} ongoing windows of February")
tabla.round(3)

# %%
k_ej = ONG[ONG.panel == "D7_I405_N"].assign(d=lambda x: x["LightGBM + twin"] - x.persistence).sort_values("d").k.iloc[-3]
p, c = "D7_I405_N", C["D7_I405_N"]
r = W_GO[p].iloc[k_ej]
L = len(c["links"])
g = te[(te.panel == p) & (te.k == k_ej)]
Pm = np.zeros((L, 6), bool)
Pm[g.i.to_numpy(), g.step.to_numpy() - 1] = g["LightGBM + twin"].to_numpy() >= 0.5
real = np.where(c["elig"][r.d, :, r.t - 12:r.t + 7], c["Q"][r.d, :, r.t - 12:r.t + 7], np.nan)
filas_cola = np.flatnonzero(np.nan_to_num(real).any(1) | Pm.any(1))
i0, i1 = max(filas_cola.min() - 6, 0), min(filas_cola.max() + 7, L)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
pers = np.repeat((GO[p]["vl"][k_ej] <= 0.6 * c["vf"])[:, None], 6, 1)
paneles = [("what happened (history and horizon)", real), ("persistence", np.c_[real[:, :13], pers]),
           ("LightGBM + twin", np.c_[real[:, :13], Pm])]
b = np.r_[c["mp"], c["mp"][-1] + c["length"][-1]][i0:i1 + 1]
for ax, (tit, M) in zip(axes, paneles):
    CS.espacio_tiempo_km(ax, M[i0:i1].astype(float), b, h0=(r.t - 12) / 12, cmap=ListedColormap([viz.BLUE_RAMP[0],
                                                                                                    viz.SERIES[1]]),
                         vmin=0, vmax=1)
    ax.axvline((r.t + 1) / 12, color=viz.INK, lw=1)
    ax.set_title(tit, loc="left", fontsize=10)
    CS.eje_horas(ax, 0.25)
for ax in axes[1:]:
    ax.set_ylabel("")
viz.suptitulo(fig, f"{p}, {r.date}: an ongoing window with origin T = {int(r.t / 12)}:{5 * (r.t % 12):02d} "
              "(the black line); orange = queue", y=1.02)
CS.guardar(fig, "ch6-ongoing")
plt.show()
print(f"IoU of this window: persistence {ONG[(ONG.panel == p) & (ONG.k == k_ej)].persistence.iloc[0]:.2f}, "
      f"LightGBM + twin {ONG[(ONG.panel == p) & (ONG.k == k_ej)]['LightGBM + twin'].iloc[0]:.2f}")

# %% [markdown]
# **Reading.**
#
# - **Persistence** gets the bulk right, because a large queue does not disappear in half an hour, but it fails on what moves:
#   the tail that grows or shrinks, and the queue that dissolves.
# - **The twin on its own** improves somewhat on persistence: it knows how to move the queue, but it gets its tail wrong
#   (chapter 4).
# - **The trained model** beats both: it learned from eight months that a shallow queue with old readings usually dissolves, and
#   that a deep, long one goes on. **With the twin's forecast as an input, it gains more**: the twin tells it how the queue will
#   move in the next 30 minutes, something this small model has no other way of knowing.
# - In the lab, with 22 features (among them the trend of the speed and the distance to the ends of the queue), the twin added
#   quite a lot less: from 0.8146 to 0.8208 of ongoing IoU in October–February (H10), because the model already knew much of what
#   the twin tells it. Physics and feature engineering overlap.
#
# ## 3. Queues being born (onset)
#
# The competition's forum found out something about the window selector: **in the onset windows, the queue always appears at
# $T+30$**, never before ([thread](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/discussion/742328);
# the organizer [confirmed](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/discussion/742350) that it
# may be used). So the question is not *whether* or *when*, but **where**: which links to mark at $T+30$.
#
# Three rules are compared on the onset windows of February:
#
# - **habit**: the 3 links with the most history of queues at that time and on that day of the week (earlier days only);
# - **a small LightGBM** that gives each link a probability of being queued at $T+30$, from its position, its physical parameters
#   (capacity, lanes, $v_f$, whether the link ahead has less capacity), the hour, the day, habit and what it shows at $T$
#   (relative speed and flow). Marking **its 3 or its 5 most likely links**;
# - **the same LightGBM, marking the links with probability ≥ 0.4** (and at least the most likely one). The rule is not the
#   lab's: it is that of
#   [anubisyy's public notebook](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517). The lab
#   measured it in H17.

# %%
filas = []
for pno, p in enumerate(PANELES):
    c = C[p]
    L = len(c["links"])
    cap_abajo = np.r_[c["cap"][1:], c["cap"][-1]] / c["cap"]
    for k, r in enumerate(W_ON[p].itertuples()):
        v, K, _ = estado_en_T(c, r.d, r.t)
        filas.append(pd.DataFrame({
            "panel": p, "pno": pno, "k": k, "mes": r.mes, "i": np.arange(L), "pos": np.arange(L) / L,
            "hour": (r.t + 6) / 12, "dow": c["dow"][r.d], "habit": V.p_hist(c, r.d, r.t + 6), "vf": c["vf"],
            "lanes": c["lanes"], "cap_per_lane": c["cap"] / c["lanes"], "cap_downstream": cap_abajo,
            "v_T": v / c["vf"], "q_T": K * v / c["cap"], "q_bottleneck": np.r_[(K * v / c["cap"])[1:], np.nan],
            "y": c["Q"][r.d, :, r.t + 6], "e": c["elig"][r.d, :, r.t + 6]}))
X1 = pd.concat(filas, ignore_index=True)
RAS1 = ["pno", "pos", "hour", "dow", "habit", "vf", "lanes", "cap_per_lane", "cap_downstream", "v_T", "q_T"]
tr1, te1 = X1[(X1.mes != "2031-02") & X1.e], X1[X1.mes == "2031-02"].copy()
m1 = lgb.train({**PARAMS, "num_leaves": 31}, lgb.Dataset(tr1[RAS1], tr1.y.astype(int)), num_boost_round=300)
te1["p"] = m1.predict(te1[RAS1])
imp1 = pd.Series(m1.feature_importance("gain"), RAS1)
print("what the onset LightGBM uses (share of the gain):")
print((imp1 / imp1.sum()).sort_values(ascending=False).round(3).to_string())

REGLAS = {"habit, 3 links": lambda g: np.argsort(-g.habit.to_numpy())[:3],
          "LightGBM, 3 links": lambda g: np.argsort(-g.p.to_numpy())[:3],
          "LightGBM, 5 links": lambda g: np.argsort(-g.p.to_numpy())[:5],
          "LightGBM, p ≥ 0.4 (H17)": lambda g: np.union1d(np.flatnonzero(g.p.to_numpy() >= 0.4), np.argmax(g.p.to_numpy()))}
out = []
for (p, k), g in te1.groupby(["panel", "k"]):
    r = W_ON[p].iloc[k]
    fila = {"panel": p, "k": k, "length": int((g.y & g.e).sum()), "marks p≥0.4": len(REGLAS["LightGBM, p ≥ 0.4 (H17)"](g))}
    for nombre, f in REGLAS.items():
        fila[nombre] = V.iou_t30(C[p], r.d, r.t, f(g))
    out.append(fila)
ONS = pd.DataFrame(out)
tabla1 = ONS.groupby("panel")[list(REGLAS)].mean()
tabla1.loc["mean of the two"] = tabla1.mean()
print(f"\n{len(ONS)} onset windows of February")
tabla1.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
x = np.arange(len(REGLAS))
ax.bar(x, tabla1.loc["mean of the two"], color=[viz.INK2, viz.SERIES[0], viz.SERIES[0], viz.SERIES[6]])
for i, v in enumerate(tabla1.loc["mean of the two"]):
    ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x, [n.replace(", ", ",\n") for n in REGLAS], fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_ylabel("onset IoU (February)")
ax.set_title("Where the queue is born: which links to mark at T+30", loc="left", fontsize=10)
ax = axes[1]
bins = np.arange(0.5, ONS.length.max() + 1.5)
ax.hist(ONS.length, bins=bins, color=viz.SERIES[1], alpha=0.7, label="links queued at T+30 (real)")
ax.hist(ONS["marks p≥0.4"], bins=bins, histtype="step", color=viz.SERIES[6], lw=2, label="links marked with p ≥ 0.4")
ax.axvline(3, color=viz.INK2, ls=":", lw=1)
ax.text(3.1, ax.get_ylim()[1] * 0.9, "3 fixed", fontsize=7, color=viz.INK2)
ax.set_xlabel("links")
ax.set_ylabel("windows")
ax.legend(fontsize=7)
ax.set_title("A queue being born does not have a fixed size", loc="left", fontsize=10)
CS.guardar(fig, "ch6-onset")
plt.show()

# %% [markdown]
# **Reading.**
#
# - **Habit already knows a lot**: queues are born at the usual bottlenecks (chapter 4). Marking the 3 links with the most history
#   of queues at that time gets a good part right.
# - **The trained model knows more**, and what it uses is almost all **where the link is, its capacity and the hour**: position,
#   capacity per lane, habit and hour take almost all of the gain. What the link shows at $T$ (its speed and its flow) hardly
#   weighs.
# - **But marking a fixed number of links spoils it.** A queue being born takes up from 1 to 8 links (median 2). With 3 fixed
#   marks there are too many on small queues and too few on large ones, and with 5 fixed, more so. The model already knows how
#   many: its probability is almost 0 or almost 1. **Marking the links with p ≥ 0.4** follows the real size of the queue, and the
#   IoU jumps.
# - In the lab, this rule was **the largest jump in score of the whole competition after framing each task properly**: from
#   0.81371 to 0.85142 on the public leaderboard (`v9` → `v10`, H17), with the March onset IoU going from ≈ 0.48 to ≈ 0.73. The
#   model did not change; the way of marking did. The idea is anubisyy's; the lab took a week to try it after reading it, and
#   that week is on the list of what it would do differently.

# %% [markdown]
# ## 4. Why it is so hard to know where a queue is born
#
# The onset model hardly uses what happens at $T$. Shouldn't physics say which bottleneck is about to break down? Three tests.
#
# ### 4a. Half an hour before, the bottleneck that will break down is not fuller
#
# According to chapter 3, a queue is born when what arrives exceeds what the bottleneck lets through. Then, at $T$, the links that
# will jam at $T+30$ should have a more loaded bottleneck ahead of them than those that won't. In each onset window we measure,
# among its 10 links with the most habit of queueing, whether the flow of the link ahead (the bottleneck) at $T$, relative to its
# capacity, separates those that break down from those that don't. The measure is the AUC: the probability that a link that breaks
# down has a more loaded bottleneck than one that doesn't; 0.5 is tossing a coin, and 1, separating perfectly.

# %%
def auc(a, b):
    """Probability that an element of `a` exceeds one of `b` (ties count half)."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


aucs, rompen, no_rompen = [], [], []
for (p, k), g in X1[X1.mes >= "2030-10"].groupby(["panel", "k"]):
    top = g.nlargest(10, "habit")
    top = top[top.e & np.isfinite(top.q_bottleneck)]
    si, no = top[top.y].q_bottleneck, top[~top.y].q_bottleneck
    if len(si) and len(no):
        aucs.append(auc(si, no))
        rompen += list(si)
        no_rompen += list(no)
print(f"{len(aucs)} onset windows from October to February; AUC of the flow at the bottleneck at T: {np.mean(aucs):.3f}")
print(f"flow/capacity of the bottleneck at T (median): those that break down {np.median(rompen):.3f}; "
      f"those that do not {np.median(no_rompen):.3f}")

# %% [markdown]
# The flow of the bottleneck at $T$ separates little: an AUC of 0.65, close to tossing a coin, and the medians of the two groups
# are very close (and mixing windows, even the other way round). It is what the lab found with the calibrated discharge of each
# bottleneck (H1, refuted: AUC 0.614 within each window, below the 0.65 it was asked for; 0.660 against 0.667 of relative flow).
# **Half an hour before, all the bottlenecks rise together with the rush hour**, and which one breaks down first is decided by what
# arrives in the following 30 minutes.
#
# ### 4b. The twin, with its edges frozen, does not see queues being born
#
# The twin runs from the state at $T$ of each February onset window, and we look at what part of the real queue of $T+30$ it
# predicts.

# %%
vistos, total, alguna = 0, 0, 0
for p in PANELES:
    c = C[p]
    w = W_ON[p][W_ON[p].mes == "2031-02"]
    K0 = np.array([estado_en_T(c, r.d, r.t)[1] for r in w.itertuples()])
    Vg = GT2.pronostico(p, c["links"], c["sentido"], K0, c["desc"])
    for j, r in enumerate(w.itertuples()):
        real = c["Q"][r.d, :, r.t + 6]
        pred = np.nan_to_num(Vg[j, :, 5] <= 0.6 * c["vf"]).astype(bool)
        vistos += int((real & pred).sum())
        total += int(real.sum())
        alguna += int(pred.any())
print(f"the twin predicts {vistos} of the {total} links queued at T+30 ({vistos / total:.1%}); "
      f"it marks some queue in {alguna} of {sum((W_ON[p].mes == '2031-02').sum() for p in PANELES)} windows")

# %% [markdown]
# The twin hardly sees queues being born: one in ten links that break down. It is not a failure of the physics: **with the edges
# frozen, no more demand reaches the twin than at $T$**, and with the demand of $T$ no bottleneck breaks down (that is why it is an
# onset window). The lab measured the same in the eight corridors: with the edges frozen, the twin sees 4.7% of the queues being
# born (H11); given the **typical** demand that grows at that hour, 9.8% (E6). Typical demand is not enough: what decides is the
# demand of **that** day.
#
# ### 4c. The wall, on the blackboard
#
# The blackboard road of chapter 3, with two days that are **identical until $T$** = 1:00: 3,700 veh/h arrive. On day A, demand
# rises to 4,400 after $T$; on day B, it stays the same. The bottleneck lets 4,000 through.

# %%
car = CS.carretera(largo_km=16, dx=0.2, carriles=3, vf=110, C_carril=2000, kjam_carril=100, cuellos=[(12.0, 13.6, 2)])
K0p = np.full(car["nc"], 3700 / 110)
dias = {"A: demand rises after T": lambda t: float(np.interp(t, [0, 1.0, 1.25, 9], [3700, 3700, 4400, 4400])),
        "B: demand stays the same": lambda t: 3700.0}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
tt = np.linspace(0, 2, 200)
for j, (nombre, dem) in enumerate(dias.items()):
    axes[0].plot(tt, [dem(x) for x in tt], color=viz.SERIES[j * 2], lw=2 - j * 0.6, label=nombre.split(":")[0])
    s_ = CS.simular(car, dem, horas=2.0, delta=0.044, cada_s=60, k0=K0p)
    ax = axes[j + 1]
    CS.espacio_tiempo_km(ax, (1 - s_["v"] / car["vf"][None, :]).T, car["bordes"], dt_h=1 / 60)
    ax.axvline(1.0, color=viz.INK, lw=1)
    ax.axvline(1.5, color=viz.INK, lw=0.8, ls="--")
    ax.set_title(nombre, loc="left", fontsize=9)
    en = s_["v"] <= 0.6 * car["vf"][None, :]
    f30 = int(np.argmin(np.abs(s_["t"] - 1.5)))
    print(f"{nombre}: identical at T; queue at T+30: {en[f30].sum() * car['dx']:.1f} km")
axes[0].axvline(1.0, color=viz.INK, lw=1)
axes[0].axhline(4000, color=viz.SERIES[1], ls=":", lw=0.8)
axes[0].text(0.03, 4040, "bottleneck capacity", fontsize=7, color=viz.SERIES[1])
axes[0].set_xlabel("hour")
axes[0].set_ylabel("arriving demand (veh/h)")
axes[0].legend(fontsize=7, loc="lower right")
axes[0].set_title("Two days that are the same until T", loc="left", fontsize=9)
axes[2].set_ylabel("")
CS.guardar(fig, "ch6-wall")
plt.show()

# %% [markdown]
# **Reading.** Up to the black line ($T$) the two days are **exactly the same**: same demand, same state of the road, same
# readings. At $T+30$ (the dashed line), one has a queue and the other doesn't. **No model that only looks up to $T$ can tell them
# apart**, however good it is, physical or trained. And if the demand is in the bistable band (chapter 3), not even knowing it is
# enough: a disturbance decides.
#
# This is the **wall of information**. In the competition it shows like this: what can be known is *where queues usually* are born
# at each hour (habit, geometry), and that is what the model learns. What cannot be known is whether today, at this bottleneck, the
# demand of the next 30 minutes will exceed the discharge. On the public board, onset stayed at ≈ 0.73 of IoU, against 0.95 on the
# `train` bench: March is another road (another seed of the simulator), with its own demands, and the habit of `train` only
# transfers in part. Learning from March as well raised it on the bench from 0.749 to 0.801 (H18), and that only counts for April.
#
# ## Summary
#
# - The IoU punishes marking too much and too little; a queue of four links shifted by one already costs 0.4.
# - **Queues in progress**: persistence gets the bulk right; the trained model knows which ones dissolve; the twin, as an input,
#   tells it how they will move. The hard part is the end of the afternoon, when small queues dissolve or not depending on what
#   arrives (the same wall).
# - **Queues being born**: where they are born is told by geometry and habit; how many links they take up is something the model
#   knows, and marking by probability instead of a fixed number was the lab's largest jump (+0.038 on the public board).
# - **Which bottleneck breaks down today** depends on the demand that will arrive, and that cannot be seen. Neither the flow at $T$
#   nor the twin with typical demand tells you.
#
# ## To think about
#
# 1. Persistence has a high IoU in an ongoing window although "it knows nothing". Why? What kind of queue makes persistence fail?
# 2. If you had access to the GPS navigators of the cars that will arrive in the next 30 minutes, which task would you improve, and
#    why? Which part of the wall would you knock down and which part not (think about the bistable band)?
