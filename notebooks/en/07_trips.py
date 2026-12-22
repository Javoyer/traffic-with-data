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
# # Traffic with data · 7. The trips (Task 4)
#
# **The road's question**: of the cars on the motorway in the afternoon rush hour, where do they come from and where are they
# going?
#
# It is Task 4 (weight 0.20), the estimation of the **origin-destination matrix** from counts (ODME, *origin-destination matrix
# estimation*). It is a problem of linear algebra, and it has a catch that can be seen with three zones and two links. In this
# chapter:
#
# 1. how the problem is written: counts = matrix × trips;
# 2. a blackboard example: one long trip and two short ones give the same counts;
# 3. the real corridor, `D12_I405_S`: 630 possible trips and 35 counts;
# 4. how the competition solves it: the counts plus a **prior**;
# 5. the wall: three solutions that match the counts and tell different stories.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc
from scipy.linalg import null_space

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor" / "trafficflowbench" / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402
from task4.build_task4_odme_artifacts import REG_LAMBDA, load_operator, released_counts, released_prior, solve  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Counts = matrix × trips
#
# The corridor is divided into **zones**: the ends and each group of ramps. A trip goes from an origin zone to a destination zone
# downstream, and on a linear corridor there is **only one path** between two zones. Let $f_j$ be how many cars make trip $j$ in
# the rush hour, and $c_i$ how many cars the detector of link $i$ counts. Each car is counted on every link of its path, so
#
# $$c_i = \sum_j A_{ij}\, f_j, \qquad A_{ij} = \begin{cases}1 & \text{if path } j \text{ passes through link } i\\ 0 & \text{if not}\end{cases}$$
#
# or, in matrix form, $\mathbf{c} = A\,\mathbf{f}$. It is the conservation of chapter 3, counted by paths: cars neither appear nor
# vanish along their trip. $A$ is the path-link **incidence matrix** (`path_link_incidence.csv`). Task 4 gives $\mathbf{c}$ and
# asks for $\mathbf{f}$.
#
# ## 2. The blackboard: three zones, two links
#
# Three zones in a row, A, B and C, joined by two links, AB and BC. There are three possible trips: A→B, B→C and A→C. The counts
# are
#
# $$\begin{pmatrix} c_{AB} \\ c_{BC} \end{pmatrix} = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{pmatrix}
#   \begin{pmatrix} f_{A\to B} \\ f_{B\to C} \\ f_{A\to C} \end{pmatrix}.$$
#
# Two equations and three unknowns. The matrix has rank 2, so its **kernel** (the $\mathbf{f}$ with $A\mathbf{f} = 0$) has
# dimension $3 - 2 = 1$:

# %%
A3 = np.array([[1, 0, 1], [0, 1, 1]])
nucleo = null_space(A3)[:, 0]
print("rank of A:", np.linalg.matrix_rank(A3))
print("direction of the kernel:", np.round(nucleo / nucleo[2], 3), " (A→B, B→C, A→C)")
f1, f2 = np.array([100, 100, 0]), np.array([0, 0, 100])
print("short trips    f =", f1, "→ counts", A3 @ f1)
print("one long trip  f =", f2, "→ counts", A3 @ f2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
zonas = {"A": 0, "B": 1, "C": 2}
for ax, f, tit in ((axes[0], f1, "100 from A to B and 100 from B to C"), (axes[1], f2, "100 from A to C")):
    ax.plot([0, 2], [0, 0], color=viz.INK2, lw=6, solid_capstyle="round", alpha=0.25)
    for z, x in zonas.items():
        ax.scatter(x, 0, s=200, color=viz.SURFACE, edgecolors=viz.INK, zorder=3)
        ax.text(x, 0, z, ha="center", va="center", fontsize=9, zorder=4)
    for (o, d), fl in zip([("A", "B"), ("B", "C"), ("A", "C")], f):
        if fl > 0:
            x0, x1 = zonas[o], zonas[d]
            ax.add_patch(Arc(((x0 + x1) / 2, 0), x1 - x0, 0.8 * (x1 - x0), theta1=0, theta2=180, color=viz.SERIES[0],
                             lw=fl / 25))
    ax.text(0.5, -0.32, "counts 100", ha="center", fontsize=8, color=viz.SERIES[1])
    ax.text(1.5, -0.32, "counts 100", ha="center", fontsize=8, color=viz.SERIES[1])
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(-0.5, 1.0)
    ax.axis("off")
    ax.set_title(tit, loc="left", fontsize=10)
viz.suptitulo(fig, "Two ways to explain the same counts", y=1.05)
CS.guardar(fig, "ch7-blackboard")
plt.show()

# %% [markdown]
# Adding one long trip A→C and removing one short trip A→B and another B→C changes **no** count at all: the car that goes from A to
# C is counted on both links, just like the two that each made half the way. That is the direction of the kernel, $(-1, -1, +1)$.
# **The counts of a linear corridor cannot tell one long trip from two short ones.**
#
# In general, with $n + 1$ zones in a row and $n$ links there are $n(n+1)/2$ possible trips and at most $n$ independent counts:
# $n(n-1)/2$ directions are left that the counts do not see. With 36 zones, 595.

# %% [markdown]
# ## 3. The real corridor
#
# `D12_I405_S`, the I-405 southbound in Orange County, is the smallest corridor: 36 zones, 630 possible trips (one per pair of
# zones) and 35 links with a published count for the afternoon rush hour of `train`.

# %%
P = "D12_I405_S"
path_ids, link_ids, A, paths = load_operator(datos.REL / "corridors" / P / "network")
conteos = released_counts(datos.REL, P, "train")
prior = released_prior(datos.REL, P, "train")
li = {l: i for i, l in enumerate(link_ids)}
medidos = [l for l in conteos.link_id if l in li]
Am = A[[li[l] for l in medidos]]
c = conteos.set_index("link_id").reindex(medidos)["count"].to_numpy()
f0 = prior.set_index("path_id").reindex(path_ids).path_flow.to_numpy()
largo = datos.network(P)["fd"].set_index("link_id").length_km
km = np.array([sum(largo.get(l, 0.0) for l in s.split(";")) for s in paths.link_seq])  # length of each trip
orden = datos.link_order(P)
mp = orden.set_index("link_id").milepost.reindex(medidos).to_numpy()
print(f"count matrix: {Am.shape[0]} links × {Am.shape[1]} trips; rank {np.linalg.matrix_rank(Am)}; "
      f"dimension of the kernel {Am.shape[1] - np.linalg.matrix_rank(Am)}")
print(f"the longest trip is {km.max():.1f} km; the corridor, {largo.reindex(orden.link_id).sum():.1f} km")

# %%
fig, ax = plt.subplots(figsize=(11, 3.2))
oo = np.argsort(mp)
recorrido = paths.link_seq.str.split(";").iloc[int(np.argmax(km))]      # the trip from end to end
filas_A = np.argsort([recorrido.index(l) if l in recorrido else 10**6 for l in medidos])
pp = np.lexsort((paths.destination_zone.str.slice(1).astype(int), paths.origin_zone.str.slice(1).astype(int)))
ax.imshow(Am[filas_A][:, pp], aspect="auto", cmap=plt.matplotlib.colors.ListedColormap([viz.SURFACE, viz.SERIES[0]]),
          interpolation="nearest")
ax.set_xlabel("the 630 possible trips, sorted by origin and destination")
ax.set_ylabel("35 links with a count,\nin the order of the road")
ax.grid(False)
ax.set_title("The matrix A of D12_I405_S: blue = the trip passes through that link", loc="left", fontsize=10)
CS.guardar(fig, "ch7-matrix")
plt.show()

# %% [markdown]
# A **wide** matrix: 35 rows and 630 columns. Each block is an origin, and inside it each column is a destination further away: the
# trip passes through the links from that origin to its destination, and that is why each block is a staircase. There are 595
# combinations of trips that the counts do not see. Information from outside is needed.
#
# ## 4. The prior and the competition's ODME
#
# The competition publishes a **weak prior** (`synthetic_weak_prior.csv`): an approximate trip matrix, from an outside source. On its
# own it does not match the counts:

# %%
def s_link(f):
    """S_link of the competition: 1 − Σ|A·f − c| / Σ c, on the links with a count."""
    return 1 - np.abs(Am @ f - c).sum() / c.sum()


print(f"prior as it is: S_link = {s_link(f0):.3f}; load / count (median) = {np.median(Am @ f0 / c):.2f}")

# %% [markdown]
# Loaded onto the network, the prior gives in this corridor 80% of what the detectors count (in other corridors, from 1.6 to 2.5
# times as much). The competition's ODME (`build_task4_odme_artifacts.py`) looks for the trips that **match the counts without going
# too far from the prior**:
#
# $$\min_{\mathbf{f} \ge 0}\ \lVert A\mathbf{f} - \mathbf{c} \rVert^2 + \lambda\,\lVert \mathbf{f} - \mathbf{f}_0 \rVert^2,
#   \qquad \lambda = 0.05.$$
#
# It is a least-squares problem with a **penalty** that gives it a single solution: among all the solutions that match the counts
# (there are infinitely many), it picks the one closest to the prior. In the language of linear algebra, the prior decides the
# component of $\mathbf{f}$ in the kernel of $A$, which the counts cannot fix. It is solved by stacking the two conditions into a
# taller system and using non-negative least squares (`scipy.optimize.nnls`).

# %%
f_odme = solve(Am, c, f0)
print(f"λ = {REG_LAMBDA}; ODME: S_link = {s_link(f_odme):.4f}; trips it changes from the prior: "
      f"{np.abs(f_odme - f0).sum() / f0.sum():.0%} of the total")

# %% [markdown]
# ## 5. The wall: three solutions that match the counts
#
# The lab suspected that the prior had **too many long trips** (H5): even rescaled, it overloaded the middle of the corridor, where
# all the long trips pass. To test it, the prior is bent towards shorter or longer trips, $f_{0,j}\,e^{-\beta\,(\ell_j - \bar\ell)}$
# (with $\ell_j$ the length of trip $j$ in km), rescaled so that its total load matches the counts, and the same ODME is solved.

# %%
sol = {}
for beta, nombre in ((0.1, "short-trip prior (β = +0.1/km)"), (None, "published prior"),
                     (-0.1, "long-trip prior (β = −0.1/km)")):
    if beta is None:
        base = f0
    else:
        base = f0 * np.exp(-beta * (km - km.mean()))
        base *= c.sum() / (Am @ base).sum()
    sol[nombre] = solve(Am, c, base)
tabla = pd.DataFrame({n: {"S_link": s_link(f), "trips (cars)": f.sum(), "mean trip length (km)": (f * km).sum() / f.sum(),
                          "trips longer than 15 km": f[km > 15].sum() / f.sum()} for n, f in sol.items()}).T
tabla.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ax = axes[0]
ax.scatter(mp, c, color=viz.INK, s=14, zorder=4, label="published counts")
for j, (n, f) in enumerate(sol.items()):
    ax.plot(mp[oo], (Am @ f)[oo], color=viz.SERIES[[0, 6, 1][j]], lw=1.4, label=n)
ax.plot(mp[oo], (Am @ f0)[oo], color=viz.INK2, lw=1, ls=":", label="the published prior, not adjusted")
ax.set_xlabel("kilometre of D12_I405_S")
ax.set_ylabel("cars in the rush hour")
ax.legend(fontsize=7)
ax.set_title("The three solutions match the counts", loc="left", fontsize=10)
ax = axes[1]
bins = np.arange(0, km.max() + 2, 2)
for j, (n, f) in enumerate(sol.items()):
    ax.hist(km, bins=bins, weights=f, histtype="step", lw=2, color=viz.SERIES[[0, 6, 1][j]], label=n)
ax.set_xlabel("trip length (km)")
ax.set_ylabel("cars")
ax.set_yscale("log")
ax.legend(fontsize=7)
ax.set_title("…and they tell different stories", loc="left", fontsize=10)
CS.guardar(fig, "ch7-wall")
plt.show()

# %% [markdown]
# **Reading.**
#
# - The three solutions reproduce the counts almost exactly (`S_link` above 0.999): on the left, their three lines cover each other
#   over the dots.
# - But they tell very different stories: the mean trip goes from 2.7 to 6.9 km depending on the prior you start from, the trips
#   longer than 15 km go from 6 to 21%, and even the number of trips changes (from 72 thousand to 28 thousand cars): a long trip is
#   counted on many links, and many short ones, on few each. **The counts cannot decide which is the right one.** The prior does.
# - It is what the lab found when testing H5 (discarded in the pilot): fitting the shape of the prior against the counts, the fit
#   always "preferred" the edge of the grid, because a few end-to-end trips explain almost uniform counts just as well as many short
#   trips. The optimum found with a narrow grid was a mirage.
#
# ## 6. What the competition measures, and what the lab learned
#
# The Task 4 score is $S_{ODME} = 0.45\,S_{od} + 0.25\,S_{link} + 0.15\,S_{dev} + 0.15\,S_{attr}$. Only $S_{link}$, the fit to the
# counts, can be measured with the published data; the other three parts compare with the true trips, which are not published for any
# month. The part with the most weight, $S_{od}$, measures precisely what the counts do not see.
#
# The lab trained nothing for this task: what is missing is not in the data. It kept the official ODME towards the prior of the month
# itself, which scores **0.994** on the public leaderboard. The published prior is good; moving the split without a way to measure it
# would have been betting blind.
#
# This is the **wall of identifiability**: it is not that precision is missing or that the model is bad, it is that **the data do not
# contain the answer**. No model, physical or trained, can get out of 35 counts what 595 directions of the kernel leave free. Only
# information of another kind can: travel surveys, number plates read at two points, GPS traces, or a reasonable prior.
#
# ## Summary
#
# - The counts of the links are the incidence matrix times the trips: $\mathbf{c} = A\mathbf{f}$. It is the conservation of cars,
#   counted by paths.
# - On a linear corridor, $A$ is wide and has a huge kernel: one long trip and two short ones give the same counts.
# - The competition's ODME picks, among the infinitely many solutions, the one closest to the prior. It is the prior, not the
#   counts, that decides how long the trips are.
#
# ## To think about
#
# 1. In the three-zone example, what extra count (from where, and of what kind) would be enough to make the solution unique? Hint: an
#    off-ramp at B.
# 2. If instead of a linear corridor the network were a grid of streets, with several paths between each pair of zones, would the
#    kernel of $A$ be larger or smaller? Would the counts help to decide which way people go?
