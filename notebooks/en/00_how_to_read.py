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
# # Traffic with data · 0. How to read this series
#
# A motorway is a physical system that can be measured: millions of cars that neither appear nor vanish, that brake when
# the road fills up, and that form queues which travel backwards like a wave. This series tells that phenomenon with the
# data and the results of a real lab: the one set up for the Kaggle competition
# **2026 IEEE Big Data – Traffic Flow Bench**.
#
# ## The question
#
# **How well can we know what is happening on a motorway where we are not looking?** There are three places where we are
# not looking, and each one is a task of the competition:
#
# | Where we are not looking | On the road | Kaggle task | Weight |
# |---|---|---|---:|
# | The hidden present | a detector did not send its reading, or Kaggle erased it on purpose | 1 (and 3, which judges it with physics) | 0.35 + 0.15 |
# | The future | which links will be jammed 30 minutes from now | 2 | 0.30 |
# | The trips | where the cars come from and where they are going | 4 | 0.20 |
#
# ## Who it is for
#
# For students starting a degree in physics, computer science or mathematics. All you need is:
#
# - **first-year calculus**: derivatives and the idea of a partial derivative (chapter 3 explains it with a box of cars);
# - **basic linear algebra**: matrices, rank, and systems with more unknowns than equations (chapter 7);
# - **reading Python** with `numpy`, `pandas` and `matplotlib`. You don't need to write it to follow the story.
#
# ## How each chapter is built
#
# 1. **The road**: what happens on the motorway, in words.
# 2. **The equation**: the physics that describes it, explained at first-year level and cited with its paper and page (the
#    list is in [REFERENCES.md](../../REFERENCES.md)).
# 3. **What is measured against the models**: what the detectors read, what the physical model gives and what a trained
#    model (a LightGBM) gives, with their deviations. Every number is tied to a sentence about traffic.
# 4. **To think about**: a couple of questions to keep the idea.
#
# This series **is not the scientific record** of the lab. That record, which is not public, has one entry per hypothesis,
# with its rejection criterion written before measuring, and its verdict. Here we tell what was learned, in teaching
# order, and redo on a small scale the calculations that fit in a few minutes. When a number comes from the record and is
# not recomputed, the text says which hypothesis it comes from, with its code: `H17`, `E6`, `D31`.

# %% [markdown]
# ## The map of the series
#
# | | Chapter | The idea in one sentence |
# |---|---|---|
# | 1 | [The road and its data](01_road_and_data.ipynb) | A detector every few hundred metres sums up, every 5 minutes, how many cars passed and how fast; a queue looks like a dark triangle on the space-time map. |
# | 2 | [The fundamental diagram](02_fundamental_diagram.ipynb) | Each density has its flow: a triangle with three numbers (free speed, capacity and backward wave), and the data follow it almost exactly. |
# | 3 | [Conservation and waves](03_conservation_and_waves.ipynb) | Counting cars in a box gives the continuity equation; with the triangle come the waves, the shocks and the cell model, where you can watch a queue being born, growing and dissolving. |
# | 4 | [The twin](04_the_twin.ipynb) | The cell model calibrated on the real corridor: it moves the body of a queue and its head well, and fails at the tail, which depends on what arrives. |
# | 5 | [Filling in what was erased](05_filling_the_gaps.ipynb) | Statistics win at guessing an erased reading; physics adds the moment when the front of a queue crosses the detector. |
# | 6 | [Predicting the queue](06_predicting_the_queue.ipynb) | A queue in progress can be predicted well; where a new one is born depends on the demand that will arrive, which nobody sees. |
# | 7 | [The trips](07_trips.ipynb) | On a linear motorway, the counts cannot tell one long trip from two short ones: it is a system with more unknowns than equations. |
# | 8 | [Where physics ends](08_where_physics_ends.ipynb) | Physics explains where and how; three walls that are not about physics (information, noise and identifiability) set the ceiling. |
# | 9 | [The best of both worlds](09_two_worlds.ipynb) | A network that knows no physics finds speed levels that the triangle explains as bottlenecks; physics brings what doesn't change and data bring what can't be seen. And the ending: 117th of 802, and what was missing. |
#
# The thread: first the data (1), then the road's equation of state (2) and its dynamics (3); with those we build a twin of
# the real corridor (4), take on the three tasks (5, 6 and 7), see what physics explains and what it doesn't (8), and close
# with what came from looking at the data without physics and what comes from joining the two worlds (9).

# %% [markdown]
# ## Notation
#
# The whole series uses the same symbols:
#
# | Symbol | What it is | Unit | Typical value in these data |
# |---|---|---|---|
# | $k$ | density: cars per kilometre of road | veh/km | 0–100 per lane |
# | $q$ | flow: cars passing a point per hour | veh/h | up to ~2,100 per lane |
# | $v$ | mean speed of the cars | km/h | 0–128 |
# | $L$ | length of a link | km | 0.01–7.8 (median 0.23) |
# | $N = k\,L$ | cars inside a link | veh | |
# | $v_f$ | free speed: that of an almost empty road | km/h | 105–128 |
# | $C$ | capacity: the maximum flow | veh/h | ~2,100 per lane |
# | $k_c$ | critical density: the one at capacity | veh/km | ~18 per lane |
# | $k_{jam}$ | jam density: cars at a standstill, bumper to bumper | veh/km | 100 per lane |
# | $w$ | speed of the congested wave (backwards) | km/h | ~25.6 |
#
# **Direction**: traffic moves towards increasing kilometre (*milepost*) in all 10 corridors. "Upstream" is where the cars
# come from (lower kilometres); "downstream" is where they are going.

# %% [markdown]
# ## How to run it
#
# The notebooks already include their outputs: you can read them without running anything.
#
# To run them you need the competition's data (12 GB), which are not in this repository. The [README](../../README.md)
# says where to download them and where to put them. Then:
#
# ```bash
# uv run jupyter lab
# ```
#
# Each notebook runs from start to finish in a few minutes, with at most 4 threads. The figures are saved in `figures/en/`.
# The code they share is in `src/`: the blackboard simulation of chapter 3 is in `curso_sim.py`, and the twin of the real
# corridor is in `gemelo.py`, `gemelo_t1.py` and `gemelo_t2.py`. The names in the code are in Spanish; the README has a
# glossary.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # at most 4 threads

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("en")
pd.set_option("display.width", 160)

# %% [markdown]
# ## The ten corridors
#
# They are 5 California motorways in both directions: the I-10, the I-210 and the I-405 in Los Angeles (district 7), and
# the I-5 and the I-405 in Orange County (district 12). The traffic is **simulated**, with a model calibrated with real
# detectors of those same motorways. Each corridor is cut into *links*, each with one detector, and each link comes with its
# physical parameters in `fd_parameters.csv`.
#
# When these notebooks say a “real” corridor, bottleneck or queue, they mean the ones in these data, as opposed to the ones on
# the blackboard of chapter 3. They are not observations of a road.

# %%
filas = []
for p in datos.PANELS:
    o = datos.link_order(p)
    fd = datos.network(p)["fd"].set_index("link_id").reindex(o.link_id)
    cap = fd.capacity_vph.to_numpy()
    filas.append({"corridor": p, "links": len(o), "km": fd.length_km.sum(), "median link (m)": 1000 * fd.length_km.median(),
                  "lanes": f"{fd.lanes.min():.0f}–{fd.lanes.max():.0f}",
                  "capacity drops": int(np.sum(cap[1:] < 0.97 * cap[:-1]))})
tabla = pd.DataFrame(filas).set_index("corridor")
print(f"In total: {tabla.links.sum():,} links and {tabla.km.sum():.0f} km of motorway.")
tabla.round(1)

# %% [markdown]
# In numbers: 1,583 links over some 535 km of motorway, plus 972 on- and off-ramps. The links are very uneven (from 10 m to
# 7.8 km), because each one goes from one detector to the next. The last column counts the places where the published
# capacity **drops** by more than 3% from one link to the next: a lane that ends or a merge. That is where, as chapter 4
# will show, almost all the queues are born.

# %%
fig, ax = plt.subplots(figsize=(11, 5.2))
for fila, p in enumerate(datos.PANELS[::-1]):
    o = datos.link_order(p)
    fd = datos.network(p)["fd"].set_index("link_id").reindex(o.link_id)
    mp, L, lanes, cap = o.milepost.to_numpy(), fd.length_km.to_numpy(), fd.lanes.to_numpy(), fd.capacity_vph.to_numpy()
    for i in range(len(mp)):
        h = 0.12 * lanes[i]
        ax.add_patch(Rectangle((mp[i], fila - h / 2), L[i], h, facecolor=viz.BLUE_RAMP[min(int(lanes[i]) + 1, 10)],
                               edgecolor=viz.SURFACE, linewidth=0.3))
    caidas = np.flatnonzero(cap[1:] < 0.97 * cap[:-1]) + 1
    ax.scatter(mp[caidas], np.full(len(caidas), fila + 0.5), marker="v", s=10, color=viz.SERIES[1], linewidths=0)
ax.set_yticks(range(len(datos.PANELS)), datos.PANELS[::-1])
ax.set_xlim(0, 82)
ax.set_ylim(-0.7, len(datos.PANELS) - 0.2)
ax.set_xlabel("kilometre (milepost); traffic moves to the right")
ax.grid(axis="y", visible=False)
ax.set_title("The ten corridors: the height of each link is its number of lanes; ▼ = capacity drops", loc="left")
viz.nota(fig, "Source: fd_parameters.csv of each corridor. Taller and darker = more lanes (1 to 8).")
CS.guardar(fig, "ch0-corridors")
plt.show()

# %% [markdown]
# **Reading.** Each bar is a motorway 32 to 81 km long seen from above. Where the bar narrows, the motorway loses lanes; the
# orange triangles mark where the published capacity drops. A motorway is not a uniform pipe: it is a sequence of wider and
# narrower links, and the narrow ones are the candidates for bottlenecks.
#
# ## To think about
#
# 1. If a detector loses 1 in every 4 readings, which would you prefer to guess the missing one: the reading of the same
#    detector 5 minutes earlier, or that of another detector 2 km further on at that same moment? Does it depend on whether
#    there is a queue? (Chapter 5 answers with data.)
# 2. Why do you think the links of a corridor are so uneven, from 10 metres to almost 8 kilometres?
