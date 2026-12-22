"""Access to the competition's data package, shared by all the notebooks.

The data are not in this repository (see README.md). By default they are read from `data/kaggle_public/`;
set the environment variable `TFB_DATA` to read them from somewhere else.

Names in this package are in Spanish; README.md has a glossary. A "cubo" (cube) is an array (day, link, 5-minute step).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
REL = Path(os.environ.get("TFB_DATA", ROOT / "data" / "kaggle_public"))
if not (REL / "config" / "corridors.json").exists():
    raise FileNotFoundError("Competition data not found. Download them from Kaggle into data/kaggle_public/ "
                            "or set TFB_DATA (see README.md).")
PANELS = [p["corridor_id"] for p in json.loads((REL / "config" / "corridors.json").read_text())["panels"]]
STEPS_PER_DAY = 288
QUEUE_RATIO = 0.6  # queue: v <= 0.6·v_f (v_f from fd_parameters.csv)


def load(path, columns, filt=None):
    """Read a hive-partitioned parquet dataset, with strings as categories."""
    dset = ds.dataset(path, format="parquet", partitioning="hive")
    return dset.to_table(columns=columns, filter=filt).to_pandas(strings_to_categorical=True)


def by_code(cat_series, mapping, default=np.nan):
    """Map a categorical column with a dict/Series without turning it into str."""
    cats = pd.Series(cat_series.cat.categories)
    vals = cats.map(mapping).fillna(default).to_numpy(dtype=float)
    codes = cat_series.cat.codes.to_numpy()
    return np.where(codes >= 0, vals[codes], default)


def network(panel):
    """Network files of a corridor. For physics, use `fd`; `links` comes from OpenStreetMap."""
    N = REL / "corridors" / panel / "network"
    return {
        "fd": pd.read_csv(N / "fd_parameters.csv"),
        "links": pd.read_csv(N / "links.csv"),
        "topo": pd.read_csv(N / "lwr_mainline_topology.csv"),
        "ramps": pd.read_csv(N / "ramp_attachment_map.csv"),
    }


def mainline(panel, split="train", masked=False, columns=None, filt=None):
    """Mainline states of a corridor and split. `train` also has an unmasked version."""
    layer = "mainline_states_masked" if masked or split != "train" else "mainline_states"
    return load(REL / "corridors" / panel / split / layer, columns, filt)


def link_order(panel):
    """Order of the links along the road: milepost, ties broken by link_id."""
    first = sorted((REL / "corridors" / panel / "train" / "mainline_states").rglob("*.parquet"))[0]
    o = (pd.read_parquet(first, columns=["link_id", "milepost"]).drop_duplicates("link_id")
         .assign(link_id=lambda d: d.link_id.astype(str))
         .sort_values(["milepost", "link_id"]).reset_index(drop=True))
    o["rank"] = np.arange(len(o))
    return o


def cube_index(df, rank):
    """Day, link and step indices of each row of a table of states."""
    days = sorted(df.date.cat.categories)
    di = by_code(df.date, {d: i for i, d in enumerate(days)}).astype(int)
    li = by_code(df.link_id, rank).astype(int)
    ts = pd.Series(df.timestamp.cat.categories)
    step = ts.str.slice(11, 13).astype(int) * 12 + ts.str.slice(14, 16).astype(int) // 5
    ti = by_code(df.timestamp, dict(zip(ts, step))).astype(int)
    return days, di, li, ti


def cubo_train(panel):
    """`train` of a corridor as cubes (day, link, 5-minute step); links in milepost order.

    - `v`, `q`: the unmasked truth (NaN where there is no value); `elig`: reliable reading.
    - `avail`: a value is published in the masked layer (what a model may use).
    - `target`: Task 1 target (rows of the `train` template).
    - `regime` and `dow` per day; `lanes`, `vf`, `length` (from fd_parameters.csv) and `mp` per link.
    """
    order = link_order(panel)
    rank = dict(zip(order.link_id, order["rank"]))
    fd = network(panel)["fd"].set_index("link_id").reindex(order.link_id)
    out = {}
    tr = mainline(panel, columns=["date", "timestamp", "link_id", "speed_kmh", "flow_vph", "is_score_eligible"])
    days, di, li, ti = cube_index(tr, rank)
    shape = (len(days), len(order), STEPS_PER_DAY)
    for name, col in (("v", "speed_kmh"), ("q", "flow_vph")):
        out[name] = np.full(shape, np.nan, np.float32)
        out[name][di, li, ti] = tr[col].to_numpy()
    out["elig"] = np.zeros(shape, bool)
    out["elig"][di, li, ti] = tr.is_score_eligible.to_numpy() == 1
    del tr
    mk = mainline(panel, masked=True, columns=["date", "timestamp", "link_id", "speed_kmh", "mask_regime"])
    days_m, di, li, ti = cube_index(mk, rank)
    assert days_m == days
    out["avail"] = np.zeros(shape, bool)
    out["avail"][di, li, ti] = mk.speed_kmh.notna().to_numpy()
    regime = mk.groupby("date", observed=True).mask_regime.first().astype(str).reindex(days).to_numpy()
    del mk
    tp = pd.read_csv(REL / "task1" / panel / "train" / "sample_submission_state.csv",
                     usecols=["timestamp", "link_id"], dtype="category")
    tp["date"] = tp.timestamp.astype(str).str.slice(0, 10).astype("category")
    _, di, li, ti = cube_index(tp, rank)
    out["target"] = np.zeros(shape, bool)
    out["target"][di, li, ti] = True
    out.update(days=np.array(days), regime=regime, dow=pd.to_datetime(pd.Series(days)).dt.dayofweek.to_numpy(),
               lanes=fd.lanes.to_numpy(), vf=fd.free_speed_kmh.to_numpy(), length=fd.length_km.to_numpy(),
               mp=order.milepost.to_numpy(), links=order.link_id.to_numpy())
    return out


def cubo_split(panel, split):
    """Masked layer of a split as cubes (day, link, step), with the same keys as `cubo_train`.

    - `v`, `q`: what is published (NaN where it is erased or missing); `avail`: a value is published.
    - `target`: Task 1 target (rows of the split's template).
    - `elig`: the `is_score_eligible` flag of the masked layer.
    """
    order = link_order(panel)
    rank = dict(zip(order.link_id, order["rank"]))
    fd = network(panel)["fd"].set_index("link_id").reindex(order.link_id)
    mk = mainline(panel, split=split, masked=True,
                  columns=["date", "timestamp", "link_id", "speed_kmh", "flow_vph", "mask_regime",
                           "is_score_eligible"])
    assert set(mk.link_id.cat.categories) <= set(rank), f"{panel} {split}: links missing from the train order"
    days, di, li, ti = cube_index(mk, rank)
    shape = (len(days), len(order), STEPS_PER_DAY)
    out = {}
    for name, col in (("v", "speed_kmh"), ("q", "flow_vph")):
        out[name] = np.full(shape, np.nan, np.float32)
        out[name][di, li, ti] = mk[col].to_numpy()
    out["avail"] = np.zeros(shape, bool)
    out["avail"][di, li, ti] = mk.speed_kmh.notna().to_numpy()
    out["elig"] = np.zeros(shape, bool)
    out["elig"][di, li, ti] = mk.is_score_eligible.to_numpy() == 1
    regime = mk.groupby("date", observed=True).mask_regime.first().astype(str).reindex(days).to_numpy()
    del mk
    tp = pd.read_csv(REL / "task1" / panel / split / "sample_submission_state.csv",
                     usecols=["timestamp", "link_id"], dtype="category")
    tp["date"] = tp.timestamp.astype(str).str.slice(0, 10).astype("category")
    assert set(tp.date.cat.categories) <= set(days), f"{panel} {split}: the template has days without data"
    _, _, li, ti = cube_index(tp, rank)
    di = by_code(tp.date, {d: i for i, d in enumerate(days)}).astype(int)  # days of the layer, not of the template
    out["target"] = np.zeros(shape, bool)
    out["target"][di, li, ti] = True
    out.update(days=np.array(days), regime=regime, dow=pd.to_datetime(pd.Series(days)).dt.dayofweek.to_numpy(),
               lanes=fd.lanes.to_numpy(), vf=fd.free_speed_kmh.to_numpy(), length=fd.length_km.to_numpy(),
               mp=order.milepost.to_numpy(), links=order.link_id.to_numpy())
    return out


def sentido(panel):
    """+1: in the data, traffic moves towards increasing milepost in all 10 corridors.

    Measured: in free flow, changes in flow travel towards increasing milepost, and queues keep their head still at the
    end with the higher milepost and grow towards lower ones. The published topology (`incoming_link_ids`) says the
    opposite for the S and W corridors, but the simulator that generated the data does not follow it.
    """
    if panel not in PANELS:
        raise ValueError(panel)
    return 1
