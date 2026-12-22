"""Synthetic onset and ongoing windows for Task 2, made from `train` with the official selection rule.

The 40 official onset windows of `train` all fall in June 2030: they are few and have almost no history before them. Here
all the windows allowed by the rule in `config/synthetic_release_v1.json` are made:

- origin T with a history coverage ≥ 70% (eligible cells of T−60…T−5);
- no queue in T−60…T and a queue in T+5…T+30 (queue: v ≤ 0.6·v_f in an eligible cell);
- the first origin of each run of possible origins: that way the first queue falls at T+30, as in the official ones;
- at least 360 min between windows of the same corridor and day.
"""
import numpy as np
import pandas as pd

import datos

HIST, HOR, ESPACIO = 12, 6, 72  # 5-min steps: history, horizon and minimum spacing (360 min)


def cubo_colas(panel):
    """`train` cube with the queue label and the direction of traffic."""
    c = datos.cubo_train(panel)
    c["Q"] = c["elig"] & (c["v"] <= datos.QUEUE_RATIO * c["vf"][None, :, None])
    c["sentido"] = datos.sentido(panel)
    c["dates"] = pd.to_datetime(pd.Series(c["days"])).to_numpy()
    return c


def onset_sinteticas(c):
    """Onset origins (day, step T) that meet the official rule, the first of each run."""
    Q, E = c["Q"], c["elig"]
    nd, _, nt = Q.shape
    activo = Q.any(axis=1)  # (day, step): some cell is queued
    cob = E.mean(axis=1)    # coverage per step
    filas = []
    for d in range(nd):
        cand = np.zeros(nt, bool)
        for t in range(HIST, nt - HOR):
            cand[t] = (cob[d, t - HIST:t].mean() >= 0.7 and not activo[d, t - HIST:t + 1].any()
                       and activo[d, t + 1:t + HOR + 1].any())
        elegidos = []
        for t in np.flatnonzero(cand & ~np.r_[False, cand[:-1]]):
            if all(abs(t - u) >= ESPACIO for u in elegidos):
                elegidos.append(int(t))
        filas += [(d, t) for t in elegidos]
    w = pd.DataFrame(filas, columns=["d", "t"])
    w["date"] = c["days"][w.d]
    w["mes"] = w.date.astype(str).str.slice(0, 7)
    w["primera_cola"] = [int(np.flatnonzero(c["Q"][d, :, t + 1:t + HOR + 1].any(axis=0))[0]) + 1
                         for d, t in zip(w.d, w.t)]
    return w


def ongoing_sinteticas(c, panel, semilla=20261020, cob_rel=None):
    """Ongoing origins (day, step T) under the official rule, drawn at random among the possible ones.

    Possible: history coverage ≥ 70%, a queue at T−5 (the last reading of the history), a queue in the horizon, and
    persistence from T−5 with IoU ≤ 0.9 (`maximum_persistence_iou`). They are drawn with 360 min between them. (The
    organizers' selector takes the first one of the day instead.)
    With `cob_rel`, the minimum coverage is that fraction of the day's maximum.
    """
    Q, E = c["Q"], c["elig"]
    nd, _, nt = Q.shape
    activo, cob = Q.any(axis=1), E.mean(axis=1)
    rng = np.random.default_rng([semilla, sum(map(ord, panel))])
    filas = []
    for d in range(nd):
        cand = []
        cmin = 0.7 if cob_rel is None else cob_rel * cob[d].max()
        for t in range(HIST, nt - HOR):
            if cob[d, t - HIST:t].mean() < cmin or not activo[d, t - 1] or not activo[d, t + 1:t + HOR + 1].any():
                continue
            Y, Eh = Q[d, :, t + 1:t + HOR + 1], E[d, :, t + 1:t + HOR + 1]
            P = np.repeat(Q[d, :, t - 1][:, None], HOR, axis=1) & Eh
            u = (P | Y).sum()
            if (1.0 if u == 0 else (P & Y).sum() / u) <= 0.9:
                cand.append(t)
        elegidos = []
        for t in rng.permutation(cand):
            if all(abs(int(t) - u) >= ESPACIO for u in elegidos):
                elegidos.append(int(t))
        filas += [(d, t) for t in sorted(elegidos)]
    w = pd.DataFrame(filas, columns=["d", "t"])
    w["date"] = c["days"][w.d]
    w["mes"] = w.date.astype(str).str.slice(0, 7)
    return w


def iou_horizonte(c, d, t, P):
    """IoU of a prediction (link, 6 steps) on the eligible cells of the horizon."""
    Y, Eh = c["Q"][d, :, t + 1:t + HOR + 1], c["elig"][d, :, t + 1:t + HOR + 1]
    P = P & Eh
    u = (P | Y).sum()
    return 1.0 if u == 0 else (P & Y).sum() / u


def p_hist(c, d, paso):
    """Probability of a queue per link at that step and day of the week, using only days before d."""
    m = (c["dow"] == c["dow"][d]) & (c["dates"] < c["dates"][d])
    q, e = c["Q"][m, :, paso].sum(0), c["elig"][m, :, paso].sum(0)
    return np.where(e > 0, q / np.maximum(e, 1), 0.0)


def iou_t30(c, d, t, marcados):
    """IoU of the window when only T+30 is marked, on `marcados`, over the eligible cells of the horizon."""
    E = c["elig"][d, :, t + 1:t + HOR + 1]
    Y = c["Q"][d, :, t + 1:t + HOR + 1]
    P = np.zeros_like(Y)
    P[marcados, HOR - 1] = True
    P &= E
    u = (P | Y).sum()
    return 1.0 if u == 0 else (P & Y).sum() / u
