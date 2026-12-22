"""The twin in Task 1: a forward filter with what is visible (the backward smoothing is `gemelo.suavizar`).

On the road: the twin runs through each whole day and, at the start of every 5-minute reading, corrects itself with
everything that is visible (direct insertion). Where a reading is erased, it deduces it from the neighbours and from how
waves travel.
"""
import numpy as np

import cuellos as CU
import datos
import gemelo as G

DT_S, DELTA = 6.0, 0.044


def filtro(p, c, dias, desc_link, dt_s=DT_S):
    """The calibrated twin running through each whole day from 00:00 (free flow), corrected at the start of each reading
    with what is visible: cells with a visible, reliable link take the observed density.

    `desc_link`: {link of the cube: discharge of the bottleneck}. Returns speed and flow (days, links, 288) in the order
    of the cube; NaN on the edge links (first, last and those with `w > v_f`).
    """
    L = len(c["links"])
    o = np.arange(L) if c["sentido"] > 0 else np.arange(L)[::-1]
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    lon, vf, cap, kj, kc = (fd[x].to_numpy(float)[o] for x in
                            ["length_km", "free_speed_kmh", "capacity_vph", "k_jam", "critical_density"])
    bordes = sorted({0, L - 1} | set(np.flatnonzero(cap / (kj - kc) > vf).tolist()))
    vis = (c["avail"] & c["elig"])[dias]
    Kl = np.where(vis, c["q"][dias] / np.maximum(c["v"][dias], 1.0), np.nan)[:, o]
    nd = len(dias)
    Vg = np.full((nd, L, 288), np.nan, np.float32)
    Qg = np.full((nd, L, 288), np.nan, np.float32)
    for b0, b1 in zip(bordes[:-1], bordes[1:]):
        h = np.arange(b0 + 1, b1)
        if len(h) == 0:
            continue
        cortes = [k_ for k_, ps in enumerate(h[:-1]) if int(o[ps]) in desc_link]
        cel = G.celdas(lon[h], vf[h], cap[h], kj[h], kc[h], cortes=cortes, dt_s=dt_s)
        desc = np.full(cel["nc"], np.inf)
        for k_, ps in enumerate(h):
            v_ = desc_link.get(int(o[ps]))
            if v_ is not None:
                ci = cel["mapa"][k_][-1][0]  # last cell of the head link
                desc[ci] = min(desc[ci], v_)
        kb = []
        for b in (b0, b1):
            x = np.stack([G.rellenar(Kl[d, b]) for d in range(nd)])
            kb.append(np.where(np.isfinite(x), x, 0.3 * kc[b]))  # a day without any reading of the edge: free flow
        k_obs = G.obs_a_celdas(cel, Kl[:, h, :])
        k0 = np.tile(0.3 * cel["kc"], (nd, 1))
        K, Q = G.simular_anclado(cel, kb[0], cap[b0], vf[b0], kb[1], cap[b1], cap[b1] / (kj[b1] - kc[b1]), kj[b1], k0,
                                 delta=DELTA, k_obs=k_obs, desc=desc, dt_s=dt_s)
        Kt, Qt = G.a_tramos(cel, K, Q)
        Vg[:, o[h]] = Qt / np.maximum(Kt, 1e-6)
        Qg[:, o[h]] = Qt
    return Vg, Qg


def descargas(p, c, dias_cal):
    """{link of the cube: discharge with a queue} of the usual bottlenecks, measured on the days `dias_cal` (mask)."""
    cu = CU.cuellos(p, c, dias_cal)
    hab = cu[cu.habitual]
    return dict(zip(hab.i.astype(int), hab.descarga))
