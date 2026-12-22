"""The twin in Task 2: a 30-minute forecast from the state at T, with what is visible up to T.

On the road: in each window, the calibrated twin starts with the density of each link at T (the last reliable reading up
to T), with the edges frozen at their last value, the calibrated bottlenecks and without the published ramps. It runs for
30 minutes and says what speed each link will have at T+5…T+30. It uses nothing after T.
"""
import numpy as np

import datos
import gemelo as G

DT_S, DELTA = 6.0, 0.044
HOR = 6


def pronostico(p, links, sentido, K0, desc_link, dt_s=DT_S, crec=None, fuentes=None):
    """Speed of the twin (windows, links, HOR) at T+5…T+30, in the order of the cube; NaN on the edge links.

    `K0` (windows, links): whole-link density (veh/km) at T, NaN where it is not known (free flow: 0.3·k_c).
    `desc_link`: {link of the cube: discharge of the bottleneck}.
    `crec` (windows, links, HOR+1): factor that multiplies the density of the upstream edge at T…T+30 (kept within the
    free branch). `fuentes`: {link of the cube: (windows, HOR+1) veh/h}, what enters (+) or leaves (−).
    """
    L, nw = len(links), K0.shape[0]
    o = np.arange(L) if sentido > 0 else np.arange(L)[::-1]
    fd = datos.network(p)["fd"].set_index("link_id").reindex(links)
    lon, vf, cap, kj, kc = (fd[x].to_numpy(float)[o] for x in
                            ["length_km", "free_speed_kmh", "capacity_vph", "k_jam", "critical_density"])
    bordes = sorted({0, L - 1} | set(np.flatnonzero(cap / (kj - kc) > vf).tolist()))
    Ko = K0[:, o]
    out = np.full((nw, L, HOR), np.nan, np.float32)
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
        kb = [np.repeat(np.where(np.isfinite(Ko[:, b]), Ko[:, b], 0.3 * kc[b])[:, None], HOR + 1, axis=1)
              for b in (b0, b1)]
        if crec is not None:
            kb[0] = np.minimum(kb[0] * crec[:, o[b0], :], kc[b0])
        on, off = [], []
        for ps in h:
            s_ = (fuentes or {}).get(int(o[ps]))
            if s_ is None:
                continue
            cells = [ci for ci, _ in cel["mapa"][int(ps - b0 - 1)]]
            on.append((cells[0], np.maximum(s_, 0.0)))
            off.append((cells[-1], np.maximum(-s_, 0.0)))
        ko = G.obs_a_celdas(cel, Ko[:, h, None])[:, :, 0]
        k0 = np.where(np.isfinite(ko), ko, 0.3 * cel["kc"][None, :])
        K, Q = G.simular_anclado(cel, kb[0], cap[b0], vf[b0], kb[1], cap[b1], cap[b1] / (kj[b1] - kc[b1]), kj[b1], k0,
                                 on=on, off=off, off_prop=False, delta=DELTA, desc=desc, espera=False, dt_s=dt_s)
        Kt, Qt = G.a_tramos(cel, K[:, :, 1:], Q[:, :, 1:])
        out[:, o[h], :] = Qt / np.maximum(Kt, 1e-6)
    return out
