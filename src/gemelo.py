"""The twin: Daganzo's cell transmission model on the real corridor, with measured edges and calibrated bottlenecks.

- `celdas` cuts the corridor into cells; `simular_anclado` runs them; `a_tramos` goes back from cells to links;
- `suavizar` is the backward pass: it spreads the twin's error over the gap when the detector is seen again.

Chapter 3 explains the physics and chapter 4 how the twin was built.
"""
import numpy as np

DT_S = 6.0                      # tick, s
DT_H = DT_S / 3600.0            # tick, h
TICS = int(300 / DT_S)          # ticks per 5-min reading
LMAX = 0.5                      # maximum cell length, km


def celdas(largo, vf, cap, kjam, kc, lmin=None, cortes=(), dt_s=DT_S):
    """Cells of a stretch from its links (in the direction of traffic).

    Each link is split into cells of ≤ 0.5 km; those shorter than `v_f·Δt` are merged with the next one. Returns the
    parameters of each cell and, for each link, the cells that cover it with their weight by length.

    `cortes`: links after which there must be a cell boundary, such as the exit of a bottleneck. If what has been
    accumulated up to the cut is shorter than `v_f·Δt`, it is merged with the previous cell instead of crossing the cut;
    if the previous one ends at another cut, or there is none, the cut is lost (`cortes_perdidos`).

    `dt_s`: the tick of the simulation, in s. It sets the default minimum cell, `v_f·Δt`, and the stability condition.
    """
    dt_h = dt_s / 3600.0
    if lmin is None:
        lmin = float(np.max(vf)) * dt_h
    cortes = {int(x) for x in cortes}
    sub = []  # (link, length)
    for i, L in enumerate(largo):
        n = max(int(np.ceil(L / LMAX)), 1)
        sub += [(i, L / n)] * n
    grupos, forzado, perdidos, acc, cur = [], [], [], 0.0, []  # forzado: the link of the cut where each cell ends
    for k, (i, L) in enumerate(sub):
        cur.append((i, L))
        acc += L
        corte = i in cortes and (k + 1 == len(sub) or sub[k + 1][0] != i)  # last piece of a link with a cut
        if acc >= lmin:
            grupos.append(cur)
            forzado.append(i if corte else None)
            cur, acc = [], 0.0
        elif corte:
            if grupos and forzado[-1] is None:
                grupos[-1] += cur
                forzado[-1] = i
                cur, acc = [], 0.0
            else:
                perdidos.append(i)
    if cur:  # what is left at the end joins the last cell
        if grupos:
            if forzado[-1] is not None:
                perdidos.append(forzado[-1])
            grupos[-1] += cur
        else:
            grupos.append(cur)
    nc = len(grupos)
    Lc = np.array([sum(l for _, l in g) for g in grupos])
    vfc = np.array([sum(vf[i] * l for i, l in g) for g in grupos]) / Lc
    Cc = np.array([min(cap[i] for i, _ in g) for g in grupos])
    kjc = np.array([sum(kjam[i] * l for i, l in g) for g in grupos]) / Lc
    kcc = Cc / vfc
    wc = Cc / (kjc - kcc)
    mapa = [[] for _ in largo]
    for ci, g in enumerate(grupos):
        for i, l in g:
            mapa[i].append((ci, l))
    assert np.all(vfc * dt_h <= Lc + 1e-9) and np.all(wc <= vfc), "stability condition"
    return {"L": Lc, "vf": vfc, "C": Cc, "kjam": kjc, "kc": kcc, "w": wc, "mapa": mapa, "nc": nc,
            "cortes_perdidos": perdidos}


def a_tramos(cel, K, Q):
    """Density and flow per link: mean of its cells, weighted by the length they cover."""
    nt = len(cel["mapa"])
    nd, _, npasos = K.shape
    Kt, Qt = np.zeros((nd, nt, npasos)), np.zeros((nd, nt, npasos))
    for i, m in enumerate(cel["mapa"]):
        pes = np.array([l for _, l in m])
        idx = [c for c, _ in m]
        Kt[:, i] = np.tensordot(K[:, idx, :], pes / pes.sum(), axes=([1], [0]))
        Qt[:, i] = np.tensordot(Q[:, idx, :], pes / pes.sum(), axes=([1], [0]))
    return Kt, Qt


def rellenar(x, max_hueco=None, respaldo=None):
    """Interpolation in time of a series with NaN.

    With `max_hueco` and `respaldo`, gaps longer than `max_hueco` steps take the value of `respaldo`.
    """
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.where(ok, x, respaldo if respaldo is not None else np.nan)
    i = np.arange(len(x))
    y = np.interp(i, i[ok], x[ok])
    if max_hueco is not None and respaldo is not None:
        # length of the gap each step belongs to
        hueco = np.zeros(len(x), int)
        run = 0
        for t in range(len(x)):
            run = run + 1 if not ok[t] else 0
            hueco[t] = run
        for t in range(len(x) - 2, -1, -1):
            if not ok[t] and hueco[t + 1] > hueco[t]:
                hueco[t] = hueco[t + 1]
        y = np.where(~ok & (hueco > max_hueco), respaldo, y)
    return y


def simular_anclado(cel, k_up, C_up, vf_up, k_dn, C_dn, w_dn, kjam_dn, k0, on=None, off=None, off_prop=True,
                    delta=0.044, k_obs=None, desc=None, espera=True, dt_s=DT_S):
    """The cell model, anchored to what is observed at the edges.

    - Upstream edge given as a state: a ghost cell with the measured density `k_up` (days, steps). What enters is
      `min(D(k_up), S(k_1))`, with `D = min(vf_up·k, C_up)` from the published diagram of the edge link.
    - Downstream edge: the supply of the measured density `k_dn`.
    - On-ramps: their given flow, limited by the supply; what does not fit waits. Without `espera`, it is lost.
    - Off-ramps: with `off_prop`, each one takes a fraction (days, steps) of the flow entering its cell; otherwise they
      remove their given flow.
    - Correction: with `k_obs` (days, cells, steps), the cells with data take the observed density at the start of each
      reading (direct insertion). NaN where no detector is visible.
    - Calibrated bottlenecks: with `desc` (cells), at most `desc[c]` leaves cell `c` while that cell is queued
      (`k > k_c`): what the bottleneck lets through once the queue has formed. `inf` where there is none.
    - `dt_s`: the tick, in s; the cells must have been made with the same one (`celdas(..., dt_s=...)`).
    """
    dt_h, tics = dt_s / 3600.0, int(round(300 / dt_s))
    nd, npasos = k_up.shape
    L, vf, C, kj, w = cel["L"], cel["vf"], cel["C"], cel["kjam"], cel["w"]
    nc = cel["nc"]
    dc = np.flatnonzero(np.isfinite(desc)) if desc is not None else np.zeros(0, int)
    di, dl = dc[dc < nc - 1], (nc - 1) in dc  # exits into another cell, and that of the last cell
    on, off = on or [], off or []
    C_drop = (1.0 - delta) * C
    k = k0.astype(float).copy()
    rbuf = np.zeros((nd, len(on)))
    K = np.zeros((nd, nc, npasos))
    Q = np.zeros((nd, nc, npasos))
    D_up_all = np.minimum(vf_up * k_up, C_up)
    S_dn_all = np.minimum(C_dn, w_dn * np.maximum(kjam_dn - k_dn, 0.0))
    on_c = np.array([c for c, _ in on], int)
    off_c = np.array([c for c, _ in off], int)
    on_f = np.stack([f for _, f in on], axis=-1) if on else np.zeros((nd, npasos, 0))
    off_f = np.stack([f for _, f in off], axis=-1) if off else np.zeros((nd, npasos, 0))
    for t in range(npasos):
        D_up, S_dn = D_up_all[:, t], S_dn_all[:, t]
        r_on, r_off = on_f[:, t, :], off_f[:, t, :]
        if k_obs is not None:
            ko = k_obs[:, :, t]
            k = np.where(np.isfinite(ko), ko, k)
        k_acc = np.zeros((nd, nc))
        q_acc = np.zeros((nd, nc))
        for _ in range(tics):
            D = np.minimum(vf * k, C)
            S = np.minimum(C, w * np.maximum(kj - k, 0.0))
            qi = np.where(D[:, :-1] <= S[:, 1:], D[:, :-1], np.minimum(S[:, 1:], C_drop[1:]))
            q0 = np.minimum(D_up, S[:, 0])
            qn = np.where(D[:, -1] <= S_dn, D[:, -1], np.minimum(S_dn, C_drop[-1]))
            if len(di):
                qi[:, di] = np.where(k[:, di] > cel["kc"][di], np.minimum(qi[:, di], desc[di]), qi[:, di])
            if dl:
                qn = np.where(k[:, -1] > cel["kc"][-1], np.minimum(qn, desc[-1]), qn)
            qin = np.concatenate([q0[:, None], qi], axis=1)
            qout = np.concatenate([qi, qn[:, None]], axis=1)
            n = k * L + (qin - qout) * dt_h
            if len(on_c):
                libre = np.maximum(S[:, on_c] - qin[:, on_c], 0.0)
                ent = np.minimum(r_on + rbuf / dt_h, libre)
                if espera:
                    rbuf = np.maximum(rbuf + (r_on - ent) * dt_h, 0.0)
                np.add.at(n.T, on_c, (ent * dt_h).T)
            if len(off_c):
                pedido = (r_off * qin[:, off_c] if off_prop else r_off) * dt_h
                sal = np.minimum(pedido, np.maximum(n[:, off_c], 0.0))
                np.subtract.at(n.T, off_c, sal.T)
            k = np.maximum(n / L, 0.0)
            k_acc += k
            q_acc += 0.5 * (qin + qout)
        K[:, :, t] = k_acc / tics
        Q[:, :, t] = q_acc / tics
    return K, Q


def obs_a_celdas(cel, k_tramo):
    """Observed density per cell (days, cells, steps) from that of its links (days, links, steps), with NaN where there is
    no data: mean weighted by the length each visible link contributes to the cell."""
    nd, nt, npasos = k_tramo.shape
    W = np.zeros((nt, cel["nc"]))
    for i, m in enumerate(cel["mapa"]):
        for ci, l in m:
            W[i, ci] += l
    vis = np.isfinite(k_tramo)
    num = np.einsum("dtp,tc->dcp", np.where(vis, k_tramo, 0.0), W)
    den = np.einsum("dtp,tc->dcp", vis.astype(float), W)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def suavizar(xf, y, vis):
    """Backward smoothing of the filtered twin: the twin's error `y − xf`, measured where the detector is visible (`vis`), is
    spread in a straight line in time within each link and day; with only one side, that one; with none, 0.

    On the road: the twin says how traffic changes inside the gap; the detector, once it is seen again, says how wrong
    the twin was, and that error is shared out over the gap. Where it is visible, it returns the measurement. Last axis:
    time.
    """
    r = np.where(vis & np.isfinite(xf), y - xf, np.nan)
    nt = r.shape[-1]
    idx = np.broadcast_to(np.arange(nt), r.shape)
    ok = np.isfinite(r)
    prev = np.maximum.accumulate(np.where(ok, idx, -1), axis=-1)
    nxt = np.minimum.accumulate(np.where(ok, idx, nt)[..., ::-1], axis=-1)[..., ::-1]
    rp = np.where(prev >= 0, np.take_along_axis(r, np.clip(prev, 0, nt - 1), -1), np.nan)
    rn = np.where(nxt < nt, np.take_along_axis(r, np.clip(nxt, 0, nt - 1), -1), np.nan)
    w = (idx - prev) / np.maximum(nxt - prev, 1)
    ri = np.where(np.isnan(rp), rn, np.where(np.isnan(rn), rp, rp + (rn - rp) * w))
    return xf + np.nan_to_num(ri)
