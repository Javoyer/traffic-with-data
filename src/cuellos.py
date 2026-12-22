"""The bottlenecks of each corridor, measured in the data: where they are and how much they let through with a queue.

Definitions, with the direction of traffic of the data (`datos.sentido`):
- **head of a queue**: a queued link (`v ≤ 0.6·v_f`, reliable reading) whose reliable downstream link is free;
- **usual bottleneck**: the link downstream of a head that was one ≥ 20 times on the given days;
- **empirical discharge**: the median flow of the downstream link while the queue exists. It is what the bottleneck lets
  through once the queue has formed; it is compared with its published capacity (`capacity_vph`).
"""
import numpy as np
import pandas as pd

import datos

MIN_CABEZA = 20


def cola(c):
    """Queue at each reliable reading: v ≤ 0.6·v_f."""
    return c["elig"] & (c["v"] <= datos.QUEUE_RATIO * c["vf"][None, :, None])


def cuellos(panel, c, dias, sentido=None, min_n=MIN_CABEZA):
    """One row per link `i` that was the head of a queue on the days `dias` (mask or indices), with its bottleneck `j`.

    Columns: times it was a head (`n_cabeza`), empirical discharge (`descarga`, veh/h), published capacity and lanes of
    both links, whether there is an on-ramp at the bottleneck, and whether it is usual (`habitual`, ≥ `min_n` times).
    """
    s = datos.sentido(panel) if sentido is None else sentido
    fd = datos.network(panel)["fd"].set_index("link_id").reindex(c["links"])
    topo = datos.network(panel)["topo"].set_index("link_id").reindex(c["links"])
    cap, lanes = fd.capacity_vph.to_numpy(float), fd.lanes.to_numpy(float)
    rampa = topo.on_ramp_link_ids.fillna("").astype(str).str.len().to_numpy() > 0
    Q, E, q = cola(c)[dias], c["elig"][dias], c["q"][dias]
    filas = []
    for i in range(len(c["links"])):
        j = i + s
        if not 0 <= j < len(c["links"]):
            continue
        H = Q[:, i] & E[:, j] & ~Q[:, j]
        n = int(H.sum())
        if n == 0:
            continue
        filas.append({"panel": panel, "i": i, "j": j, "link": c["links"][i], "link_cuello": c["links"][j],
                      "n_cabeza": n, "descarga": float(np.median(q[:, j][H])), "cap": cap[i], "cap_cuello": cap[j],
                      "carriles": lanes[i], "carriles_cuello": lanes[j], "rampa_cuello": bool(rampa[j])})
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    df["ratio"] = df.descarga / df.cap_cuello
    df["habitual"] = df.n_cabeza >= min_n
    df["caida_capacidad"] = df.cap_cuello < df.cap
    df["caida_carriles"] = df.carriles_cuello < df.carriles
    return df


def tasas_base(panel, sentido=None):
    """Among all links with a downstream neighbour: how many have a drop in capacity, in lanes, or an on-ramp."""
    s = datos.sentido(panel) if sentido is None else sentido
    order = datos.link_order(panel)
    fd = datos.network(panel)["fd"].set_index("link_id").reindex(order.link_id)
    topo = datos.network(panel)["topo"].set_index("link_id").reindex(order.link_id)
    cap, lanes = fd.capacity_vph.to_numpy(float), fd.lanes.to_numpy(float)
    rampa = topo.on_ramp_link_ids.fillna("").astype(str).str.len().to_numpy() > 0
    i = np.arange(len(cap))
    i = i[(i + s >= 0) & (i + s < len(cap))]
    return {"n": len(i), "caida_capacidad": float(np.sum(cap[i + s] < cap[i])),
            "caida_carriles": float(np.sum(lanes[i + s] < lanes[i])), "rampa_cuello": float(np.sum(rampa[i + s]))}
