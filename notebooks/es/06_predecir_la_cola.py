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
# # El tráfico con datos · 6. Predecir la cola (Tarea 2)
#
# **La pregunta de carretera**: son las 17:00. ¿Qué tramos estarán atascados a las 17:30?
#
# Es la Tarea 2 (peso 0.30). A diferencia de la Tarea 1, es **online**: para una ventana con origen $T$ solo vale lo
# que se sabe hasta $T$, también para entrenar. Hay dos tipos de ventana, mitad y mitad:
#
# - **ongoing**: ya hay cola en $T$. La pregunta es cómo se moverá;
# - **onset**: no hay cola en la última hora. La pregunta es dónde nacerá.
#
# En este capítulo:
#
# 1. la métrica, el IoU, explicada;
# 2. las colas en curso: la persistencia, el gemelo y un modelo entrenado, con y sin el gemelo;
# 3. las colas que nacen: la costumbre, el modelo entrenado y la regla que más puntos dio en todo el lab (H17);
# 4. por qué el nacimiento de una cola es tan difícil de predecir: la demanda que llegará no se ve.
#
# El banco es el del lab: ventanas **fabricadas** desde `train` con la regla de selección oficial (`src/ventanas.py`),
# en dos corredores, `D12_I5_N` y `D7_I405_N`. Los modelos se entrenan con junio–enero y se examinan en febrero.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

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

viz.estilo("es")
pd.set_option("display.width", 160)
PANELES = ["D12_I5_N", "D7_I405_N"]
PARAMS = dict(objective="binary", learning_rate=0.05, min_data_in_leaf=100, verbose=-1, num_threads=4, seed=0)
C, W_ON, W_GO = {}, {}, {}
for p in PANELES:
    c = V.cubo_colas(p)
    c["feb"] = np.array([str(d).startswith("2031-02") for d in c["days"]])
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    c["cap"], c["carriles"] = fd.capacity_vph.to_numpy(float), fd.lanes.to_numpy(float)
    c["desc"] = GT1.descargas(p, c, ~c["feb"])        # cuellos calibrados sin febrero
    C[p] = c
    W_ON[p], W_GO[p] = V.onset_sinteticas(c), V.ongoing_sinteticas(c, p)
    print(f"{p}: {len(W_ON[p])} ventanas onset ({(W_ON[p].mes == '2031-02').sum()} en febrero), "
          f"{len(W_GO[p])} ongoing ({(W_GO[p].mes == '2031-02').sum()} en febrero)")

# %% [markdown]
# ## 1. La métrica: el IoU
#
# Para cada ventana, la competición compara dos conjuntos de celdas (tramo, lectura) del horizonte $T+5, \dots, T+30$:
# las que se marcan como cola, $P$, y las que de verdad están en cola ($v \le 0.6\,v_f$), $R$. La nota es la
# **intersección sobre la unión** (*Intersection over Union*):
#
# $$\mathrm{IoU} = \frac{|P \cap R|}{|P \cup R|}.$$
#
# Vale 1 si se aciertan exactamente las celdas en cola, y 0 si no se acierta ninguna. Castiga los dos errores a la vez:
# **marcar de más** agranda la unión, y **marcar de menos** achica la intersección. Si no hay cola y no se marca nada,
# la ventana vale 1. Solo cuentan las celdas con lectura fiable.

# %%
R_ = np.zeros((8, 6), bool)
R_[2:6, 2:] = True
P1, P2, P3 = R_.copy(), np.zeros_like(R_), np.zeros_like(R_)
P1[2:6, :] = True                          # marca de más
P2[3:5, 3:] = True                         # marca de menos
P3[1:5, 2:] = True                         # se equivoca de sitio
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
cm = ListedColormap([viz.SURFACE, viz.SERIES[1], viz.SERIES[0], viz.SERIES[6]])
for ax, (tit, P_) in zip(axes, [("perfecta", R_), ("marca de más", P1), ("marca de menos", P2),
                                ("desplazada un tramo", P3)]):
    ax.imshow(R_ * 1 + P_ * 2, cmap=cm, vmin=0, vmax=3, origin="lower", aspect="auto")
    iou = (P_ & R_).sum() / (P_ | R_).sum()
    ax.set_title(f"{tit}: IoU = {iou:.2f}", loc="left", fontsize=9)
    ax.set_xticks(range(6), [f"+{5 * (i + 1)}" for i in range(6)], fontsize=7)
    ax.set_yticks([])
    ax.grid(False)
axes[0].set_ylabel("tramos")
viz.nota(fig, "Naranja: cola real sin marcar. Azul: marcado sin cola. Violeta: acierto (marcado y en cola). "
         "Eje x: minutos después de T.")
CS.guardar(fig, "cap6-iou")
plt.show()

# %% [markdown]
# Desplazar un solo tramo una cola de cuatro ya cuesta 0.4 de IoU; marcar un 50 % de más, 0.33; marcar algo más de
# un tercio de la cola, 0.62.
#
# ## 2. Colas en curso (ongoing)
#
# Tres predictores, de menos a más:
#
# - **la persistencia**: cada tramo repite su último estado conocido hasta $T$ en los 30 minutos;
# - **el gemelo**: el pronóstico a 30 minutos del capítulo 4, desde la densidad de cada tramo en $T$, con los bordes
#   quietos y los cuellos calibrados; es cola donde predice $v \le 0.6\,v_f$;
# - **un LightGBM pequeño**, que para cada tramo cerca de una cola y cada paso del horizonte estima la probabilidad de
#   cola con lo que se sabe en $T$ (si está en cola, su velocidad, la edad del dato, los vecinos, la posición, la hora
#   y la costumbre), y marca si pasa de 0.5. Con y sin el pronóstico del gemelo como un dato más.
#
# El LightGBM del lab es más rico (22 rasgos); este es una versión de clase, entrenada aquí en
# unos segundos con dos corredores.

# %%
def estado_en_T(c, d, t):
    """Velocidad, densidad y edad (lecturas) del último dato fiable ≤ T de cada tramo: historia y fila en T publicada."""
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
    Vg = GT2.pronostico(p, c["links"], c["sentido"], K0, c["desc"])   # (ventanas, tramos, 6)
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
                "panel": p, "pno": pno, "k": k, "mes": r.mes, "i": ii, "paso": h + 1, "cola_T": cl[ii],
                "v_T": vl[k][ii] / c["vf"][ii], "edad": edad[k][ii], "cola_arriba": np.r_[False, cl[:-1]][ii],
                "cola_abajo": np.r_[cl[1:], False][ii], "pos": ii / L, "hora": r.t / 12, "dow": c["dow"][r.d],
                "costumbre": V.p_hist(c, r.d, r.t + h + 1)[ii], "v_gemelo": Vg[k, ii, h] / c["vf"][ii],
                "y": c["Q"][r.d, ii, r.t + h + 1], "e": c["elig"][r.d, ii, r.t + h + 1]}))
X = pd.concat(filas, ignore_index=True)
RAS = ["pno", "paso", "cola_T", "v_T", "edad", "cola_arriba", "cola_abajo", "pos", "hora", "dow", "costumbre"]
tr, te = X[(X.mes != "2031-02") & X.e], X[X.mes == "2031-02"].copy()
for nombre, ras in (("LightGBM", RAS), ("LightGBM + gemelo", RAS + ["v_gemelo"])):
    m = lgb.train({**PARAMS, "num_leaves": 63}, lgb.Dataset(tr[ras], tr.y.astype(int)), num_boost_round=300)
    te[nombre] = m.predict(te[ras])
    if nombre == "LightGBM + gemelo":
        imp = pd.Series(m.feature_importance("gain"), ras)
print(f"filas de entrenamiento: {len(tr):,}; de examen (febrero): {len(te):,}")
print(f"peso del gemelo en el LightGBM + gemelo: {imp['v_gemelo'] / imp.sum():.1%} de la ganancia")

out = []
for p in PANELES:
    c, w = C[p], W_GO[p]
    L = len(c["links"])
    for k, r in enumerate(w.itertuples()):
        if r.mes != "2031-02":
            continue
        fila = {"panel": p, "k": k,
                "persistencia": V.iou_horizonte(c, r.d, r.t, np.repeat((GO[p]["vl"][k] <= 0.6 * c["vf"])[:, None], 6, 1)),
                "gemelo": V.iou_horizonte(c, r.d, r.t, np.nan_to_num(GO[p]["Vg"][k] <= 0.6 * c["vf"][:, None]).astype(bool))}
        g = te[(te.panel == p) & (te.k == k)]
        for nombre in ("LightGBM", "LightGBM + gemelo"):
            Pm = np.zeros((L, 6), bool)
            Pm[g.i.to_numpy(), g.paso.to_numpy() - 1] = g[nombre].to_numpy() >= 0.5
            fila[nombre] = V.iou_horizonte(c, r.d, r.t, Pm)
        out.append(fila)
ONG = pd.DataFrame(out)
tabla = ONG.groupby("panel")[["persistencia", "gemelo", "LightGBM", "LightGBM + gemelo"]].mean()
tabla.loc["media de los dos"] = tabla.mean()
print(f"{len(ONG)} ventanas ongoing de febrero")
tabla.round(3)

# %%
k_ej = ONG[ONG.panel == "D7_I405_N"].assign(d=lambda x: x["LightGBM + gemelo"] - x.persistencia).sort_values("d").k.iloc[-3]
p, c = "D7_I405_N", C["D7_I405_N"]
r = W_GO[p].iloc[k_ej]
L = len(c["links"])
g = te[(te.panel == p) & (te.k == k_ej)]
Pm = np.zeros((L, 6), bool)
Pm[g.i.to_numpy(), g.paso.to_numpy() - 1] = g["LightGBM + gemelo"].to_numpy() >= 0.5
real = np.where(c["elig"][r.d, :, r.t - 12:r.t + 7], c["Q"][r.d, :, r.t - 12:r.t + 7], np.nan)
filas_cola = np.flatnonzero(np.nan_to_num(real).any(1) | Pm.any(1))
i0, i1 = max(filas_cola.min() - 6, 0), min(filas_cola.max() + 7, L)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
pers = np.repeat((GO[p]["vl"][k_ej] <= 0.6 * c["vf"])[:, None], 6, 1)
paneles = [("lo que pasó (historia y horizonte)", real), ("persistencia", np.c_[real[:, :13], pers]),
           ("LightGBM + gemelo", np.c_[real[:, :13], Pm])]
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
viz.suptitulo(fig, f"{p}, {r.date}: una ventana ongoing con origen T = {int(r.t / 12)}:{5 * (r.t % 12):02d} "
              "(la raya negra); naranja = cola", y=1.02)
CS.guardar(fig, "cap6-ongoing")
plt.show()
print(f"IoU de esta ventana: persistencia {ONG[(ONG.panel == p) & (ONG.k == k_ej)].persistencia.iloc[0]:.2f}, "
      f"LightGBM + gemelo {ONG[(ONG.panel == p) & (ONG.k == k_ej)]['LightGBM + gemelo'].iloc[0]:.2f}")

# %% [markdown]
# **Lectura.**
#
# - **La persistencia** acierta el grueso, porque una cola grande no desaparece en media hora, pero falla en lo que se
#   mueve: el final que crece o se recoge, y la cola que se deshace.
# - **El gemelo solo** mejora algo a la persistencia: sabe mover la cola, pero se equivoca en su final (capítulo 4).
# - **El modelo entrenado** gana a los dos: aprendió de ocho meses que una cola poco honda y con datos viejos suele
#   deshacerse, y que una honda y larga sigue. **Con el pronóstico del gemelo como dato, gana más**: el gemelo le cuenta
#   cómo se moverá la cola en los próximos 30 minutos, algo que este modelo pequeño no tiene de otra forma.
# - En el lab, con 22 rasgos (entre ellos la tendencia de la velocidad y la distancia a los extremos de la cola), el
#   gemelo sumó bastante menos: de 0.8146 a 0.8208 de IoU ongoing en octubre–febrero (H10), porque el modelo ya sabía
#   buena parte de lo que el gemelo le dice. La física y la ingeniería de rasgos se solapan.
#
# ## 3. Colas que nacen (onset)
#
# El foro de la competición descubrió algo del selector de ventanas: **en las ventanas onset, la cola aparece siempre
# en $T+30$**, nunca antes ([hilo](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/discussion/742328); el organizador
# [confirmó](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/discussion/742350) que se puede usar). Así que la
# pregunta no es *si* ni *cuándo*, sino **dónde**: qué tramos marcar en $T+30$.
#
# Se comparan tres reglas en las ventanas onset de febrero:
#
# - **la costumbre**: los 3 tramos con más historia de cola a esa hora y ese día de la semana (solo días anteriores);
# - **un LightGBM pequeño** que da a cada tramo una probabilidad de estar en cola en $T+30$, con su posición, sus
#   parámetros físicos (capacidad, carriles, $v_f$, si el tramo de delante tiene menos capacidad), la hora, el día, la
#   costumbre y lo que marca en $T$ (velocidad y flujo relativos). Marcando **sus 3 o sus 5 tramos más probables**;
# - **el mismo LightGBM, marcando los tramos con probabilidad ≥ 0.4** (y al menos el más probable). La regla no es del lab:
#   es la del [cuaderno público de anubisyy](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517).
#   El lab la midió en H17.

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
            "hora": (r.t + 6) / 12, "dow": c["dow"][r.d], "costumbre": V.p_hist(c, r.d, r.t + 6), "vf": c["vf"],
            "carriles": c["carriles"], "cap_carril": c["cap"] / c["carriles"], "cap_abajo": cap_abajo,
            "v_T": v / c["vf"], "q_T": K * v / c["cap"], "q_cuello": np.r_[(K * v / c["cap"])[1:], np.nan],
            "y": c["Q"][r.d, :, r.t + 6], "e": c["elig"][r.d, :, r.t + 6]}))
X1 = pd.concat(filas, ignore_index=True)
RAS1 = ["pno", "pos", "hora", "dow", "costumbre", "vf", "carriles", "cap_carril", "cap_abajo", "v_T", "q_T"]
tr1, te1 = X1[(X1.mes != "2031-02") & X1.e], X1[X1.mes == "2031-02"].copy()
m1 = lgb.train({**PARAMS, "num_leaves": 31}, lgb.Dataset(tr1[RAS1], tr1.y.astype(int)), num_boost_round=300)
te1["p"] = m1.predict(te1[RAS1])
imp1 = pd.Series(m1.feature_importance("gain"), RAS1)
print("qué usa el LightGBM del onset (parte de la ganancia):")
print((imp1 / imp1.sum()).sort_values(ascending=False).round(3).to_string())

REGLAS = {"costumbre, 3 tramos": lambda g: np.argsort(-g.costumbre.to_numpy())[:3],
          "LightGBM, 3 tramos": lambda g: np.argsort(-g.p.to_numpy())[:3],
          "LightGBM, 5 tramos": lambda g: np.argsort(-g.p.to_numpy())[:5],
          "LightGBM, p ≥ 0.4 (H17)": lambda g: np.union1d(np.flatnonzero(g.p.to_numpy() >= 0.4), np.argmax(g.p.to_numpy()))}
out = []
for (p, k), g in te1.groupby(["panel", "k"]):
    r = W_ON[p].iloc[k]
    fila = {"panel": p, "k": k, "tamaño": int((g.y & g.e).sum()), "marcas p≥0.4": len(REGLAS["LightGBM, p ≥ 0.4 (H17)"](g))}
    for nombre, f in REGLAS.items():
        fila[nombre] = V.iou_t30(C[p], r.d, r.t, f(g))
    out.append(fila)
ONS = pd.DataFrame(out)
tabla1 = ONS.groupby("panel")[list(REGLAS)].mean()
tabla1.loc["media de los dos"] = tabla1.mean()
print(f"\n{len(ONS)} ventanas onset de febrero")
tabla1.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
x = np.arange(len(REGLAS))
ax.bar(x, tabla1.loc["media de los dos"], color=[viz.INK2, viz.SERIES[0], viz.SERIES[0], viz.SERIES[6]])
for i, v in enumerate(tabla1.loc["media de los dos"]):
    ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x, [n.replace(", ", ",\n") for n in REGLAS], fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_ylabel("IoU onset (febrero)")
ax.set_title("Dónde nace la cola: qué tramos marcar en T+30", loc="left", fontsize=10)
ax = axes[1]
bins = np.arange(0.5, ONS.tamaño.max() + 1.5)
ax.hist(ONS.tamaño, bins=bins, color=viz.SERIES[1], alpha=0.7, label="tramos en cola en T+30 (real)")
ax.hist(ONS["marcas p≥0.4"], bins=bins, histtype="step", color=viz.SERIES[6], lw=2, label="tramos marcados con p ≥ 0.4")
ax.axvline(3, color=viz.INK2, ls=":", lw=1)
ax.text(3.1, ax.get_ylim()[1] * 0.9, "3 fijos", fontsize=7, color=viz.INK2)
ax.set_xlabel("tramos")
ax.set_ylabel("ventanas")
ax.legend(fontsize=7)
ax.set_title("La cola que nace no tiene un tamaño fijo", loc="left", fontsize=10)
CS.guardar(fig, "cap6-onset")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **La costumbre ya sabe mucho**: las colas nacen en los cuellos de siempre (capítulo 4). Marcar los 3 tramos con más
#   historia de cola a esa hora acierta buena parte.
# - **El modelo entrenado sabe más**, y lo que usa es casi todo **dónde está el tramo, su capacidad y la hora**: la
#   posición, la capacidad por carril, la costumbre y la hora se llevan casi toda la ganancia. Lo que el tramo marca en
#   $T$ (su velocidad y su flujo) casi no pesa.
# - **Pero marcar un número fijo de tramos lo estropea.** La cola que nace ocupa de 1 a 8 tramos (mediana 2). Con 3
#   fijos sobran marcas en las colas pequeñas y faltan en las grandes, y con 5 fijos, más. El modelo ya sabe cuántos: su
#   probabilidad es casi 0 o casi 1. **Marcar los tramos con p ≥ 0.4** sigue el tamaño real de la cola, y el IoU salta.
# - En el lab, esta regla fue **el mayor salto de puntuación de toda la competición después de plantear bien cada
#   tarea**: de 0.81371 a 0.85142 en el leaderboard público (`v9` → `v10`, H17), con el IoU onset de marzo de ≈ 0.48 a
#   ≈ 0.73. No cambió el modelo; cambió la forma de marcar. La idea es de anubisyy; el lab tardó una semana en probarla
#   después de leerla, y esa semana está en la lista de lo que haría de otra manera.

# %% [markdown]
# ## 4. Por qué es tan difícil saber dónde nace una cola
#
# El modelo del onset casi no usa lo que pasa en $T$. ¿No debería la física decir qué cuello va a romper? Tres pruebas.
#
# ### 4a. Media hora antes, el cuello que romperá no va más lleno
#
# Según el capítulo 3, una cola nace cuando lo que llega supera lo que el cuello deja pasar. Entonces, en $T$, los
# tramos que se atascarán en $T+30$ deberían tener delante un cuello más cargado que los que no. Se mide en cada
# ventana onset, entre sus 10 tramos con más costumbre de cola, si el flujo del tramo de delante (el cuello) en $T$,
# relativo a su capacidad, separa a los que rompen de los que no. La medida es el AUC: la probabilidad de que un tramo
# que rompe tenga el cuello más cargado que uno que no; 0.5 es tirar una moneda, y 1, separar perfecto.

# %%
def auc(a, b):
    """Probabilidad de que un elemento de `a` supere a uno de `b` (empates a la mitad)."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


aucs, rompen, no_rompen = [], [], []
for (p, k), g in X1[X1.mes >= "2030-10"].groupby(["panel", "k"]):
    top = g.nlargest(10, "costumbre")
    top = top[top.e & np.isfinite(top.q_cuello)]
    si, no = top[top.y].q_cuello, top[~top.y].q_cuello
    if len(si) and len(no):
        aucs.append(auc(si, no))
        rompen += list(si)
        no_rompen += list(no)
print(f"{len(aucs)} ventanas onset de octubre a febrero; AUC del flujo del cuello en T: {np.mean(aucs):.3f}")
print(f"flujo/capacidad del cuello en T (mediana): los que rompen {np.median(rompen):.3f}; "
      f"los que no {np.median(no_rompen):.3f}")

# %% [markdown]
# El flujo del cuello en $T$ separa poco: un AUC de 0.65, cerca de tirar una moneda, y las medianas de unos y otros
# están muy cerca (y mezclando ventanas, hasta al revés). Es lo que encontró el lab con la descarga calibrada de cada
# cuello (H1, refutada: AUC 0.614 dentro de cada ventana, por debajo del 0.65 que se le pidió; 0.660 frente a 0.667 de
# flujo relativo). **Media hora antes, todos los cuellos suben juntos con la hora punta**, y cuál rompe primero lo decide
# lo que llegue en los 30 minutos siguientes.
#
# ### 4b. El gemelo, con los bordes quietos, no ve nacer las colas
#
# Se corre el gemelo desde el estado en $T$ de cada ventana onset de febrero y se mira qué parte de la cola real de
# $T+30$ predice.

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
print(f"el gemelo predice {vistos} de los {total} tramos en cola en T+30 ({vistos / total:.1%}); "
      f"marca alguna cola en {alguna} de {sum((W_ON[p].mes == '2031-02').sum() for p in PANELES)} ventanas")

# %% [markdown]
# El gemelo apenas ve nacer las colas: uno de cada diez tramos que rompen. No es un fallo de la física: **con los bordes quietos, al gemelo no le llega
# más demanda que la de $T$**, y con la demanda de $T$ ningún cuello rompe (por eso es una ventana onset). El lab midió
# lo mismo en los ocho corredores: con los bordes quietos, el gemelo ve nacer el 4.7 % de las colas (H11); dándole la
# demanda **típica** que crece a esa hora, el 9.8 % (E6). La demanda típica no basta: lo que decide es la de **ese**
# día.
#
# ### 4c. El muro, en la pizarra
#
# La carretera de pizarra del capítulo 3, con dos días que son **idénticos hasta $T$** = 1:00: llegan 3,700 veh/h. En
# el día A, después de $T$ la demanda sube a 4,400; en el B, se queda. El cuello deja pasar 4,000.

# %%
car = CS.carretera(largo_km=16, dx=0.2, carriles=3, vf=110, C_carril=2000, kjam_carril=100, cuellos=[(12.0, 13.6, 2)])
K0p = np.full(car["nc"], 3700 / 110)
dias = {"A: la demanda sube después de T": lambda t: float(np.interp(t, [0, 1.0, 1.25, 9], [3700, 3700, 4400, 4400])),
        "B: la demanda se queda": lambda t: 3700.0}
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
    print(f"{nombre}: en T idénticos; cola en T+30 de {en[f30].sum() * car['dx']:.1f} km")
axes[0].axvline(1.0, color=viz.INK, lw=1)
axes[0].axhline(4000, color=viz.SERIES[1], ls=":", lw=0.8)
axes[0].text(0.03, 4040, "capacidad del cuello", fontsize=7, color=viz.SERIES[1])
axes[0].set_xlabel("hora")
axes[0].set_ylabel("demanda que llega (veh/h)")
axes[0].legend(fontsize=7, loc="lower right")
axes[0].set_title("Dos días iguales hasta T", loc="left", fontsize=9)
axes[2].set_ylabel("")
CS.guardar(fig, "cap6-muro")
plt.show()

# %% [markdown]
# **Lectura.** Hasta la raya negra ($T$) los dos días son **exactamente iguales**: misma demanda, mismo estado de la
# carretera, mismas lecturas. En $T+30$ (la raya discontinua), en uno hay cola y en el otro no. **Ningún modelo que solo
# mire hasta $T$ puede distinguirlos**, por bueno que sea, físico o entrenado. Y si la demanda está en la franja
# biestable (capítulo 3), ni siquiera conocerla basta: decide una perturbación.
#
# Es el **muro de la información**. En la competición se nota así: lo que sí se puede saber es *dónde suelen* nacer
# las colas a cada hora (la costumbre, la geometría), y eso es lo que aprende el modelo. Lo que no se puede saber es si
# hoy, en este cuello, la demanda de los próximos 30 minutos superará la descarga. En el público, el onset se quedó en
# ≈ 0.73 de IoU, frente a 0.95 en el banco de `train`: marzo es otra carretera (otra semilla del simulador), con sus
# propias demandas, y la costumbre de `train` solo se transfiere en parte. Aprender también de marzo lo subió en el banco
# de 0.749 a 0.801 (H18), y eso solo cuenta para abril.
#
# ## Resumen
#
# - El IoU castiga marcar de más y de menos; un tramo desplazado en una cola de cuatro ya cuesta 0.4.
# - **Colas en curso**: la persistencia acierta el grueso; el modelo entrenado sabe cuáles se deshacen; el gemelo, como
#   dato, le dice cómo se moverán. Lo difícil es el final de la tarde, cuando las colas pequeñas se deshacen o no según
#   lo que llegue (el mismo muro).
# - **Colas que nacen**: dónde nacen lo dicen la geometría y la costumbre; cuántos tramos ocupan lo sabe el modelo, y
#   marcar por probabilidad en vez de un número fijo fue el mayor salto del lab (+0.038 en el público).
# - **Cuál cuello rompe hoy** depende de la demanda que llegará y no se ve. Ni el flujo en $T$ ni el gemelo con la
#   demanda típica lo dicen.
#
# ## Para pensar
#
# 1. La persistencia en una ventana ongoing tiene un IoU alto aunque «no sepa nada». ¿Por qué? ¿Qué tipo de colas
#    hacen que la persistencia falle?
# 2. Si tuvieras acceso a los navegadores GPS de los coches que van a llegar en los próximos 30 minutos, ¿qué tarea
#    mejorarías y por qué? ¿Qué parte del muro derribarías y qué parte no (piensa en la franja biestable)?
