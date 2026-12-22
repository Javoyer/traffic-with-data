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
# # El tráfico con datos · 9. Lo mejor de los dos mundos
#
# El capítulo 8 terminó en tres muros. Ahí el lab hizo lo que se hace en física cuando un marco teórico se atasca:
# dejarlo de lado un rato y mirar los datos con una herramienta que no sabe nada del fenómeno. Una red neuronal vio el
# corredor entero, sin conservación, sin triángulo y sin cuellos, y aprendió sola. Después se compararon los dos mundos
# fase a fase.
#
# Este capítulo cuenta qué trajo cada uno, en seis pasos:
#
# 1. dos maneras de mirar la misma carretera, y lo que puntuó cada una;
# 2. lo que encuentra un modelo que no sabe física;
# 3. lo que cambió en los meses nuevos y lo que no;
# 4. la física explica lo que la red encontró;
# 5. dónde gana cada uno, y qué sale de juntarlos;
# 6. el final: lo que dijo abril, y lo que faltaba.
#
# Los números que no se recalculan vienen de la línea de ciencia de datos del lab, y se dice de qué medida sale cada uno.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import cuellos as CU  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)
RES = ROOT / "results"  # tablas de resultados del lab: D31 y D32

# %% [markdown]
# ## 1. Dos maneras de mirar la misma carretera
#
# | | El gemelo (capítulo 4) | La red |
# |---|---|---|
# | Qué sabe antes de mirar | que los coches se conservan, el triángulo de cada tramo, dónde están los cuellos y cuánto descarga cada uno | nada: lecturas, orden de los tramos y hora |
# | Cuántos números ajusta | una descarga por cuello y poco más, todos con significado físico | 4.4 millones de pesos, ninguno con significado |
# | Cómo mira | celda a celda, avanzando en el tiempo | el día entero de un corredor como una imagen tramo × tiempo |
# | Cómo aprende | se calibra con nueve meses de `train` | borra lecturas al azar y aprende a adivinarlas |
#
# La red es una **U-Net**, una arquitectura nacida para segmentar imágenes médicas: comprime la imagen, la vuelve a
# expandir y en cada escala mira una vecindad más grande. Aquí la imagen tiene un píxel por tramo y por 5 minutos.
# Para las colas en curso (Tarea 2) se usó otra red sobre el corredor, que ve la hora anterior a $T$.
#
# Cada versión subida al leaderboard público cambió una sola cosa respecto de la anterior, como en el capítulo 8:

# %%
versiones = pd.DataFrame([
    ("v14", 0.85350, "la última del capítulo 8", "física"),
    ("v18", 0.85728, "más lecturas alrededor en la Tarea 1 (H29); es la versión física", "física"),
    ("ds1", 0.86325, "las colas en curso, con la red del corredor en vez del LightGBM con el gemelo", "red"),
    ("ds2", 0.86516, "la Tarea 1 con árboles más hondos y más semillas (D15)", "árboles"),
    ("ds4", 0.86707, "la Tarea 1 a medias: árboles y U-Net llevada al nivel del mes (D26, D29)", "red"),
], columns=["versión", "público", "qué cambió", "tipo"])
versiones["salto"] = versiones.público.diff()
print(versiones[["versión", "público", "salto", "qué cambió"]].to_string(index=False, float_format=lambda x: f"{x:+.5f}"
                                                                         if abs(x) < 0.5 else f"{x:.5f}"))

# %% [markdown]
# **Lectura.** De la versión física (`v18`) a la mejor (`ds4`) hay +0.0098. Por tareas
# (D31): +0.0060 vienen de las colas en curso y +0.0038 de rellenar lo borrado y su conservación (Tareas 1 y 3). El
# nacimiento de las colas y los viajes son idénticos en las dos versiones: ninguna red mejoró ahí (capítulo 8, muros 1
# y 3).
#
# Dos de esos pasos vienen de cuadernos públicos: mirar más lecturas alrededor, de
# [anubisyy](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517), y mezclar árboles con una
# U-Net, de [yeashusemwal](https://www.kaggle.com/code/yeashusemwal/trafficflowbench-trees-u-net-cnn-lb-0-87). Las redes del
# lab son propias.
#
# Que la red puntúe más no dice *por qué*. Para eso hay que mirar qué encontró y dónde acierta.
#
# ## 2. Lo que encuentra un modelo que no sabe física
#
# Antes que la red, una prueba más sencilla (D1): dar a un algoritmo **solo las velocidades** de un corredor, sin
# decirle cuál es la velocidad libre ni qué es una cola, y pedirle que las agrupe. Una **mezcla de gaussianas** supone
# que los datos salen de varias campanas y busca cuántas hay, dónde están y cuánto pesa cada una. El número de campanas
# lo elige el criterio BIC, que premia ajustar bien y castiga cada campana de más.

# %%
P = "D12_I5_N"
rng = np.random.default_rng(0)


def mezcla(c, visible, n=200_000):
    """Mezcla de gaussianas sobre las velocidades visibles del corredor, de 1 a 6 campanas, elegidas por BIC."""
    v = c["v"][visible]
    v = v[~np.isnan(v)]
    s = rng.choice(v, min(n, len(v)), replace=False).reshape(-1, 1)
    ms = [GaussianMixture(k, random_state=0, max_iter=80).fit(s) for k in range(1, 7)]
    m = ms[int(np.argmin([x.bic(s) for x in ms]))]
    o = np.argsort(m.means_.ravel())
    return pd.DataFrame({"media (km/h)": m.means_.ravel()[o], "ancho (km/h)": np.sqrt(m.covariances_.ravel()[o]),
                         "peso": m.weights_[o]}), s.ravel()


ct = datos.cubo_train(P)
cm = datos.cubo_split(P, "validation")
G_tr, s_tr = mezcla(ct, ct["elig"])
G_mar, s_mar = mezcla(cm, cm["elig"] & cm["avail"])
print(f"{P}, v_f mediana {np.median(ct['vf']):.0f} km/h; la cola del concurso es v ≤ {datos.QUEUE_RATIO * np.median(ct['vf']):.0f}")
print("\njunio–febrero (train):\n" + G_tr.round(2).to_string(index=False))
print("\nmarzo (lo publicado, que el ajuste no vio):\n" + G_mar.round(2).to_string(index=False))

# %% [markdown]
# **Lectura.**
#
# - Sin saber qué es una cola, la mezcla separa **dos mundos**. Tres campanas estrechas alrededor de 114–119 km/h son
#   el flujo libre: el 94 % de las lecturas, repartido entre tramos con distinta $v_f$. Las otras tres son lentas.
# - Dos de las lentas son **estrechas**, a 24 y 43 km/h, con 4.5–5 km/h de ancho. La tercera, a 66 km/h y con 15 km/h
#   de ancho, es el paso de un mundo al otro.
# - En marzo, que el ajuste no vio, vuelven casi al mismo sitio: 23 y 42 km/h.
# - Lo firme son las dos estrechas. La ancha depende del programa: con una versión más nueva de scikit-learn (1.10), el
#   ajuste se queda en una solución algo peor, con las estrechas casi en su sitio (24.6 y 42.1) y la ancha en 57.5 km/h.
#
# En la carretera: una cola no es un continuo de velocidades lentas. Son **niveles**, y cada corredor tiene los suyos.
#
# En el lab, la red del corredor dio dos pistas más (D1 y D7):
#
# - **la dirección sí**: para ver entrar una cola mira algo más aguas abajo, y para verla salir, aguas arriba (el 57.5 %
#   de su atención): lo que disuelve una cola es que deja de llegar gente;
# - **la velocidad de la onda, no**: ni en lo que mira la red ni en los bordes de las rachas lentas aparece la $w$ ≈ 25
#   km/h del capítulo 2.
#
# Un estado cuenta como **emergente** si cumple tres condiciones: sale sin usar física, se repite en meses que el
# ajuste no vio y coincide con algo físico ya medido. Los niveles lentos cumplen las dos primeras. La tercera es la
# sección 4. Antes, una pregunta: si marzo es otra carretera (capítulo 8), ¿por qué los niveles no cambian?
#
# ## 3. Lo que cambió en los meses nuevos y lo que no
#
# La línea de ciencia de datos encontró algo que la física no había buscado (D28). En marzo y abril, cada tramo trae
# otra velocidad de crucero. Aquí se mide en los diez corredores, junto con la descarga de cada cuello (capítulo 4). Para
# comparar, cada mes de `train` se mide frente al resto de `train`, y marzo y abril, frente a todo `train`. En marzo y
# abril se usa solo lo publicado.
#
# - **Nivel libre** de un tramo: la mediana de sus velocidades por encima de $0.85\,v_f$.
# - **Descarga** de un cuello: la mediana del flujo que deja pasar mientras su tramo de cabeza está en cola (capítulo
#   4). Solo cuenta un cuello si en ese mes fue cabeza de cola al menos 20 veces.
# - Para la sección 4, la **velocidad del tramo de cabeza** mientras es cabeza de cola.
#
# Es la celda más larga del capítulo (unos 2 minutos): lee los diez corredores enteros.

# %%
MIN_N = CU.MIN_CABEZA  # 20 veces cabeza de cola: un cuello habitual


def visible(c):
    """En marzo y abril, las lecturas fiables que se publicaron con valor (en `train` se usan todas las fiables)."""
    return c["elig"] & c["avail"] & ~np.isnan(c["v"]) & ~np.isnan(c["q"])


def nivel_libre(c, dias):
    lib = c["elig"][dias] & (c["v"][dias] > 0.85 * c["vf"][None, :, None])
    return np.nanmedian(np.where(lib, c["v"][dias], np.nan), axis=(0, 2))


def cabezas(c, hab):
    """Velocidad mediana del tramo de cabeza de cada cuello mientras es cabeza de cola, y cuántas veces lo fue."""
    Q, E = CU.cola(c), c["elig"]
    out = {}
    for i, j in hab.j.items():
        H = Q[:, i] & E[:, j] & ~Q[:, j]
        out[i] = (float(np.median(c["v"][:, i][H])) if H.any() else np.nan, int(H.sum()))
    return out


t0 = time.time()
NIV, DES, CAB = [], [], []
for p in datos.PANELS:
    c = datos.cubo_train(p)
    meses = np.array([str(d)[:7] for d in c["days"]])
    todos = np.ones(len(meses), bool)
    cu = CU.cuellos(p, c, todos)
    hab = cu[cu.habitual].set_index("i")
    for m in sorted(set(meses)):
        dm = meses == m
        NIV.append(pd.DataFrame({"panel": p, "mes": m, "grupo": "entre meses de train",
                                 "cambio": nivel_libre(c, dm) - nivel_libre(c, ~dm)}))
        a, b = CU.cuellos(p, c, dm).set_index("i"), CU.cuellos(p, c, ~dm).set_index("i")
        for i in hab.index.intersection(a.index[a.n_cabeza >= MIN_N]).intersection(b.index):
            DES.append({"panel": p, "mes": m, "grupo": "entre meses de train", "cambio": a.descarga[i] / b.descarga[i] - 1})
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    Cap, KJ, VF = (fd[x].to_numpy(float) for x in ("capacity_vph", "k_jam", "free_speed_kmh"))
    W = Cap / (KJ - Cap / VF)  # la onda congestionada de cada tramo, km/h
    i = hab.index.to_numpy()
    qd = hab.descarga.to_numpy()
    hab = hab.assign(w=W[i], v_star=qd / (KJ[i] - qd / W[i]))  # el triángulo del tramo de cabeza, con la descarga del cuello
    for k, (v, n) in cabezas(c, hab).items():
        CAB.append({"panel": p, "grupo": "train", "i": k, "v_obs": v, "n": n, "v_star": hab.v_star[k],
                    "n_train": int(hab.n_cabeza[k]), "descarga": hab.descarga[k]})
    lib_tr = nivel_libre(c, todos)
    del c
    for s, grupo in (("validation", "marzo"), ("private", "abril")):
        x = datos.cubo_split(p, s)
        x["elig"] = visible(x)
        NIV.append(pd.DataFrame({"panel": p, "mes": grupo, "grupo": grupo,
                                 "cambio": nivel_libre(x, np.ones(len(x["days"]), bool)) - lib_tr}))
        a = CU.cuellos(p, x, np.ones(len(x["days"]), bool)).set_index("i")
        for k in hab.index.intersection(a.index[a.n_cabeza >= MIN_N]):
            DES.append({"panel": p, "mes": grupo, "grupo": grupo, "cambio": a.descarga[k] / hab.descarga[k] - 1})
        for k, (v, n) in cabezas(x, hab).items():
            CAB.append({"panel": p, "grupo": grupo, "i": k, "v_obs": v, "n": n, "v_star": hab.v_star[k],
                        "n_train": int(hab.n_cabeza[k]), "descarga": hab.descarga[k]})
        del x
    print(f"  {p} ({time.time() - t0:.0f} s)", flush=True)
NIV, DES, CAB = pd.concat(NIV, ignore_index=True), pd.DataFrame(DES), pd.DataFrame(CAB)

# %%
GRUPOS = ["entre meses de train", "marzo", "abril"]
resumen = pd.DataFrame({
    "nivel libre: cambio típico por tramo (km/h)": NIV.groupby("grupo").cambio.apply(lambda x: np.nanmedian(np.abs(x))),
    "tramos": NIV.groupby("grupo").cambio.count(),
    "descarga: cambio típico por cuello": DES.groupby("grupo").cambio.apply(lambda x: np.median(np.abs(x))),
    "cuellos × mes": DES.groupby("grupo").size(),
}).reindex(GRUPOS)
resumen.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
col = {"entre meses de train": viz.INK2, "marzo": viz.SERIES[1], "abril": viz.SERIES[2]}
for ax, T, x, bins, tit, etq in (
        (axes[0], NIV, "cambio", np.linspace(-5, 5, 81), "El nivel libre de cada tramo sí cambia",
         "cambio del nivel libre de un tramo (km/h)"),
        (axes[1], DES.assign(cambio=100 * DES.cambio), "cambio", np.linspace(-6, 6, 61),
         "La descarga de cada cuello no", "cambio de la descarga de un cuello (%)")):
    for g in GRUPOS:
        y = T.loc[T.grupo == g, x].dropna()
        ax.hist(np.clip(y, bins[0], bins[-1]), bins=bins, density=True, histtype="step", lw=1.6, color=col[g],
                label=f"{g} ({len(y):,})")
    ax.set_xlabel(etq)
    ax.set_yticks([])
    ax.set_title(tit, loc="left", fontsize=10)
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
viz.nota(fig, "Cada mes de train frente al resto de train; marzo y abril (lo publicado) frente a todo train. Descarga: "
              "cuellos habituales que en ese mes fueron cabeza de cola ≥ 20 veces. Los extremos se acumulan en el borde.")
CS.guardar(fig, "cap9-invariante")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **El nivel libre sí cambia.** Entre dos meses de `train`, el de un tramo se mueve una centésima de km/h: es el
#   muestreo. En marzo y abril se mueve 0.8 km/h, unas 60 veces más, y cada tramo por su lado (D28). El simulador cambió la
#   velocidad de crucero de cada tramo.
# - **La descarga de los cuellos, casi no.** Un cuello típico cambia un 0.5 % en marzo y abril, frente a un 0.3 % entre
#   meses de `train`.
#
# En la carretera: marzo trae otra manera de ir por la vía libre, pero cada cuello deja pasar lo mismo que en enero.
#
# Para la red, que aprendió solo de `train`, el nivel nuevo era ruido: seguía el 7 % del salto. Dejó de serlo cuando el
# lab la llevó al nivel de cada tramo con lo publicado del mes (D29). Para la física, la ley de la cola no había
# cambiado. Eso es lo que mide la sección siguiente.
#
# ## 4. La física explica lo que la red encontró
#
# La pregunta de la sección 2, dicha con física: **¿a qué velocidad va una cola?** En el capítulo 2, el flujo de una
# cola caía exacto sobre la rama congestionada del triángulo, $q = w\,(k_{jam} - k)$. Y en el capítulo 4, una cola
# lleva el flujo que le deja pasar su cuello: su descarga $q_d$. Juntando las dos, la densidad de la cola es
# $k = k_{jam} - q_d/w$ y su velocidad
#
# $$v^* = \frac{q_d}{k_{jam} - q_d/w}.$$
#
# Si cada cuello descarga siempre lo mismo (sección 3), cada uno fija **una** velocidad de cola. Una carretera con unos
# pocos cuellos activos tendría entonces unos pocos niveles lentos, que es lo que encontró la mezcla. Esta es la
# condición 3 que dejó pendiente D1. Antes de medir se escribieron tres predicciones (D33):
#
# 1. en ≥ 70 % de los cuellos habituales de `train`, la velocidad mediana del tramo de cabeza, mientras es cabeza de
#    cola, queda a ≤ 5 km/h de $v^*$;
# 2. lo mismo en marzo y en abril, **con la descarga de `train`**: la física predice un mes que no vio;
# 3. en `D12_I5_N`, cada nivel lento de la mezcla (peso ≥ 0.05) cae a ≤ 5 km/h del $v^*$ de alguno de los tres cuellos
#    con más cola.

# %%
TOL = 5.0
CAB["error"] = CAB.v_obs - CAB.v_star
pred = []
for g in ("train", "marzo", "abril"):
    x = CAB[(CAB.grupo == g) & (CAB.n >= (MIN_N if g == "train" else 5))].dropna(subset=["v_obs"])
    pred.append({"grupo": g, "cuellos": len(x), "a ≤ 5 km/h": (x.error.abs() <= TOL).mean(),
                 "error mediano (km/h)": x.error.median(), "|error| mediano (km/h)": x.error.abs().median()})
PRED = pd.DataFrame(pred).set_index("grupo")
print(PRED.round(3).to_string())
print(f"\nPredicción 1 (train ≥ 70 %): {'cumplida' if PRED.loc['train', 'a ≤ 5 km/h'] >= 0.7 else 'no'}")
print(f"Predicción 2 (marzo y abril ≥ 70 %): {'cumplida' if (PRED.loc[['marzo', 'abril'], 'a ≤ 5 km/h'] >= 0.7).all() else 'no'}")

# %%
top = CAB[(CAB.panel == P) & (CAB.grupo == "train")].sort_values("n_train", ascending=False).head(3)
top.insert(0, "cuello", [1, 2, 3])
lentos = G_tr[G_tr["media (km/h)"] < 75].copy()
lentos["peso dentro de lo lento"] = lentos.peso / lentos.peso.sum()
lentos["distancia al v* más cercano (km/h)"] = [float(np.min(np.abs(top.v_star.to_numpy() - m))) for m in lentos["media (km/h)"]]
print(f"los tres cuellos con más cola en {P} (n_train: veces cabeza de cola en train):\n"
      + top[["cuello", "n_train", "descarga", "v_star", "v_obs"]].round(1).to_string(index=False))
print("\nniveles lentos de la mezcla:\n" + lentos.round(2).to_string(index=False))
escrita = lentos[lentos.peso >= 0.05]
print("\nPredicción 3, como se escribió (peso ≥ 0.05 sobre todas las lecturas): "
      + ("no se puede evaluar, ningún nivel lento llega" if escrita.empty else
         "cumplida" if (escrita["distancia al v* más cercano (km/h)"] <= TOL).all() else "no"))
d1 = lentos[lentos["peso dentro de lo lento"] >= 0.05]
print("Leída como D1, con el peso dentro de lo lento (a posteriori): "
      + ("cumplida" if (d1["distancia al v* más cercano (km/h)"] <= TOL).all() else "no"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
x = np.linspace(5, 90, 400)
bins = np.arange(5, 91, 1.5)
h, _ = np.histogram(s_tr, bins=bins)
h = h / (len(s_tr) * 1.5)  # densidad sobre todas las lecturas, como los pesos de la mezcla
ax.bar(bins[:-1], h, width=1.5, align="edge", color=viz.MISSING, alpha=0.8, lw=0)
for _, g in G_tr[G_tr["media (km/h)"] < 75].iterrows():
    y = g.peso * np.exp(-0.5 * ((x - g["media (km/h)"]) / g["ancho (km/h)"]) ** 2) / (g["ancho (km/h)"] * np.sqrt(2 * np.pi))
    ax.plot(x, y, color=viz.SERIES[0], lw=1.4)
ax.set_ylim(0, 1.3 * h[bins[:-1] < 75].max())
for k, (_, r) in enumerate(top.iterrows()):
    ax.axvline(r.v_star, color=viz.SERIES[1], lw=1.2, ls="--")
    ax.text(r.v_star + 0.6, ax.get_ylim()[1] * (0.93 - 0.08 * k), f"v* cuello {k + 1}", fontsize=8, color=viz.SERIES[1])
ax.set_xlabel("velocidad (km/h); por encima de 90, el flujo libre, fuera del gráfico")
ax.set_yticks([])
ax.set_title(f"{P}: las campanas lentas que encuentra la mezcla (azul)\ny la velocidad que da el triángulo a sus tres "
             "cuellos con más cola", loc="left", fontsize=10)
ax = axes[1]
for g, mk in (("train", "o"), ("marzo", "s"), ("abril", "^")):
    y = CAB[(CAB.grupo == g) & (CAB.n >= (MIN_N if g == "train" else 5))]
    ax.scatter(y.v_star, y.v_obs, s=14, marker=mk, alpha=0.7, lw=0,
               color={"train": viz.INK2, "marzo": viz.SERIES[1], "abril": viz.SERIES[2]}[g], label=g)
lim = [0, 80]
ax.plot(lim, lim, color=viz.INK, lw=0.8)
ax.fill_between(lim, [l - TOL for l in lim], [l + TOL for l in lim], color=viz.SERIES[0], alpha=0.08, lw=0)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("v* del triángulo con la descarga de train (km/h)")
ax.set_ylabel("velocidad medida en la cabeza de la cola (km/h)")
ax.set_title("Cada cuello de los diez corredores: lo medido frente al triángulo", loc="left", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="upper left")
viz.nota(fig, "Banda azul: ±5 km/h. v* = q_d / (k_jam − q_d / w) con el triángulo publicado del tramo de cabeza y la descarga "
              "del cuello medida en train. Marzo y abril: cuellos que fueron cabeza ≥ 5 veces en lo publicado.")
CS.guardar(fig, "cap9-niveles")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **Predicciones 1 y 2, cumplidas.**
#   - En el 92 % de los 237 cuellos habituales, la cabeza de la cola va a menos de 5 km/h de lo que da el triángulo con
#     la descarga del cuello. El error típico es de 0.7 km/h.
#   - En marzo y en abril, con la descarga de `train`, el 95 y el 90 %. La física predice a qué velocidad irá una cola
#     en un mes que no vio.
#   - No es una sorpresa completa después del capítulo 2, donde el flujo de una cola caía sobre la rama congestionada.
#     Lo nuevo es que ese flujo es el de su cuello, y que con eso basta para fijar un nivel.
# - **Predicción 3, mal planteada.** Pedía peso ≥ 0.05 sobre todas las lecturas, y en este corredor la cola es el 6 % de
#   ellas, así que ningún nivel lento llega (0.03, 0.02 y 0.01). Tal como se escribió, no se puede evaluar.
#   - Leída como en D1, con los pesos dentro de lo lento, tampoco se cumple. La campana ancha de 66 km/h no es de ningún
#     cuello: es el paso entre cola y libre.
#   - Las dos estrechas sí caen cerca: la de 24.4 km/h, a 3.2 del cuello 3, y la de 42.6, a 2.7 del cuello 1.
#   - Los tres cuellos descargan casi lo mismo (6,250–6,310 veh/h) y aun así fijan velocidades distintas: lo que cambia
#     es el triángulo de su tramo de cabeza.
#   - El histograma lo deja ver mejor que la mezcla: tiene picos finos justo en las tres $v^*$ (17.7, 27.5 y 40 km/h).
#     La mezcla, con solo seis campanas para todo el corredor, junta las dos primeras en una ancha de 24 km/h.
#   - Todo esto es lectura, no examen: se miró después de saber el resultado.
#
# En la carretera: **una cola va a la velocidad que le deja su cuello.** Los niveles que la mezcla encontró a ciegas
# son cuellos vistos a través del triángulo. Y no cambian de mes porque la descarga no cambia.
#
# Es la condición 3 de estado emergente: se cumple en cada cuello, aunque la prueba del corredor estaba mal escrita. El mundo de los datos encontró el patrón; el
# de la física dijo qué era.
#
# ## 5. Dónde gana cada uno, y qué sale de juntarlos
#
# El lab escondió otra vez una de cada cinco lecturas publicadas de marzo y abril, con su verdad, y comparó cinco
# maneras de rellenarlas (D31). A cada celda se le dio la **fase** que vivía su detector, leída en lo publicado del
# mismo tramo: libre; denso sin cola cerca; los 30 minutos antes de que llegue la cola; el frente de llegada; el cuerpo
# de la cola; el frente de salida; los 30 minutos después de que se va; y el «para y arranca». Las cinco maneras:
#
# - la **recta** entre la lectura anterior y la siguiente del mismo detector (capítulo 5);
# - el **gemelo solo**: física pura;
# - el **LightGBM de `v18`**, con el gemelo como dato: la versión física;
# - la **U-Net sola**: sin física;
# - **`ds4`**: la mitad de árboles y la mitad de U-Net.
#
# El cálculo entero tarda unos minutos y reentrena modelos, así que aquí se cargan sus resultados, guardados en `results/`.

# %%
FASES = ["free", "dense", "before", "arrival", "body", "departure", "after", "stop_and_go"]
NOMBRE = {"free": "libre", "dense": "denso, sin cola cerca", "before": "30 min antes de la cola", "arrival": "frente de llegada",
          "body": "cuerpo de la cola", "departure": "frente de salida", "after": "30 min después", "stop_and_go": "para y arranca"}
BRAZOS = {"line": "recta", "twin": "gemelo solo", "v18": "v18 (física)", "net": "U-Net sola", "ds4": "ds4"}
E = pd.read_csv(RES / "task1_phases.csv")
E = E[E.model.isin(BRAZOS)]
rv = E.pivot_table(index=["month", "phase"], columns="model", values="rmse_speed_kmh").rename_axis(columns=None)
celdas = E[E.model == "ds4"].pivot_table(index="phase", columns="month", values="cells")
tab = rv.xs("2031-03", level="month").reindex(FASES)[list(BRAZOS)].rename(columns=BRAZOS)
tab.insert(0, "celdas", (celdas["2031-03"] / celdas["2031-03"].sum()).reindex(FASES).map("{:.1%}".format))
print("Error de velocidad (km/h) en las celdas re-ocultas de marzo, por fase:\n" + tab.rename(index=NOMBRE).rename_axis(None).round(2).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(FASES))[::-1]
ax = axes[0]
mk = {"line": ("|", viz.INK2), "twin": ("x", viz.SERIES[1]), "v18": ("o", viz.SERIES[3]), "net": ("s", viz.SERIES[6]),
      "ds4": ("D", viz.SERIES[0])}
for b, (m, cl) in mk.items():
    ax.scatter(tab[BRAZOS[b]], y, marker=m, color=cl, s=36, label=BRAZOS[b], zorder=3)
ax.set_xscale("log")
ax.set_xlim(0.9, 160)
ax.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
ax.minorticks_off()
ax.set_yticks(y, [NOMBRE[f] for f in FASES], fontsize=8)
ax.set_xlabel("error de velocidad en marzo (km/h, escala log)")
ax.set_title("Cada manera de rellenar, fase a fase", loc="left", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="center right")
ax = axes[1]
for k, (mes, cl) in enumerate((("2031-03", viz.SERIES[1]), ("2031-04", viz.SERIES[2]))):
    r = (rv.xs(mes, level="month").ds4 / rv.xs(mes, level="month").v18).reindex(FASES)
    ax.barh(y + (0.2 if k == 0 else -0.2), r, height=0.38, color=cl, label={"2031-03": "marzo", "2031-04": "abril"}[mes])
ax.axvline(1, color=viz.INK, lw=0.8)
ax.set_xlim(0.6, 1.05)
ax.set_yticks(y, [])
ax.set_xlabel("error de ds4 / error de v18")
ax.set_title("Dónde se separan: en los bordes de la cola", loc="left", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="lower right")
viz.nota(fig, "D31: el 20 % de lo publicado de marzo y abril, vuelto a ocultar, con su verdad; árboles y redes sin ver lo "
              "re-ocultado. Menos de 1 = ds4 yerra menos que la versión física.")
CS.guardar(fig, "cap9-fases")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **Donde el tráfico se queda en su fase, coinciden.**
#   - En libre, que es el 95 % de las celdas, `ds4` yerra 0.92 veces lo que la versión física.
#   - Dentro de la cola, 0.87–0.94 veces. Ahí la U-Net sola es la que pierde (2.31 frente a 1.98 km/h): la velocidad se
#     queda pegada a su nivel, y los árboles, con las lecturas de alrededor, lo siguen mejor.
# - **Donde cambia de fase, se separan.**
#   - En los 30 minutos antes, en los dos frentes y en los 30 minutos después, `ds4` yerra 0.71–0.82 veces lo de
#     `v18`. Son el 1.1 % de las celdas y el 34 % del error de la versión física.
#   - Todos emborronan el frente: ponen la caída de velocidad a medio camino entre dos lecturas. La red, que ve el
#     corredor entero, lo emborrona la mitad.
# - **El gemelo solo pierde con la recta casi en todo**: en el cuerpo yerra 3.5 veces más. Le gana solo en el frente de
#   salida (22.0 frente a 24.8 km/h) y en el para y arranca.
#
# Con la sección 4 tiene sentido. Cuándo se deshace una cola lo fija la descarga de su cuello, que está medida. Cuándo
# llega una cola a un tramo lo fija lo que llega, que no lo está.
#
# Las colas en curso (Tarea 2) cuentan lo mismo. Para cada tramo de una ventana, lo que hace entre su último dato
# antes de $T$ y los 30 minutos siguientes, y qué fracción de esas celdas marca como cola cada modelo:

# %%
CASOS = {"stays_free": "sigue libre", "queue_arrives": "la cola llega", "queue_stays": "la cola sigue", "queue_leaves": "la cola se va"}
K = pd.read_csv(RES / "task2_cases.csv").set_index("case").loc[list(CASOS)].rename(index=CASOS)
print(pd.DataFrame({"celdas": K["share"].map("{:.1%}".format), "marca la versión física": K.marked_v18.map("{:.1%}".format),
                    "marca la red": K.marked_net.map("{:.1%}".format)}).rename_axis(None).to_string())

# %% [markdown]
# **Lectura.** Es el mismo patrón que en la Tarea 1: la diferencia está en los bordes.
#
# - Donde la cola sigue, las dos marcan el 98 %.
# - Cuando la cola llega a un tramo nuevo, la red lo ve el 74 % de las veces y la versión física, el 46 %.
# - Cuando la cola se va, la red sigue marcando cola donde ya no hay el 22 % de las veces; la física, el 40 %.
#
# El nacimiento de una cola nueva no lo separa nadie: ninguna de las dos sabe la demanda que llegará (capítulo 8, muro
# 1).
#
# ### Juntarlos
#
# La mejor versión no es ninguno de los dos mundos solo. Tres cosas se aprendieron al juntarlos:
#
# **La red necesitó física para puntuar la conservación.** La Tarea 3 juzga si los coches se conservan de un tramo al
# siguiente, y eso depende de la densidad $k = q/v$. La primera U-Net aprendía $v$ y $q$ por separado; a baja
# velocidad, un error pequeño en $v$ se dispara en $q/v$. Cuando se le añadió la densidad a lo que debe acertar (D26), y
# se mezcló a medias con los árboles, pasó esto (febrero, el mes reservado de `train`):

# %%
d26 = pd.DataFrame([
    ("árboles (D23)", 0.94373, 0.74392),
    ("U-Net sola, solo v y q (D3)", 0.94172, 0.68405),
    ("U-Net ×3 sola, con la densidad (D26)", 0.94684, 0.73683),
    ("mitad árboles, mitad U-Net con densidad (D26)", 0.94798, 0.75178),
], columns=["modelo", "S_state (reconstrucción)", "S_physics (conservación)"]).set_index("modelo")
d26["0.35·S_state + 0.15·S_physics"] = 0.35 * d26.iloc[:, 0] + 0.15 * d26.iloc[:, 1]
d26.round(5)

# %% [markdown]
# **Lectura.**
#
# - Sola y sin densidad, la red reconstruye casi como los árboles, pero conserva mucho peor: `S_physics` 0.684 frente a
#   0.744.
# - Con la densidad en lo que debe acertar, empata con los árboles en la parte de la Tarea 1.
# - Juntas, a medias, suben +0.0027 sobre cualquiera de las dos. Lo que hace bien la red (los bordes) y lo que hacen
#   bien los árboles (el cuerpo y la conservación) no se pisan.
#
# **El gemelo había acertado el parámetro y fallado la estructura** (D32). Marzo y abril traían otra capacidad por
# tramo (sección 3), así que el lab recalibró el gemelo con lo publicado de cada mes. La historia predecía que mejoraría
# en el frente de salida, que es donde manda la descarga. Mejoró, pero en otro sitio y por otra razón:

# %%
E32 = pd.read_csv(RES / "task1_phases_twin.csv")
r32 = E32.pivot_table(index=["month", "phase"], columns="model", values="rmse_speed_kmh").rename_axis(columns=None)
d32 = pd.DataFrame({f"{n}, {m}": (r32.xs(mes, level="month")[b] / r32.xs(mes, level="month").twin_train).reindex(FASES)
                    for b, n in (("twin_month", "descargas del mes"), ("twin_fewer", "menos cuellos, los de train"))
                    for mes, m in (("2031-03", "marzo"), ("2031-04", "abril"))}).rename(index=NOMBRE).rename_axis(None)
print("Error del gemelo frente al gemelo de train (menos de 1 = mejora):\n" + d32.round(3).to_string())

# %% [markdown]
# **Lectura.** El gemelo recalibrado con el mes yerra un 11–16 % menos en el cuerpo de la cola, pero apenas cambia en
# el frente de salida. Y la mejora no es del mes: quedarse con tantos cuellos como deja ver el mes, elegidos entre los
# más frecuentes de `train`, da lo mismo. Al gemelo le sobraban cuellos que casi nunca se activan, y cada uno fabricaba
# colas que no había. La descarga era correcta (sección 3); lo que fallaba era **en qué cuellos creer**.
#
# **Cada uno puso lo suyo.** `ds4` es la mitad de árboles, que leen las lecturas de alrededor y aprenden de lo
# publicado del propio mes, y la mitad de U-Net, que ve el corredor entero. Dentro de la cola manda el lado de los
# árboles; en los bordes, el de la red. Asignar a cada fase su modelo ganaría poco: en los bordes, la red sola yerra
# solo entre un 0 y un 7 % menos que la mezcla, y los bordes son el 1 % de las celdas.

# %% [markdown]
# ## 6. El final: lo que dijo abril
#
# La competición cerró el 7 de noviembre de 2026. La clasificación final no usa marzo sino **abril**, cuyas notas nadie
# había visto. Antes del cierre, el lab dejó escrito lo que esperaba de `ds4`: entre 0.868 y 0.870, con un margen de
# ±0.025.
#
# Kaggle deja seguir subiendo versiones después del cierre. Esas notas **no cuentan**, y el puesto que llevan es
# imaginario: el que habría tenido esa nota contra una clasificación ya congelada, en la que los demás no mejoran. Sirven
# para otra cosa: saber qué le faltaba al lab. Las ideas de `ds5` y `ds7` salen de lo que otros equipos contaron al
# terminar.

# %%
finales = pd.DataFrame([
    ("v18", 0.85728, 0.85955, 270, "la versión física"),
    ("ds1", 0.86325, 0.86669, 135, "las colas en curso, con la red del corredor"),
    ("ds2", 0.86516, 0.86859, 126, "la Tarea 1 con árboles más hondos"),
    ("ds4", 0.86707, 0.87022, 117, "la Tarea 1 a medias, árboles y U-Net: LA FINAL"),
    ("ds5", 0.87206, 0.87440, 94, "la red de colas aprende solo de ventanas como las que se preguntan"),
    ("ds7", 0.87599, 0.87896, 74, "en la Tarea 1, una red que recorre el día de ida y de vuelta (GRU)"),
    ("ds8", 0.87649, 0.87988, 73, "la GRU sola, sin árboles"),
    ("ds9", 0.87798, 0.88102, 69, "los árboles vuelven, solo donde el corredor entero se apaga"),
], columns=["versión", "público (marzo)", "final (abril)", "puesto", "qué cambió"])
finales["cuenta"] = ["sí"] * 4 + ["no: tardía"] * 4
print(finales.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

# %%
fig, ax = plt.subplots(figsize=(11, 3.9))
x = np.arange(len(finales))
ax.plot(x, finales["público (marzo)"], color=viz.INK2, marker="o", ms=4, lw=1, ls=":", label="público (marzo)")
ax.plot(x[:4], finales["final (abril)"][:4], color=viz.SERIES[0], marker="o", ms=7, lw=2, label="final (abril), antes del cierre")
ax.plot(x[4:], finales["final (abril)"][4:], color=viz.SERIES[0], marker="o", ms=7, lw=2, mfc=viz.SURFACE,
        label="abril, subida tardía: no cuenta")
for i, r in finales.iterrows():
    ax.text(i, r["final (abril)"] + 0.0016, f"{r['final (abril)']:.3f}\n{r.puesto}.º", ha="center", fontsize=8,
            fontweight="bold" if r.versión == "ds4" else "normal", color=viz.INK)
ax.axvline(3.5, color=viz.SERIES[1], lw=1, ls="--")
ax.text(3.55, 0.8565, "cierre: 7 de noviembre", fontsize=8, color=viz.SERIES[1])
ax.set_xticks(x, finales.versión)
ax.set_ylim(0.855, 0.888)
ax.set_ylabel("puntuación (S_total)")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("La nota final, y lo que faltaba", loc="left")
viz.nota(fig, "Puesto entre 802 equipos con la nota de abril. A la derecha de la raya, el puesto es imaginario: la "
              "clasificación ya estaba congelada.")
CS.guardar(fig, "cap9-final")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **El resultado que cuenta es 0.87022, puesto 117 de 802**, con `ds4`. Cayó dentro de lo escrito. La versión física
#   sola, con 0.85955, habría quedado 270.ª. De una a otra hay +0.0107 en abril y +0.0098 en marzo: lo aprendido valió en
#   un mes nuevo.
# - **Lo que faltaba no era un modelo más grande, sino mirar mejor qué se pregunta.**
#   - **Con qué colas se aprende** (`ds5`, +0.0042). La competición solo pregunta por colas en curso que están a punto de
#     cambiar. La mitad de las ventanas con las que aprendía la red (el 51.5 %) eran colas estables, que nunca se
#     preguntan, y de ellas aprendía que las colas siguen como están. La idea es del
#     [equipo del puesto 83](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/residual-gbdt-ensemble-physics-post-processing-an).
#   - **Cómo se recorre el día** (`ds7`, +0.0046). Una GRU que recorre cada tramo de la madrugada a la noche y de vuelta,
#     y que en cada pasada escucha a los vecinos. Es más pequeña que la U-Net (0.58 millones de pesos frente a 4.4), y
#     tiene la forma del filtro y el suavizado del gemelo (capítulo 5), aprendida de los datos. La idea es del [puesto 24](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/24th-place-solution-bidirectional-gru-ensembles-a).
#   - **Dónde se apaga todo** (`ds8` y `ds9`, +0.0021 entre las dos). En cada ventana de la Tarea 2, el corredor entero
#     deja de publicarse 90 minutos, y ahí cae el 1.9 % de lo que puntúa la Tarea 1. Fuera de esos apagones, la GRU va
#     mejor sola; dentro, donde nadie ve nada, se equivoca menos el promedio con los árboles. Estaba en la documentación
#     del organizador desde el primer día.
# - **En el nacimiento de las colas, nada: 0.** De `v18` a `ds9` hay +0.0215, más o menos la mitad de las colas en curso
#   (+0.0113) y la mitad de la Tarea 1 (+0.0102). Pero ese muro no era del todo un muro: el
#   [puesto 8](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/writeups/8th-place-solution-per-month-masked-u-net-and-per)
#   dice sacar 0.83 de IoU donde el lab se quedó en ≈ 0.73. El lab no sabe todavía qué vio ese equipo.

# %% [markdown]
# ## Lo que te llevas
#
# - **La física pone lo que no cambia; los datos, lo que no se ve.** La conservación, el triángulo y la descarga de cada
#   cuello valen también en meses que nadie vio. Lo que llega a la carretera cada día no se mide, y ahí un modelo
#   entrenado lee las huellas que deja en el corredor.
# - **Con la causa medida, basta el cálculo.** Una cola va a la velocidad que le deja su cuello: el triángulo y una
#   descarga la predicen con un error típico de 0.7 km/h en los meses de `train`, y de 0.8 y 1.2 en marzo y abril, que no
#   había visto. Para eso no hace falta una red.
# - **Con la causa oculta, gana el modelo entrenado.** Dónde está el borde de una cola depende de lo que llega. La red,
#   que ve el corredor entero, lo sitúa mejor que el gemelo calibrado.
# - **Un patrón que sale de los datos se vuelve conocimiento cuando la física lo explica.** Los niveles lentos eran
#   números de una mezcla de gaussianas; con el triángulo, son cuellos.
# - **Juntarlos pide ceder por los dos lados.** La red necesitó la densidad para conservar coches, y el gemelo necesitó
#   que los datos le dijeran en qué cuellos no creer.
# - **Antes de mejorar el modelo, hay que saber qué se pregunta.** La mitad de lo que faltaba no estaba en la red, sino en
#   qué colas se le enseñaban y en qué celdas se le puntuaba.
#
# ## Para pensar
#
# 1. La red encontró hacia dónde viaja la información en una cola, pero no a qué velocidad (la $w$ del capítulo 2).
#    ¿Qué le darías para que la encontrara: más datos, otra arquitectura o la ecuación?
# 2. En marzo cambió el nivel libre de cada tramo y no la descarga de los cuellos. Si fueras el simulador, ¿qué
#    parámetro habrías tocado para conseguir eso? (Pista: mira qué rama del triángulo depende de qué parámetro.)
# 3. Piensa en otro sistema que conozcas: el clima, una epidemia, un mercado. ¿Qué parte tiene una ley que no cambia y
#    qué parte depende de algo que no se mide? ¿Dónde usarías ecuaciones y dónde un modelo entrenado?
