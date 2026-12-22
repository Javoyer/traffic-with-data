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
# # El tráfico con datos · 7. Los viajes (Tarea 4)
#
# **La pregunta de carretera**: de los coches que pasan por la autopista a la hora punta de la tarde, ¿de dónde vienen y
# a dónde van?
#
# Es la Tarea 4 (peso 0.20), la estimación de la **matriz origen-destino** a partir de conteos (ODME, *origin-destination
# matrix estimation*). Es un problema de álgebra lineal, y tiene una trampa que se ve con tres zonas y dos tramos. En
# este capítulo:
#
# 1. cómo se escribe el problema: conteos = matriz × viajes;
# 2. un ejemplo de pizarra: un viaje largo y dos cortos dan los mismos conteos;
# 3. el corredor real, `D12_I405_S`: 630 viajes posibles y 35 conteos;
# 4. cómo lo resuelve la competición: los conteos más un **prior**;
# 5. el muro: tres soluciones que calcan los conteos y cuentan historias distintas.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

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

viz.estilo("es")
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Conteos = matriz × viajes
#
# El corredor se parte en **zonas**: los extremos y cada grupo de rampas. Un viaje va de una zona de origen a una de
# destino aguas abajo, y en un corredor lineal hay **un solo camino** entre dos zonas. Sea $f_j$ cuántos coches hacen el
# viaje $j$ en la hora punta, y $c_i$ cuántos coches cuenta el detector del tramo $i$. Cada coche se cuenta en todos los
# tramos de su camino, así que
#
# $$c_i = \sum_j A_{ij}\, f_j, \qquad A_{ij} = \begin{cases}1 & \text{si el camino } j \text{ pasa por el tramo } i\\ 0 & \text{si no}\end{cases}$$
#
# o, en forma matricial, $\mathbf{c} = A\,\mathbf{f}$. Es la conservación del capítulo 3, contada por caminos: los coches
# no aparecen ni desaparecen a lo largo de su viaje. $A$ es la **matriz de incidencia** caminos-tramos
# (`path_link_incidence.csv`). La Tarea 4 da $\mathbf{c}$ y pide $\mathbf{f}$.
#
# ## 2. La pizarra: tres zonas, dos tramos
#
# Tres zonas en fila, A, B y C, unidas por dos tramos, AB y BC. Hay tres viajes posibles: A→B, B→C y A→C. Los conteos
# son
#
# $$\begin{pmatrix} c_{AB} \\ c_{BC} \end{pmatrix} = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{pmatrix}
#   \begin{pmatrix} f_{A\to B} \\ f_{B\to C} \\ f_{A\to C} \end{pmatrix}.$$
#
# Dos ecuaciones y tres incógnitas. La matriz tiene rango 2, así que su **núcleo** (los $\mathbf{f}$ con
# $A\mathbf{f} = 0$) tiene dimensión $3 - 2 = 1$:

# %%
A3 = np.array([[1, 0, 1], [0, 1, 1]])
nucleo = null_space(A3)[:, 0]
print("rango de A:", np.linalg.matrix_rank(A3))
print("dirección del núcleo:", np.round(nucleo / nucleo[2], 3), " (A→B, B→C, A→C)")
f1, f2 = np.array([100, 100, 0]), np.array([0, 0, 100])
print("viajes cortos   f =", f1, "→ conteos", A3 @ f1)
print("un viaje largo  f =", f2, "→ conteos", A3 @ f2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
zonas = {"A": 0, "B": 1, "C": 2}
for ax, f, tit in ((axes[0], f1, "100 de A a B y 100 de B a C"), (axes[1], f2, "100 de A a C")):
    ax.plot([0, 2], [0, 0], color=viz.INK2, lw=6, solid_capstyle="round", alpha=0.25)
    for z, x in zonas.items():
        ax.scatter(x, 0, s=200, color=viz.SURFACE, edgecolors=viz.INK, zorder=3)
        ax.text(x, 0, z, ha="center", va="center", fontsize=9, zorder=4)
    for (o, d), fl in zip([("A", "B"), ("B", "C"), ("A", "C")], f):
        if fl > 0:
            x0, x1 = zonas[o], zonas[d]
            ax.add_patch(Arc(((x0 + x1) / 2, 0), x1 - x0, 0.8 * (x1 - x0), theta1=0, theta2=180, color=viz.SERIES[0],
                             lw=fl / 25))
    ax.text(0.5, -0.32, "cuenta 100", ha="center", fontsize=8, color=viz.SERIES[1])
    ax.text(1.5, -0.32, "cuenta 100", ha="center", fontsize=8, color=viz.SERIES[1])
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(-0.5, 1.0)
    ax.axis("off")
    ax.set_title(tit, loc="left", fontsize=10)
viz.suptitulo(fig, "Dos maneras de explicar los mismos conteos", y=1.05)
CS.guardar(fig, "cap7-pizarra")
plt.show()

# %% [markdown]
# Sumar un viaje largo A→C y quitar un viaje corto A→B y otro B→C no cambia **ningún** conteo: el coche que va de A a
# C se cuenta en los dos tramos, igual que los dos que hacían medio camino cada uno. Esa es la dirección del núcleo,
# $(-1, -1, +1)$. **Los conteos de un corredor lineal no distinguen un viaje largo de dos cortos.**
#
# En general, con $n + 1$ zonas en fila y $n$ tramos hay $n(n+1)/2$ viajes posibles y, como mucho, $n$ conteos
# independientes: quedan $n(n-1)/2$ direcciones que los conteos no ven. Con 36 zonas, 595.

# %% [markdown]
# ## 3. El corredor real
#
# `D12_I405_S`, la I-405 hacia el sur en Orange County, es el corredor más pequeño: 36 zonas, 630 viajes posibles
# (uno por par de zonas) y 35 tramos con conteo publicado para la hora punta de la tarde de `train`.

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
km = np.array([sum(largo.get(l, 0.0) for l in s.split(";")) for s in paths.link_seq])  # largo de cada viaje
orden = datos.link_order(P)
mp = orden.set_index("link_id").milepost.reindex(medidos).to_numpy()
print(f"matriz de conteos: {Am.shape[0]} tramos × {Am.shape[1]} viajes; rango {np.linalg.matrix_rank(Am)}; "
      f"dimensión del núcleo {Am.shape[1] - np.linalg.matrix_rank(Am)}")
print(f"el viaje más largo mide {km.max():.1f} km; el corredor, {largo.reindex(orden.link_id).sum():.1f} km")

# %%
fig, ax = plt.subplots(figsize=(11, 3.2))
oo = np.argsort(mp)
recorrido = paths.link_seq.str.split(";").iloc[int(np.argmax(km))]      # el viaje de punta a punta
filas_A = np.argsort([recorrido.index(l) if l in recorrido else 10**6 for l in medidos])
pp = np.lexsort((paths.destination_zone.str.slice(1).astype(int), paths.origin_zone.str.slice(1).astype(int)))
ax.imshow(Am[filas_A][:, pp], aspect="auto", cmap=plt.matplotlib.colors.ListedColormap([viz.SURFACE, viz.SERIES[0]]),
          interpolation="nearest")
ax.set_xlabel("los 630 viajes posibles, ordenados por origen y destino")
ax.set_ylabel("35 tramos con conteo,\nen el orden del recorrido")
ax.grid(False)
ax.set_title("La matriz A de D12_I405_S: azul = el viaje pasa por ese tramo", loc="left", fontsize=10)
CS.guardar(fig, "cap7-matriz")
plt.show()

# %% [markdown]
# Una matriz **ancha**: 35 filas y 630 columnas. Cada bloque es un origen, y dentro de él cada columna es un destino
# más lejano: el viaje pasa por los tramos desde ese origen hasta su destino, y por eso cada bloque es una escalera. Hay 595 combinaciones de viajes que los conteos no ven. Hace falta información de
# fuera.
#
# ## 4. El prior y el ODME de la competición
#
# La competición publica un **prior débil** (`synthetic_weak_prior.csv`): una matriz de viajes aproximada, de una
# fuente externa. Por sí solo no cuadra con los conteos:

# %%
def s_link(f):
    """S_link de la competición: 1 − Σ|A·f − c| / Σ c, en los tramos con conteo."""
    return 1 - np.abs(Am @ f - c).sum() / c.sum()


print(f"prior tal cual: S_link = {s_link(f0):.3f}; carga / conteo (mediana) = {np.median(Am @ f0 / c):.2f}")

# %% [markdown]
# Cargado sobre la red, el prior da en este corredor un 80 % de lo que cuentan los detectores (en otros corredores, de
# 1.6 a 2.5 veces). El ODME de la competición (`build_task4_odme_artifacts.py`)
# busca los viajes que **cuadran con los conteos sin alejarse demasiado del prior**:
#
# $$\min_{\mathbf{f} \ge 0}\ \lVert A\mathbf{f} - \mathbf{c} \rVert^2 + \lambda\,\lVert \mathbf{f} - \mathbf{f}_0 \rVert^2,
#   \qquad \lambda = 0.05.$$
#
# Es un problema de mínimos cuadrados con una **penalización** que lo hace tener solución única: entre todas las
# soluciones que cuadran con los conteos (hay infinitas), elige la más cercana al prior. En el lenguaje del álgebra
# lineal, el prior decide la componente de $\mathbf{f}$ en el núcleo de $A$, que los conteos no pueden fijar. Se resuelve
# apilando las dos condiciones en un sistema más alto y con mínimos cuadrados no negativos (`scipy.optimize.nnls`).

# %%
f_odme = solve(Am, c, f0)
print(f"λ = {REG_LAMBDA}; ODME: S_link = {s_link(f_odme):.4f}; viajes que cambia respecto del prior: "
      f"{np.abs(f_odme - f0).sum() / f0.sum():.0%} del total")

# %% [markdown]
# ## 5. El muro: tres soluciones que calcan los conteos
#
# El lab sospechó que el prior traía **viajes largos de más** (H5): incluso escalado, sobrecargaba el centro del
# corredor, por donde pasan todos los viajes largos. Para probarlo, se deforma el prior hacia viajes más cortos o más
# largos, $f_{0,j}\,e^{-\beta\,(\ell_j - \bar\ell)}$ (con $\ell_j$ el largo del viaje $j$ en km), se reescala para que
# su carga total cuadre con los conteos y se resuelve el mismo ODME.

# %%
sol = {}
for beta, nombre in ((0.1, "prior de viajes cortos (β = +0.1/km)"), (None, "prior publicado"),
                     (-0.1, "prior de viajes largos (β = −0.1/km)")):
    if beta is None:
        base = f0
    else:
        base = f0 * np.exp(-beta * (km - km.mean()))
        base *= c.sum() / (Am @ base).sum()
    sol[nombre] = solve(Am, c, base)
tabla = pd.DataFrame({n: {"S_link": s_link(f), "viajes (coches)": f.sum(), "largo medio del viaje (km)": (f * km).sum() / f.sum(),
                          "viajes de más de 15 km": f[km > 15].sum() / f.sum()} for n, f in sol.items()}).T
tabla.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ax = axes[0]
ax.scatter(mp, c, color=viz.INK, s=14, zorder=4, label="conteos publicados")
for j, (n, f) in enumerate(sol.items()):
    ax.plot(mp[oo], (Am @ f)[oo], color=viz.SERIES[[0, 6, 1][j]], lw=1.4, label=n)
ax.plot(mp[oo], (Am @ f0)[oo], color=viz.INK2, lw=1, ls=":", label="el prior publicado, sin ajustar")
ax.set_xlabel("kilómetro de D12_I405_S")
ax.set_ylabel("coches en la hora punta")
ax.legend(fontsize=7)
ax.set_title("Las tres soluciones cuadran con los conteos", loc="left", fontsize=10)
ax = axes[1]
bins = np.arange(0, km.max() + 2, 2)
for j, (n, f) in enumerate(sol.items()):
    ax.hist(km, bins=bins, weights=f, histtype="step", lw=2, color=viz.SERIES[[0, 6, 1][j]], label=n)
ax.set_xlabel("largo del viaje (km)")
ax.set_ylabel("coches")
ax.set_yscale("log")
ax.legend(fontsize=7)
ax.set_title("…y cuentan historias distintas", loc="left", fontsize=10)
CS.guardar(fig, "cap7-muro")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - Las tres soluciones reproducen los conteos casi exactamente (`S_link` por encima de 0.999): a la izquierda, sus tres
#   líneas se tapan unas a otras sobre los puntos.
# - Pero cuentan historias muy distintas: el viaje medio va de 2.7 a 6.9 km según el prior del que se parta, los viajes
#   de más de 15 km pasan del 6 al 21 %, y hasta el número de viajes cambia (de 72 mil a 28 mil coches): un viaje largo
#   se cuenta en muchos tramos, y muchos cortos, en pocos cada uno. **Los conteos no pueden decidir cuál es la buena.**
#   Decide el prior.
# - Es lo que encontró el lab al probar H5 (descartada en el piloto): ajustando la forma del prior contra los conteos,
#   el ajuste «prefería» siempre el borde de la rejilla, porque unos pocos viajes de punta a punta explican conteos casi
#   uniformes igual de bien que muchos viajes cortos. El óptimo con una rejilla estrecha era un espejismo.
#
# ## 6. Qué mide la competición, y qué aprendió el lab
#
# La nota de la Tarea 4 es $S_{ODME} = 0.45\,S_{od} + 0.25\,S_{link} + 0.15\,S_{dev} + 0.15\,S_{attr}$. Solo $S_{link}$, el ajuste a los conteos, se puede medir con los datos
# publicados; las otras tres partes comparan con los viajes verdaderos, que no se publican en ningún mes. La parte que
# más pesa, $S_{od}$, mide justamente lo que los conteos no ven.
#
# El lab no entrenó nada para esta tarea: lo que falta no está en los datos. Se quedó con el ODME oficial hacia el prior
# del propio mes, que en el leaderboard público saca **0.994**. El prior publicado es bueno; mover el reparto sin una
# forma de medirlo habría sido apostar a ciegas.
#
# Es el **muro de la identificabilidad**: no es que falte precisión o que el modelo sea malo, es que **el dato no
# contiene la respuesta**. Ningún modelo, físico o entrenado, puede sacar de 35 conteos lo que 595 direcciones del
# núcleo dejan libre. Solo información de otro tipo puede: encuestas de viaje, matrículas leídas en dos puntos,
# trazas de GPS, o un prior razonable.
#
# ## Resumen
#
# - Los conteos de los tramos son la matriz de incidencia por los viajes: $\mathbf{c} = A\mathbf{f}$. Es la
#   conservación de coches, contada por caminos.
# - En un corredor lineal, $A$ es ancha y tiene un núcleo enorme: un viaje largo y dos cortos dan los mismos conteos.
# - El ODME de la competición elige, entre las infinitas soluciones, la más cercana al prior. Es el prior, no los
#   conteos, el que decide cómo de largos son los viajes.
#
# ## Para pensar
#
# 1. En el ejemplo de tres zonas, ¿qué conteo adicional (de qué sitio, y de qué tipo) bastaría para que la solución fuera
#    única? Pista: una rampa de salida en B.
# 2. Si en vez de un corredor lineal la red fuera una malla de calles, con varios caminos entre cada par de zonas, ¿el
#    núcleo de $A$ sería más grande o más pequeño? ¿Ayudarían los conteos a decidir por dónde va la gente?
