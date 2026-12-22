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
# # El tráfico con datos · 1. La carretera y sus datos
#
# Antes de cualquier ecuación, hay que saber qué se mide. En este capítulo:
#
# 1. qué entrega un detector cada 5 minutos, y por qué con eso basta para hablar de densidad;
# 2. cómo se ve un día entero de un corredor en un **mapa espacio-tiempo**, y cómo se ve una cola en él;
# 3. cuándo y cómo faltan datos: los que pierde el detector y los que Kaggle borra a propósito;
# 4. dos rasgos de estos datos que guiarán toda la serie: la velocidad es **bimodal** (o se va libre o se va en
#    cola) y el ruido de lectura es pequeño.
#
# El corredor de ejemplo es `D12_I5_N`, la I-5 hacia el norte en Orange County: 72.6 km en 258 tramos. El día es el
# jueves 13 de junio de 2030, elegido por el lab como un día típico.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)
PANEL, FECHA = "D12_I5_N", "2030-06-13"
D = CS.dia(PANEL, FECHA)
H = np.arange(288) / 12  # hora de cada lectura
print(f"{PANEL}, {FECHA}: {len(D['links'])} tramos, de {D['bordes'][0]:.1f} a {D['bordes'][-1]:.1f} km; "
      f"régimen de borrado {D['regimen']}")

# %% [markdown]
# ## 1. Qué mide un detector
#
# Bajo el asfalto de cada tramo hay una espira magnética: un lazo de cable que nota cuándo tiene un coche encima.
# El detector no guarda cada coche; cada 5 minutos entrega un resumen:
#
# - **flujo** $q$: cuántos coches pasaron, expresado por hora (si pasaron 150 en 5 min, $q = 1{,}800$ veh/h);
# - **velocidad media** $v$, en km/h;
# - **ocupación**: la fracción del tiempo que el lazo estuvo cubierto por algún coche.
#
# Con flujo y velocidad se obtiene la tercera magnitud del tráfico, la **densidad** $k$: cuántos coches hay por
# kilómetro de vía en un instante. Si por un punto pasan 1,800 coches por hora y cada uno va a 90 km/h, en un
# kilómetro de vía caben los coches que pasan en el tiempo que se tarda en recorrerlo, $1/90$ h:
#
# $$k = \frac{q}{v} = \frac{1800\ \text{veh/h}}{90\ \text{km/h}} = 20\ \text{veh/km}.$$
#
# Es la relación $q = k\,v$ (Lighthill y Whitham 1955, ecs. 1–4, p. 10): el flujo es cuántos hay por kilómetro por lo rápido que van. El capítulo 2 la convierte en la ecuación de
# estado de la carretera.
#
# Veamos un día entero en dos detectores: uno en la cola más larga de la tarde y otro que nunca se atasca.

# %%
cola = (D["v"] <= datos.QUEUE_RATIO * D["vf"][:, None]) & D["elig"]
i_cola = int(np.argmax(cola.sum(1)))                       # el tramo con más lecturas en cola ese día
libres = np.flatnonzero((cola.sum(1) == 0) & (D["elig"].mean(1) > 0.7) & (D["L"] > 0.2))
i_libre = int(libres[np.argmin(np.abs(D["mp"][libres] - (D["mp"][i_cola] - 15)))])  # uno libre, 15 km antes
print(f"en cola:  {D['links'][i_cola]} (km {D['mp'][i_cola]:.1f}, {D['carriles'][i_cola]:.0f} carriles), "
      f"{cola[i_cola].sum()} lecturas en cola")
print(f"libre:    {D['links'][i_libre]} (km {D['mp'][i_libre]:.1f}, {D['carriles'][i_libre]:.0f} carriles)")

fig, axes = plt.subplots(3, 1, figsize=(11, 7.4), sharex=True)
for i, col, etq in ((i_libre, viz.SERIES[0], "libre"), (i_cola, viz.SERIES[1], "en la cola de la tarde")):
    ok = D["elig"][i]
    n = D["carriles"][i]
    for ax, x, unidad in ((axes[0], D["q"][i] / n, "flujo q (veh/h/carril)"), (axes[1], D["v"][i], "velocidad v (km/h)"),
                          (axes[2], D["k"][i] / n, "densidad k = q/v (veh/km/carril)")):
        ax.plot(H, np.where(ok, x, np.nan), color=col, label=f"{D['links'][i]}, km {D['mp'][i]:.1f} ({etq})")
        ax.set_ylabel(unidad)
axes[1].axhline(datos.QUEUE_RATIO * D["vf"][i_cola], color=viz.INK2, lw=0.8, ls="--")
axes[1].text(0.2, datos.QUEUE_RATIO * D["vf"][i_cola] + 3, "umbral de cola: 0.6·v_f", fontsize=7, color=viz.INK2)
axes[0].legend(loc="upper left")
axes[2].set_xlabel("hora del día")
axes[2].set_xticks(range(0, 25, 3))
axes[0].set_title(f"Un día en dos detectores de {PANEL} ({FECHA})", loc="left")
viz.nota(fig, "Solo lecturas fiables (is_score_eligible); los huecos son lecturas perdidas. Flujo y densidad, por carril.")
CS.guardar(fig, "cap1-dos-detectores")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **El detector libre** (azul) dibuja el día de la ciudad: casi nadie de madrugada, subida a partir de las 5, y
#   una meseta de 1,000–1,300 coches por hora y carril hasta la noche. Su velocidad casi no se mueve: con poco o
#   mucho tráfico se va a la velocidad libre, ~118 km/h.
# - **El detector en cola** (naranja) cuenta otra historia. Por la tarde su velocidad se desploma por debajo de
#   la mitad de la libre, y su densidad se dispara. Pero su flujo **no** sube: se queda clavado durante horas.
#   Es lo que deja pasar el cuello de botella que tiene delante; los coches siguen llegando, pero solo pasan los
#   que el cuello deja salir: unos 1,250 por hora y carril. Justo antes de que le llegue la cola, hacia las 13:30,
#   llegaron a pasar ~1,550: más de los que el cuello deja salir. Por eso se formó la cola.
# - Esa es la primera lección del tráfico: **mucha densidad no significa mucho flujo**. Pasado un punto, más coches
#   apretados pasan más despacio, y por hora pasan menos o los mismos.
#
# ## 2. Un día entero: el mapa espacio-tiempo
#
# Para ver el corredor entero se pinta cada lectura como un rectángulo: el tiempo en horizontal, la posición en
# vertical (los kilómetros reales, de donde vienen los coches abajo a donde van arriba). El color es la **pérdida de
# velocidad** $1 - v/v_f$: claro si se va libre y oscuro si se va despacio. La convención del lab: un tramo está
# **en cola** si $v \le 0.6\,v_f$, es decir, si pierde el 40 % o más.
#
# Con la posición en kilómetros, la **pendiente** de cualquier franja del mapa es una velocidad: lo que avanza en
# km dividido entre lo que tarda en horas.

# %%
perdida = np.where(D["elig"], 1 - D["v"] / D["vf"][:, None], np.nan)
fig = plt.figure(figsize=(11, 8.2))
ax = fig.add_axes([0.08, 0.3, 0.9, 0.6])
im = CS.espacio_tiempo_km(ax, perdida, D["bordes"])
ax.set_xlabel("")
ax.set_title(f"{PANEL}, {FECHA}: pérdida de velocidad 1 − v/v_f (oscuro = cola)", loc="left")
viz.barra_color(fig, im, [0.08, 0.95, 0.3, 0.012], ticks=[0, 0.2, 0.4, 0.6, 0.8],
                titulo="0.4 = umbral de cola; gris = lectura no fiable", marca=0.4)
# la cola principal: cabeza (su extremo de aguas abajo) y final (el de aguas arriba), cada 5 minutos
zona = (D["mp"] > 50) & (D["mp"] < 70)
cab, fin, largo = np.full(288, np.nan), np.full(288, np.nan), np.full(288, np.nan)
for t in range(288):
    en = np.flatnonzero(cola[:, t] & zona)
    if len(en) >= 2:
        cab[t], fin[t] = D["bordes"][en.max() + 1], D["mp"][en.min()]
        largo[t] = cab[t] - fin[t]
ax.plot(H + 2.5 / 60, cab, color=viz.SERIES[1], lw=1.0, label="cabeza de la cola")
ax.plot(H + 2.5 / 60, fin, color=viz.SERIES[2], lw=1.0, label="final de la cola")
ax.legend(loc="lower left", frameon=True)
ax2 = fig.add_axes([0.08, 0.07, 0.9, 0.16], sharex=ax)
ax2.plot(H + 2.5 / 60, largo, color=viz.INK2)
ax2.set_ylabel("largo (km)")
ax2.set_xlabel("hora del día")
ax2.set_xticks(range(0, 25, 3))
ax2.set_title("largo de la cola principal", loc="left", fontsize=10)
CS.guardar(fig, "cap1-espacio-tiempo")
plt.show()
nace = H[np.flatnonzero(np.isfinite(largo))[0]]
t_max = int(np.nanargmax(largo))
print(f"en cola ese día: {cola.sum() / D['elig'].sum():.1%} de las lecturas fiables")
print(f"cola principal: nace a las {int(nace)}:{round(60 * (nace % 1)):02d}; máximo {np.nanmax(largo):.1f} km a las "
      f"{int(H[t_max])}:{round(60 * (H[t_max] % 1)):02d}; cabeza entre km {np.nanmin(cab):.1f} y {np.nanmax(cab):.1f}")

# %% [markdown]
# **Lectura.**
#
# - El día es casi todo claro: **la autopista va libre la mayor parte del tiempo y en la mayor parte del espacio**.
#   Ese día, solo un 3 % de las lecturas fiables está en cola.
# - Por la tarde aparecen **dos colas**, con la forma triangular típica. Cada una tiene:
#   - una **cabeza** (naranja) casi quieta: el sitio donde los coches salen de la cola y vuelven a acelerar. Está
#     justo antes de un cuello de botella, un tramo que deja pasar menos coches que los anteriores;
#   - un **final** (verde) que se mueve: baja (hacia kilómetros menores, contra el tráfico) mientras la cola crece,
#     y sube cuando se deshace. La cola crece **hacia atrás**, hacia donde vienen los coches.
# - La cola principal nace hacia las 13:40, llega a medir 13 km hacia las 17:20 y se deshace hacia las 19:00. Su
#   cabeza no se mueve de los km 65–67 en toda la tarde. El panel de abajo da su largo cada 5 minutos: crece durante
#   unas tres horas y media y se deshace en hora y media.
#
# En el capítulo 3 veremos por qué la cabeza se queda quieta y a qué velocidad se mueve el final: es una **onda de
# choque**, y su velocidad sale de contar coches.

# %% [markdown]
# ## 3. Cuándo faltan datos
#
# Hay dos maneras de quedarse sin una lectura.
#
# **El detector parpadea.** Cada lectura trae `pct_observed`, el porcentaje de los 5 minutos en que el detector
# funcionó. El lab la da por **fiable** (`is_score_eligible`) si es al menos el 75 % y trae valores. En todo el
# corredor, alrededor de 1 de cada 4 lecturas no lo es. Pero los huecos son cortos.

# %%
def rachas(ok):
    """Largo (en lecturas) de cada racha de False en cada fila."""
    out = []
    for fila in ~ok:
        d = np.diff(np.r_[0, fila.astype(int), 0])
        out += list(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
    return np.array(out)


huecos = rachas(D["elig"])
print(f"lecturas fiables: {D['elig'].mean():.1%}")
print(f"huecos: {len(huecos):,}; de 1 lectura (5 min): {np.mean(huecos == 1):.0%}; "
      f"de más de 1 hora: {np.mean(huecos > 12):.2%}")

# %% [markdown]
# Tres de cada cuatro huecos (77 %) son de una sola lectura de 5 minutos, y casi ninguno pasa de una hora: **ningún detector está
# roto del todo**. Es un parpadeo homogéneo, igual en los 10 corredores (76.4 % de lecturas fiables).
#
# **Kaggle borra a propósito.** Para la Tarea 1, la competición publica cada día con un porcentaje de las lecturas
# fiables borrado al azar: el 20 % (régimen R1), el 30 % (R2) o el 50 % (R3), según el día. El examen es adivinar lo
# borrado. Así se ve lo que de verdad pasó y lo que se publica de una hora de la cola:

# %%
publicado = np.where(D["pub"] & D["elig"], perdida, np.nan)
borrado = D["elig"] & ~D["pub"]
print(f"régimen {D['regimen']}: borradas {borrado.sum():,} de {D['elig'].sum():,} lecturas fiables "
      f"({borrado.sum() / D['elig'].sum():.1%})")
t0, t1 = int(15.5 * 12), int(17.5 * 12)
sel = (D["mp"] > 48) & (D["mp"] < 70)
b = np.r_[D["mp"][sel], D["mp"][sel][-1] + D["L"][sel][-1]]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, g, tit in ((axes[0], perdida, "lo que pasó (todas las lecturas fiables)"),
                   (axes[1], publicado, f"lo que se publica (régimen {D['regimen']})")):
    im = CS.espacio_tiempo_km(ax, g[sel, t0:t1], b, h0=t0 / 12)
    ax.set_title(tit, loc="left", fontsize=10)
axes[1].set_ylabel("")
for ax in axes:
    CS.eje_horas(ax, 0.5)
fig.subplots_adjust(top=0.8, wspace=0.12)
viz.barra_color(fig, im, [0.13, 0.92, 0.25, 0.015], ticks=[0, 0.4, 0.8], titulo="1 − v/v_f; gris = sin dato", marca=0.4)
CS.guardar(fig, "cap1-mascara")
plt.show()

# %% [markdown]
# **Lectura.** A la derecha, cada rectángulo gris es una lectura que no vemos. La cola sigue reconociéndose, pero con
# agujeros, y algunos caen justo en el borde de la cola, donde el tramo pasa de libre a parado. Ahí está lo difícil de
# la Tarea 1 (capítulo 5): dentro de la cola o en tráfico libre, la lectura borrada se parece mucho a las de antes y
# después; en el borde, no.

# %% [markdown]
# ## 4. O se va libre, o se va en cola
#
# Si se juntan todas las velocidades fiables de los nueve meses de `train` del corredor (unos 15 millones de
# lecturas), aparece un rasgo que guiará toda la serie.

# %%
C = datos.cubo_train(PANEL)
rel = (C["v"] / C["vf"][None, :, None])[C["elig"]]
print(f"{rel.size:,} lecturas fiables")
print(f"libre (v ≥ 0.925·v_f): {np.mean(rel >= 0.925):.1%}; en cola (v ≤ 0.6·v_f): {np.mean(rel <= 0.6):.1%}; "
      f"entre 0.65 y 0.925·v_f: {np.mean((rel >= 0.65) & (rel < 0.925)):.2%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(rel, bins=np.arange(0, 1.1, 0.0125), color=viz.SERIES[0])
axes[0].set_yscale("log")
axes[0].axvspan(0.65, 0.925, color=viz.SERIES[1], alpha=0.12, lw=0)
axes[0].axvline(0.6, color=viz.INK, lw=0.8, ls="--")
axes[0].text(0.79, 3e5, "valle:\n0.65–0.925", ha="center", fontsize=8, color=viz.SERIES[1])
axes[0].text(0.585, 3e5, "umbral\nde cola", ha="right", fontsize=7, color=viz.INK2)
axes[0].set_xlabel("velocidad relativa v/v_f")
axes[0].set_ylabel("lecturas (escala log)")
axes[0].set_title("Nueve meses de velocidades: dos montañas", loc="left")
# cuándo hay cola: día de la semana × hora
en_cola = C["elig"] & (C["v"] <= 0.6 * C["vf"][None, :, None])
frac = np.array([[en_cola[C["dow"] == d][:, :, h * 12:(h + 1) * 12].sum() /
                  max(C["elig"][C["dow"] == d][:, :, h * 12:(h + 1) * 12].sum(), 1) for h in range(24)] for d in range(7)])
im = axes[1].imshow(100 * frac, aspect="auto", cmap=viz.SEQ, vmin=0, vmax=np.ceil(100 * frac.max()))
axes[1].set_yticks(range(7), ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"])
axes[1].set_xticks(range(0, 24, 3))
axes[1].set_xlabel("hora del día")
axes[1].grid(False)
axes[1].set_title("% de lecturas en cola", loc="left")
fig.colorbar(im, ax=axes[1], fraction=0.04)
CS.guardar(fig, "cap1-bimodal-horario")
plt.show()
print(f"en cola por la tarde (14–19 h) entre semana: {100 * frac[:5, 14:19].mean():.1f} %; "
      f"en fin de semana: {100 * frac[5:, 14:19].mean():.1f} %; de madrugada (1–5 h): {100 * frac[:, 1:5].mean():.2f} %")

# %% [markdown]
# **Lectura.**
#
# - **La velocidad es bimodal**: una montaña enorme pegada a la velocidad libre (de 0.95 a 1.02 de $v_f$) y otra
#   mucho más pequeña de colas (de 0.15 a 0.45 de $v_f$, con varios picos: cada cuello tiene su propia velocidad de
#   cola). Entre las dos hay un **valle**: entre el 65 % y el 92.5 % de
#   la velocidad libre (unos 75–108 km/h) cae solo el 0.14 % de las lecturas, cuando ese rango es un tercio del eje.
#   Un tramo casi nunca se queda a 90 km/h: o va libre, o va en cola. Por eso da igual dónde se ponga exactamente el
#   umbral de cola entre 0.5 y 0.65: la etiqueta casi no cambia. El capítulo 2 da la explicación física del valle.
# - **Las colas tienen horario.** Se concentran por la tarde (de 14 a 19 h hay cola en el 17 % de las lecturas entre
#   semana) y de madrugada no hay ninguna. En este simulador los fines de semana se atascan *más* que entre semana
#   (24 %); en el tráfico real suele ser al revés. Es una rareza del simulador que hay que tener en cuenta, no un hecho
#   de la carretera.

# %% [markdown]
# ## 5. ¿Cuánto se equivoca un detector?
#
# Toda medida tiene ruido. Para separar el ruido del detector del cambio real del tráfico, el lab usa el
# **variograma**: para lecturas separadas $\ell$ pasos en el mismo tramo,
#
# $$\gamma(\ell) = \tfrac12\,\mathbb{E}\big[(x_{t+\ell} - x_t)^2\big].$$
#
# Si cada lectura es el tráfico real más un ruido independiente de varianza $\sigma^2$, entonces
# $\gamma(\ell) = \sigma^2 + g(\ell)$, donde $g$ es lo que cambia el tráfico real en $\ell$ pasos, con $g(0) = 0$.
# El ruido es lo que queda al extrapolar a $\ell = 0$. Si el tráfico cambia a saltos (como un paseo aleatorio,
# $g(\ell) \propto \ell$), dos puntos bastan: $\sigma^2 = 2\gamma(1) - \gamma(2)$.
#
# Aquí se compara **lo medido** con ese **modelo de medida** (tráfico real más ruido blanco), separando las lecturas
# en libre ($v \ge 0.9\,v_f$) y en cola ($v \le 0.6\,v_f$).

# %%
def variograma(x, estado, l):
    """½·media de (x[t+l] − x[t])² sobre pares fiables del mismo estado, en el mismo tramo y día."""
    ok = estado[:, :, l:] & estado[:, :, :-l]
    d = (x[:, :, l:] - x[:, :, :-l])[ok]
    return 0.5 * np.mean(d.astype(float) ** 2)


rel3 = C["v"] / C["vf"][None, :, None]
filas = []
for nombre, est in (("libre", C["elig"] & (rel3 >= 0.9)), ("en cola", C["elig"] & (rel3 <= 0.6))):
    for magnitud, x in (("velocidad (km/h)", C["v"]), ("flujo (veh/h/carril)", C["q"] / C["lanes"][None, :, None])):
        g1, g2 = variograma(x, est, 1), variograma(x, est, 2)
        filas.append({"estado": nombre, "magnitud": magnitud, "γ(1)": g1, "γ(2)": g2,
                      "σ ruido": np.sqrt(max(2 * g1 - g2, 0)), "cambio real en 5 min": np.sqrt(max(g2 - g1, 0))})
ruido = pd.DataFrame(filas).set_index(["estado", "magnitud"])
ruido.round(1)

# %% [markdown]
# **Lectura.**
#
# - **En libre**, el ruido de velocidad es de alrededor de 1 km/h: el detector es fino. El flujo por carril tiene un
#   ruido de unas pocas decenas de coches por hora, que es lo que cabe esperar al contar coches durante solo 5 minutos.
# - **En cola**, el ruido de velocidad es casi nulo y lo que domina es el **cambio real**: la cola se mueve de verdad
#   de una lectura a otra. Que en cola la velocidad salte mucho no es un detector malo; es la cola.
# - Estos números son la versión de un corredor de lo que el lab midió en los diez (0.8–1.7 km/h y 16–32 veh/h por
#   carril en libre). Ponen un **techo** a cualquier
#   reconstrucción: nadie puede adivinar el ruido. Volverán en el capítulo 5 (el techo de la Tarea 1) y en el 8 (el
#   muro del ruido).
#
# ## Resumen
#
# - Un detector da flujo y velocidad cada 5 minutos; su cociente es la densidad, $k = q/v$.
# - Una cola se ve en el mapa espacio-tiempo como un triángulo oscuro con la cabeza quieta en un cuello y el final
#   moviéndose contra el tráfico. En la cola, el flujo se queda clavado: lo marca el cuello.
# - Faltan datos por dos razones: el parpadeo del detector (huecos cortos, ~1 de cada 4 lecturas) y el borrado de
#   Kaggle (20, 30 o 50 %).
# - La velocidad es bimodal: libre o en cola, con un valle entre 0.65 y 0.925 de la velocidad libre. El ruido de
#   lectura es pequeño: ~1 km/h y ~17 coches por hora y carril en libre.
#
# ## Para pensar
#
# 1. En el mapa espacio-tiempo, ¿cómo se vería un coche concreto que entra en la cola, la atraviesa y sale? ¿Qué
#    pendiente tendría su trayectoria en cada parte? (Pista: la pendiente de la trayectoria es su velocidad.)
# 2. La cabeza de la cola se queda en el mismo kilómetro durante horas, aunque los coches que la forman cambian todo
#    el rato. ¿Qué otros fenómenos conoces en los que un patrón se queda quieto mientras la materia lo atraviesa?
