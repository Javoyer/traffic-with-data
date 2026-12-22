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
# # El tráfico con datos · 0. Cómo leer esta serie
#
# Una autopista es un sistema físico que se puede medir: millones de coches que no aparecen ni desaparecen, que
# frenan cuando la vía se llena y que forman colas que viajan hacia atrás como una onda. Esta serie cuenta ese
# fenómeno con los datos y los resultados de un laboratorio real: el que se montó para la competición de Kaggle
# **2026 IEEE Big Data – Traffic Flow Bench**.
#
# ## La pregunta
#
# **¿Qué tan bien podemos saber lo que pasa en una autopista donde no estamos mirando?** Hay tres sitios donde no
# miramos, y cada uno es una tarea de la competición:
#
# | Dónde no miramos | En la carretera | Tarea de Kaggle | Peso |
# |---|---|---|---:|
# | El presente escondido | un detector no envió su lectura, o Kaggle la borró a propósito | 1 (y 3, que la juzga con la física) | 0.35 + 0.15 |
# | El futuro | qué tramos estarán atascados dentro de 30 minutos | 2 | 0.30 |
# | Los viajes | de dónde vienen y a dónde van los coches | 4 | 0.20 |
#
# ## Para quién es
#
# Para alumnos que empiezan la licenciatura en física, informática o matemáticas. Basta con:
#
# - **cálculo de primer curso**: derivadas y la idea de derivada parcial (el capítulo 3 la explica con una caja de
#   coches);
# - **álgebra lineal básica**: matrices, rango y sistemas con más incógnitas que ecuaciones (capítulo 7);
# - **leer Python** con `numpy`, `pandas` y `matplotlib`. No hace falta escribirlo para seguir la historia.
#
# ## Cómo está hecho cada capítulo
#
# 1. **La carretera**: qué pasa en la autopista, con palabras.
# 2. **La ecuación**: la física que lo describe, explicada para primer curso y citada con su artículo y su página (la lista, en
#    [REFERENCES.md](../../REFERENCES.md)).
# 3. **Lo medido frente a los modelos**: lo que marcan los detectores, lo que da el modelo físico y lo que da un
#    modelo entrenado (un LightGBM), con sus desviaciones. Cada número va atado a una frase de tráfico.
# 4. **Para pensar**: un par de preguntas para quedarse con la idea.
#
# Esta serie **no es el registro científico** del lab. Ese registro, que no es público, tiene una entrada
# por hipótesis, con su criterio de rechazo escrito antes de medir y su veredicto. Aquí se cuenta lo que se aprendió, en orden
# didáctico, y se rehacen en pequeño los cálculos que caben en unos minutos. Cuando un número viene del registro y
# no se recalcula, se dice de qué hipótesis sale, con su código: `H17`, `E6`, `D31`.

# %% [markdown]
# ## El mapa de la serie
#
# | | Capítulo | La idea en una frase |
# |---|---|---|
# | 1 | [La carretera y sus datos](01_carretera_y_datos.ipynb) | Un detector cada pocos cientos de metros resume cada 5 minutos cuántos coches pasaron y a qué velocidad; una cola se ve como un triángulo oscuro en el mapa espacio-tiempo. |
# | 2 | [El diagrama fundamental](02_diagrama_fundamental.ipynb) | A cada densidad le corresponde un flujo: un triángulo con tres números (velocidad libre, capacidad y onda hacia atrás), y los datos lo siguen casi exacto. |
# | 3 | [Conservación y ondas](03_conservacion_y_ondas.ipynb) | Contar coches en una caja da la ecuación de continuidad; con el triángulo salen las ondas, los choques y el modelo de celdas, que se ve nacer, crecer y deshacerse una cola. |
# | 4 | [El gemelo](04_gemelo.ipynb) | El modelo de celdas calibrado con el corredor real: mueve bien el cuerpo de una cola y su cabeza, y falla en el final, que depende de lo que llega. |
# | 5 | [Rellenar lo borrado](05_rellenar_lo_borrado.ipynb) | Para adivinar una lectura borrada gana la estadística; la física aporta el instante en que un frente de cola cruza el detector. |
# | 6 | [Predecir la cola](06_predecir_la_cola.ipynb) | Una cola en curso se predice bien; dónde nace una nueva depende de la demanda que llegará, que no se ve. |
# | 7 | [Los viajes](07_viajes.ipynb) | En una autopista lineal, los conteos no distinguen un viaje largo de dos cortos: es un sistema con más incógnitas que ecuaciones. |
# | 8 | [Dónde se acaba la física](08_donde_se_acaba_la_fisica.ipynb) | La física explica dónde y cómo; tres muros que no son de física (información, ruido e identificabilidad) ponen el techo. |
# | 9 | [Lo mejor de los dos mundos](09_dos_mundos.ipynb) | Una red que no sabe física encuentra niveles de velocidad que el triángulo explica como cuellos; la física pone lo que no cambia y los datos, lo que no se ve. Y el final: puesto 117 de 802, y lo que faltaba. |
#
# El hilo: primero los datos (1), luego la ecuación de estado de la carretera (2) y su dinámica (3); con eso se
# construye un gemelo del corredor real (4), se atacan las tres tareas (5, 6 y 7), se ve lo que la física explica y lo
# que no (8), y se cierra con lo que trajo mirar los datos sin física y lo que sale de juntar los dos mundos (9).

# %% [markdown]
# ## Notación
#
# Toda la serie usa los mismos símbolos:
#
# | Símbolo | Qué es | Unidad | Valor típico en estos datos |
# |---|---|---|---|
# | $k$ | densidad: coches por kilómetro de vía | veh/km | 0–100 por carril |
# | $q$ | flujo: coches que pasan por un punto por hora | veh/h | hasta ~2,100 por carril |
# | $v$ | velocidad media de los coches | km/h | 0–128 |
# | $L$ | longitud de un tramo | km | 0.01–7.8 (mediana 0.23) |
# | $N = k\,L$ | coches dentro de un tramo | veh | |
# | $v_f$ | velocidad libre: la de una vía casi vacía | km/h | 105–128 |
# | $C$ | capacidad: el flujo máximo | veh/h | ~2,100 por carril |
# | $k_c$ | densidad crítica: la de la capacidad | veh/km | ~18 por carril |
# | $k_{jam}$ | densidad de atasco: coches parados, parachoques con parachoques | veh/km | 100 por carril |
# | $w$ | velocidad de la onda congestionada (hacia atrás) | km/h | ~25.6 |
#
# **Sentido**: el tráfico avanza hacia kilómetro (*milepost*) creciente en los 10 corredores. «Aguas arriba» es de
# donde vienen los coches (kilómetros menores); «aguas abajo», hacia donde van.

# %% [markdown]
# ## Cómo ejecutarla
#
# Los cuadernos ya traen sus salidas: se pueden leer sin ejecutar nada.
#
# Para ejecutarlos hacen falta los datos de la competición (12 GB), que no están en este repositorio. El
# [README](../../README.es.md) dice de dónde bajarlos y dónde ponerlos. Después:
#
# ```bash
# uv run jupyter lab
# ```
#
# Cada cuaderno se ejecuta de principio a fin en pocos minutos, con como mucho 4 hilos. Las figuras quedan en
# `figures/es/`. El código que comparten está en `src/`: la simulación de pizarra del capítulo 3, en `curso_sim.py`, y el
# gemelo del corredor real, en `gemelo.py`, `gemelo_t1.py` y `gemelo_t2.py`.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)

# %% [markdown]
# ## Los diez corredores
#
# Son 5 autopistas de California en sus dos sentidos: la I-10, la I-210 y la I-405 en Los Ángeles (distrito 7), y la
# I-5 y la I-405 en Orange County (distrito 12). El tráfico es **simulado**, con un modelo calibrado con detectores
# reales de esas mismas autopistas. Cada corredor está cortado en tramos (*links*), cada uno con un detector, y cada
# tramo trae sus parámetros físicos en `fd_parameters.csv`.
#
# Cuando estos cuadernos dicen corredor, cuello o cola «real», quieren decir los de estos datos, frente a los de la pizarra
# del capítulo 3. No son observaciones de una carretera.

# %%
filas = []
for p in datos.PANELS:
    o = datos.link_order(p)
    fd = datos.network(p)["fd"].set_index("link_id").reindex(o.link_id)
    cap = fd.capacity_vph.to_numpy()
    filas.append({"corredor": p, "tramos": len(o), "km": fd.length_km.sum(), "tramo mediano (m)": 1000 * fd.length_km.median(),
                  "carriles": f"{fd.lanes.min():.0f}–{fd.lanes.max():.0f}",
                  "caídas de capacidad": int(np.sum(cap[1:] < 0.97 * cap[:-1]))})
tabla = pd.DataFrame(filas).set_index("corredor")
print(f"En total: {tabla.tramos.sum():,} tramos y {tabla.km.sum():.0f} km de autopista.")
tabla.round(1)

# %% [markdown]
# En números: 1,583 tramos en unos 535 km de autopista, más 972 rampas de entrada y salida. Los tramos son muy desiguales (de 10 m a 7.8 km),
# porque cada uno va de un detector al siguiente. La última columna cuenta los sitios donde la capacidad publicada
# **cae** más de un 3 % de un tramo al siguiente: un carril que se pierde o una incorporación. Ahí, se verá en el
# capítulo 4, nacen casi todas las colas.

# %%
fig, ax = plt.subplots(figsize=(11, 5.2))
for fila, p in enumerate(datos.PANELS[::-1]):
    o = datos.link_order(p)
    fd = datos.network(p)["fd"].set_index("link_id").reindex(o.link_id)
    mp, L, lanes, cap = o.milepost.to_numpy(), fd.length_km.to_numpy(), fd.lanes.to_numpy(), fd.capacity_vph.to_numpy()
    for i in range(len(mp)):
        h = 0.12 * lanes[i]
        ax.add_patch(Rectangle((mp[i], fila - h / 2), L[i], h, facecolor=viz.BLUE_RAMP[min(int(lanes[i]) + 1, 10)],
                               edgecolor=viz.SURFACE, linewidth=0.3))
    caidas = np.flatnonzero(cap[1:] < 0.97 * cap[:-1]) + 1
    ax.scatter(mp[caidas], np.full(len(caidas), fila + 0.5), marker="v", s=10, color=viz.SERIES[1], linewidths=0)
ax.set_yticks(range(len(datos.PANELS)), datos.PANELS[::-1])
ax.set_xlim(0, 82)
ax.set_ylim(-0.7, len(datos.PANELS) - 0.2)
ax.set_xlabel("kilómetro (milepost); el tráfico va hacia la derecha")
ax.grid(axis="y", visible=False)
ax.set_title("Los diez corredores: el alto de cada tramo es su número de carriles; ▼ = la capacidad cae", loc="left")
viz.nota(fig, "Fuente: fd_parameters.csv de cada corredor. Más alto y más oscuro = más carriles (de 1 a 8).")
CS.guardar(fig, "cap0-corredores")
plt.show()

# %% [markdown]
# **Lectura.** Cada barra es una autopista de 32 a 81 km vista desde arriba. Donde la barra se estrecha, la
# autopista pierde carriles; los triángulos naranjas marcan donde cae la capacidad publicada. Una autopista no es un
# tubo uniforme: es una sucesión de tramos más anchos y más estrechos, y los estrechos son los candidatos a cuello de
# botella.
#
# ## Para pensar
#
# 1. Si un detector pierde 1 de cada 4 lecturas, ¿qué preferirías para adivinar la que falta: la lectura del mismo
#    detector 5 minutos antes, o la de otro detector 2 km más adelante en ese mismo instante? ¿Depende de si hay cola?
#    (El capítulo 5 lo responde con datos.)
# 2. ¿Por qué crees que en un corredor los tramos son tan desiguales, de 10 metros a casi 8 kilómetros?
