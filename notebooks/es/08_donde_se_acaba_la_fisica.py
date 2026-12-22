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
# # El tráfico con datos · 8. Qué explica la física y dónde se acaba
#
# Siete capítulos después, la pregunta del principio: **¿qué tan bien podemos saber lo que pasa en una autopista donde
# no estamos mirando?** Este capítulo cierra la mirada física en tres partes (el 9 cuenta lo que pasó al mirar los
# datos sin física):
#
# 1. de dónde salieron los puntos del lab en el leaderboard, versión a versión;
# 2. qué explica la física, con los números de la serie;
# 3. los **tres muros** que no son de física (información, ruido e identificabilidad) y que ponen el techo.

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
sys.path.insert(0, str(ROOT / "vendor" / "trafficflowbench" / "src"))
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402
from task4.build_task4_odme_artifacts import load_operator, released_counts  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)

# %% [markdown]
# ## 1. De dónde salieron los puntos
#
# Cada versión subida al leaderboard público (marzo de 2031) cambió una sola cosa respecto de la anterior, así que la
# diferencia de puntuación es lo que vale ese cambio. Las cifras son las del registro del lab; `v4` y `v5` se armaron pero no se
# subieron, y `v11` y `v12` solo cambian abril, que no se ve en el público.

# %%
versiones = pd.DataFrame([
    ("v0", 0.55343, "baseline oficial", "—"),
    ("v1", 0.79409, "plantear bien cada tarea: LightGBM en la Tarea 1, reglas de cola, ODME con los conteos del mes", "plantear"),
    ("v2", 0.79809, "un LightGBM para el onset", "modelo entrenado"),
    ("v3", 0.80388, "un LightGBM para las colas en curso", "modelo entrenado"),
    ("v6", 0.80742, "el gemelo como dato (Tareas 1 y 2: H6l, H10) y más muestra (H13)", "física como dato"),
    ("v7", 0.80867, "el onset sin la costumbre de train (H16)", "cómo marcar el onset"),
    ("v8", 0.81161, "marcar 4 tramos en el onset en vez de 3 (E7)", "cómo marcar el onset"),
    ("v9", 0.81371, "marcar 5 tramos (E7)", "cómo marcar el onset"),
    ("v10", 0.85142, "marcar los tramos con p ≥ 0.4 (H17)", "cómo marcar el onset"),
    ("v11–v12", 0.85142, "abril aprende también de marzo (H18, H20); solo cambia el private", "mes nuevo"),
    ("v13", 0.85308, "la Tarea 1 aprende de lo publicado del propio mes (H21)", "mes nuevo"),
    ("v14", 0.85350, "…con tres máscaras en vez de una (H23)", "mes nuevo"),
], columns=["versión", "público", "qué cambió", "tipo"])
versiones["salto"] = versiones.público.diff()
print(versiones[["versión", "público", "salto", "qué cambió"]].to_string(index=False, float_format=lambda x: f"{x:+.5f}"
                                                                         if abs(x) < 0.5 else f"{x:.5f}"))

# %%
tipos = ["plantear", "modelo entrenado", "física como dato", "cómo marcar el onset", "mes nuevo"]
etiquetas = {"plantear": "plantear bien\ncada tarea", "modelo entrenado": "modelos\nentrenados",
             "física como dato": "el gemelo\ncomo dato*", "cómo marcar el onset": "cómo marcar\nel onset",
             "mes nuevo": "aprender del\nmes nuevo"}
suma = versiones.groupby("tipo", sort=False).salto.sum().reindex(tipos)
fig, ax = plt.subplots(figsize=(11, 4.2))
base = versiones.público.iloc[0]
ax.bar(0, base, color=viz.MISSING)
ax.text(0, base + 0.005, f"{base:.3f}", ha="center", fontsize=8)
nivel = base
cols = [viz.SERIES[0], viz.SERIES[3], viz.SERIES[2], viz.SERIES[6], viz.SERIES[4]]
for j, (t, s) in enumerate(suma.items(), start=1):
    ax.bar(j, s, bottom=nivel, color=cols[j - 1])
    ax.text(j, nivel + s + 0.005, f"+{s:.4f}", ha="center", fontsize=8)
    nivel += s
ax.bar(len(tipos) + 1, nivel, color=viz.INK2)
ax.text(len(tipos) + 1, nivel + 0.005, f"{nivel:.4f}", ha="center", fontsize=8)
ax.set_xticks(range(len(tipos) + 2), ["baseline\noficial (v0)"] + [etiquetas[t] for t in tipos] + ["v14"], fontsize=8)
ax.set_ylim(0.5, 0.9)
ax.set_ylabel("puntuación pública (S_total)")
ax.set_title("De dónde salieron los puntos del lab en el leaderboard público", loc="left")
viz.nota(fig, "* v3 → v6 incluye también el triple de muestra para la Tarea 1 (H13); la parte del gemelo es ≈ 0.002.")
CS.guardar(fig, "cap8-saltos")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **Casi todo salió de plantear bien cada tarea** (+0.24): rellenar con lo de antes y lo de después del mismo
#   detector, marcar la cola donde suele estar, y resolver los viajes con los conteos del propio mes. Es el capítulo 5,
#   el 6 y el 7 en su versión más simple.
# - **El segundo salto fue una regla, no un modelo** (+0.044, casi todo de H17): marcar en el onset los tramos que el
#   modelo da por probables, en vez de un número fijo. El modelo ya sabía cuántos tramos ocupa la cola que nace. La regla
#   es del [cuaderno público de anubisyy](https://www.kaggle.com/code/anubisyy/catboost-lgbm-nnls-pipeline-top-50-0-86517)
#   (capítulo 6).
# - **La física como dato sumó poco en puntos** (≈ +0.003 con la muestra; ≈ +0.002 el gemelo solo). Pero dijo dónde
#   buscar y dónde no (sección 2).
# - **Aprender de la carretera nueva** (+0.002): marzo y abril son otros escenarios del simulador; enseñar al modelo lo
#   publicado del propio mes cerró parte de la caída.
#
# ## 2. Qué explica la física
#
# | Lo que dice la física | Lo que midió la serie | Capítulo |
# |---|---|---|
# | A cada densidad, un flujo (el diagrama fundamental) | Los datos siguen el triángulo publicado: `S_FD` 0.990, y en congestión el flujo medido es el del triángulo (mediana 1.000) | 2 |
# | Primer orden, sin anticipación visible | El 85.6 % de los bordes de cola son abruptos a 5 min (H7); la nube congestionada no se dispersa | 2 |
# | Las colas nacen justo aguas arriba de un cuello | El 75 % de los 228 cuellos habituales está en una caída de capacidad, frente al 31 % de los tramos; el 99.3 % de las cabezas de febrero cae en un cuello habitual | 4 |
# | Con cola, el cuello descarga algo menos (caída de capacidad) | Mediana 92.4 % de la capacidad publicada; cada cuello repite su descarga cada mes (correlación 0.981) y en marzo (cociente 1.001, con el sentido bien) | 3, 4 |
# | Los coches se conservan; los cambios viajan a $+v_f$ y $-w$; los choques, a $(q_2-q_1)/(k_2-k_1)$ | El CTM de pizarra conserva a $10^{-9}$ y su final de cola se mueve a −5.57 y +7.08 km/h frente a −5.56 y +7.09 de la fórmula | 3 |
# | El gemelo propaga una cola que ya existe | Acierta el cuerpo y la cabeza; en el corredor de más cola gana a la persistencia a 15 y 30 min | 4 |
# | La física sabe cuándo cruza un frente | En los huecos con frente se le cree la mitad ($\lambda$ ≈ 0.46); como dato, mejora al LightGBM (Tareas 1 y 2) | 5, 6 |
# | La cola es un bloque: cabeza fija, final recto, coches que se acumulan | Seis rasgos físicos valen lo que 378 números crudos en el ongoing (0.7943 frente a 0.7956 en el banco de marzo; H25), y juntos suman +0.0052. En público no se ve: se juega en 40 ventanas | 6 |
#
# La física acierta **la forma** del fenómeno: dónde nacen las colas, cómo se mueven por dentro, a qué velocidad viajan
# las ondas, cuánto deja pasar cada cuello. Lo que no puede es inventarse lo que no se mide.

# %% [markdown]
# ## 3. Los tres muros
#
# ### Muro 1: la información
#
# Si un cuello rompe en los próximos 30 minutos depende de **la demanda que llega**, y esa demanda no se ve con la
# precisión que haría falta:
#
# - un frente se mueve a $U = \Delta q/\Delta k$; un error de 200 veh/h en lo que llega son medio kilómetro en 15
#   minutos (capítulo 3: a la cola real del 13 de junio le faltaban ~300 veh/h);
# - media hora antes, el cuello que romperá no va más cargado que los demás (H1: AUC 0.614; capítulo 6: 0.65). Y dar al
#   modelo la carga de cada tramo no arregla el cambio de carretera: en marzo no sube (H28, −0.007 con el flujo en vez de
#   la velocidad), ni tampoco mirar dónde hubo cola los tres días anteriores (H27, −0.013);
# - el gemelo con los bordes quietos ve nacer el 4.7 % de las colas; con la demanda típica que crece, el 9.8 % (H11,
#   E6). Lo que decide es la demanda de *ese* día;
# - y el simulador **sortea una semilla distinta para el escenario de cada mes de examen**: según su configuración
#   (`config/synthetic_release_v1.json`), la de validation y la de private se eligen al azar y las guardan los
#   organizadores. La costumbre de `train` se transfiere solo en parte (el onset bajó de ≈ 0.95 en el banco a ≈ 0.73 en
#   el público).
#
# En la pizarra (capítulo 6) se vio en su forma pura: dos días idénticos hasta $T$, uno con cola en $T+30$ y otro sin
# ella. Con la franja biestable del capítulo 3, ni conocer la demanda bastaría siempre.
#
# ### Muro 2: el ruido
#
# Cada detector mide con un error pequeño: ~1 km/h y ~17 coches por hora y carril en libre (capítulo 1). Para
# reconstruir velocidades es poco (el techo de la Tarea 1 está en ≈ 0.956), pero la Tarea 3 puntúa la **conservación**:
# cuántos coches cambia cada tramo entre dos lecturas, $\Delta N = N(t+5) - N(t)$ con $N = (q/v)\,L$. Y ese cambio es
# pequeño. ¿Cuánto de él es ruido? Con el variograma del capítulo 1 aplicado a $N$:

# %%
P = "D12_I5_N"
c = datos.cubo_train(P)
N = c["q"] / np.maximum(c["v"], 1.0) * c["length"][None, :, None]
rel = c["v"] / c["vf"][None, :, None]
filas = []
for nombre, est in (("libre", c["elig"] & (rel >= 0.9)), ("en cola", c["elig"] & (rel <= 0.6))):
    g = [0.5 * np.nanmean((N[:, :, l:] - N[:, :, :-l])[est[:, :, l:] & est[:, :, :-l]] ** 2) for l in (1, 2)]
    ruido = max(2 * g[0] - g[1], 0.0)
    filas.append({"lecturas": nombre, "cambio típico entre lecturas, |ΔN| (coches)": np.sqrt(2 * g[0]),
                  "ruido de N, σ (coches)": np.sqrt(ruido), "parte del cambio que es ruido": ruido / g[0]})
RU = pd.DataFrame(filas).set_index("lecturas")
RU.round(2)

# %% [markdown]
# **Lectura.**
#
# - En un tramo típico hay pocos coches, y **entre dos lecturas cambian menos de uno** en libre (0.7 de media
#   cuadrática). El ruido de lectura de $N$ es de 0.3 coches: **más de un tercio de la varianza del cambio (37 %) es
#   ruido**. En cola el cambio real es mayor y el ruido pesa menos (21 %).
# - La contabilidad de la Tarea 3 compara cambios medidos que llevan ese ruido dentro, y por eso tiene un techo bajo:
#   hasta un oráculo que conociera el estado sin ruido sacaría ~0.66 en la conservación; con la verdad suavizada, lo mismo (H9). No hay física que lo
#   arregle: el ruido no se puede adivinar.
# - (Esta cuenta supone que el tráfico real cambia a saltos; si cambiara de forma suave, el ruido saldría mayor. La
#   primera estimación del lab, «más de la mitad del cambio es ruido», usaba un suavizado que también quita cambio real y
#   probablemente estaba inflada.)
#
# ### Muro 3: la identificabilidad
#
# En el capítulo 7, la matriz que convierte viajes en conteos era ancha: 35 conteos y 630 viajes. Sus **valores
# singulares** dicen cuántas direcciones de los viajes ven los conteos: tantas como valores singulares distintos de
# cero.

# %%
pid, lid, A, paths = load_operator(datos.REL / "corridors" / "D12_I405_S" / "network")
cnt = released_counts(datos.REL, "D12_I405_S", "train")
li = {l: i for i, l in enumerate(lid)}
Am = A[[li[l] for l in cnt.link_id if l in li]]
sv = np.linalg.svd(Am, compute_uv=False)
print(f"{Am.shape[0]} conteos × {Am.shape[1]} viajes: {np.sum(sv > 1e-9)} valores singulares distintos de cero; "
      f"{Am.shape[1] - np.sum(sv > 1e-9)} direcciones invisibles")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axes[0]
ax.bar(["bordes\nquietos (H11)", "demanda típica\nque crece (E6)"], [4.7, 9.8], color=[viz.SERIES[2], viz.SERIES[2]])
ax.axhline(100, color=viz.INK2, ls=":", lw=0.8)
for i, v in enumerate([4.7, 9.8]):
    ax.text(i, v + 2, f"{v} %", ha="center", fontsize=9)
ax.set_ylim(0, 105)
ax.set_ylabel("% de las colas que nacen")
ax.set_title("1. Información: el gemelo\nno ve nacer las colas", loc="left", fontsize=10)
ax = axes[1]
r = RU.loc[["libre", "en cola"]]
ax.bar(r.index, 100 * r["parte del cambio que es ruido"], color=viz.SERIES[1])
for i, v in enumerate(100 * r["parte del cambio que es ruido"]):
    ax.text(i, v + 2, f"{v:.0f} %", ha="center", fontsize=9)
ax.set_ylim(0, 105)
ax.set_ylabel("% del cambio de coches entre lecturas")
ax.set_title("2. Ruido: cuánto del cambio\nde coches es ruido de lectura", loc="left", fontsize=10)
ax = axes[2]
ax.semilogy(np.arange(1, len(sv) + 1), sv, "o", color=viz.SERIES[0], ms=4)
ax.axvspan(len(sv) + 0.5, Am.shape[1], color=viz.SERIES[1], alpha=0.12, lw=0)
ax.text(Am.shape[1] * 0.55, sv.max() / 3, f"{Am.shape[1] - len(sv)} direcciones\nque los conteos\nno ven", ha="center",
        fontsize=8, color=viz.SERIES[1])
ax.set_xscale("log")
ax.set_xlim(0.8, Am.shape[1])
ax.set_xlabel("dirección (de 630 posibles)")
ax.set_ylabel("valor singular")
ax.set_title("3. Identificabilidad: lo que\nlos conteos pueden fijar", loc="left", fontsize=10)
CS.guardar(fig, "cap8-muros")
plt.show()

# %% [markdown]
# **Lectura.** Tres muros, tres naturalezas:
#
# 1. **Información**: lo que decide el futuro (la demanda de los próximos 30 minutos) no está en los datos de hoy. Se
#    puede saber dónde *suelen* nacer las colas; no si hoy nacerá esta.
# 2. **Ruido**: lo que puntúa la conservación (el cambio de coches en 5 minutos) es más pequeño que el error con que se
#    mide. Se puede llegar al techo; no pasarlo.
# 3. **Identificabilidad**: los conteos de un corredor lineal no contienen el reparto de los viajes. Solo 35 de las 630
#    direcciones son visibles; las demás las decide el prior.
#
# Ninguno de los tres es un fallo del modelo. Un modelo mejor, físico o entrenado, choca con el mismo muro.
#
# ## 4. Dónde quedan los puntos
#
# Con las sondas del lab (subir la mejor versión cambiando una tarea por la del baseline), la `v14` se reparte así en el
# público:

# %%
reparto = pd.DataFrame({
    "peso": [0.50, 0.30, 0.20],
    "conseguido (v14)": [0.4290, 0.30 * 0.75, 0.1988],
    "techo conocido": [0.35 * 0.956 + 0.15 * 0.77, 0.30, 0.20],
}, index=["Tareas 1 y 3 (presente escondido)", "Tarea 2 (el futuro)", "Tarea 4 (los viajes)"])
reparto["falta hasta el peso"] = reparto.peso - reparto["conseguido (v14)"]
reparto["falta hasta el techo"] = reparto["techo conocido"] - reparto["conseguido (v14)"]
print(reparto.round(3).to_string())
print(f"\ntotal: {reparto['conseguido (v14)'].sum():.4f} (con S_queue redondeado a 0.75; el público es 0.85350)")

# %% [markdown]
# **Lectura.**
#
# - **Tareas 1 y 3**: faltan 0.07, pero casi todo es ruido. Hasta el techo honesto (≈ 0.956 en la Tarea 1 y ≈ 0.77 en la
#   conservación) quedan unos 0.02.
# - **Tarea 2**: faltan 0.075, y es donde más margen queda, porque sus etiquetas no tienen ruido. Pero lo que falta está
#   casi todo detrás del muro de la información: dónde nace una cola hoy y cuándo se deshace al final de la tarde. Los
#   primeros del leaderboard (≈ 0.92) sacan casi todos sus puntos de más aquí.
# - **Tarea 4**: 0.994; no queda nada que sacar sin información de fuera.
#
# ## Lo que te llevas
#
# - **La física de una autopista cabe en dos ideas**: los coches se conservan, y a cada densidad le corresponde un flujo.
#   De ahí salen las ondas, los choques, las colas que crecen hacia atrás y un programa de veinte líneas que las
#   reproduce.
# - **Los datos se pueden interrogar con física**: el triángulo dice que el simulador es de primer orden; los cuellos
#   aparecen solos en los datos, donde la geometría dice; la caída de capacidad se mide y se repite cada mes.
# - **Un modelo físico no compite con uno entrenado; le da lo que no sabe**: el instante en que cruza un frente, cómo se
#   moverá una cola. Juntos ganan a cada uno por separado.
# - **Y hay que saber dónde se acaba cada modelo**: antes de buscar más puntos, preguntarse si lo que falta está en los
#   datos. A veces no está (la demanda de mañana), a veces es ruido (el cambio de coches en 5 minutos), y a veces el
#   problema no tiene solución única (los viajes). Reconocer un muro también es un resultado.
#
# ## Para pensar
#
# 1. De los tres muros, ¿cuál derribarías con un sensor nuevo, cuál con más datos del mismo tipo y cuál no se puede
#    derribar? Razona cada uno.
# 2. El salto más grande después de plantear bien las tareas no vino de un modelo mejor, sino de cambiar cómo se
#    convertía una probabilidad en una decisión (marcar o no un tramo). ¿Conoces otros problemas donde pase lo mismo
#    (diagnóstico médico, filtros de spam, alertas)?
# 3. Si tuvieras que diseñar la competición para que la física contara más, ¿qué cambiarías: la resolución de los datos,
#    las tareas o la métrica?
