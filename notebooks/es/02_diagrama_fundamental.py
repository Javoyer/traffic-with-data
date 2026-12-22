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
# # El tráfico con datos · 2. El diagrama fundamental
#
# Un gas tiene su ecuación de estado: con la densidad y la temperatura sale la presión. La carretera tiene la suya,
# más sencilla: **a cada densidad le corresponde una velocidad**, y por tanto un flujo. Se llama el **diagrama
# fundamental** del tráfico. En este capítulo:
#
# 1. la forma más simple que funciona, un **triángulo** con tres números con significado físico;
# 2. lo medido frente al triángulo publicado y frente a una curva aprendida de los datos;
# 3. por qué la velocidad es bimodal (el valle del capítulo 1), leído en el diagrama;
# 4. dónde se desvían los datos del triángulo.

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
PANEL = "D12_I5_N"
C = datos.cubo_train(PANEL)
fd = datos.network(PANEL)["fd"].set_index("link_id").reindex(C["links"])
n = fd.lanes.to_numpy()
VF, CAP, KC, KJ = (fd[c].to_numpy(float) for c in ("free_speed_kmh", "capacity_vph", "critical_density", "k_jam"))
W = CAP / (KJ - KC)
E = C["elig"]
K = C["q"] / np.maximum(C["v"], 1.0)  # densidad total del tramo, veh/km
print(f"{PANEL}: {len(C['links'])} tramos, {len(C['days'])} días de train, {E.sum():,} lecturas fiables")

# %% [markdown]
# ## 1. La forma: un triángulo
#
# Pensemos en un carril y en lo que pasa al ir llenándolo de coches.
#
# - **Casi vacío**, cada conductor va a la velocidad que quiere, la **velocidad libre** $v_f$. Si se duplica la
#   densidad, se duplica el flujo: $q = v_f\,k$. Es una recta que sale del origen con pendiente $v_f$.
# - **Lleno a reventar**, con los coches parados parachoques con parachoques, la densidad es la **de atasco**,
#   $k_{jam}$, y el flujo es cero.
# - **Entre medias**, el flujo sube con la densidad hasta un máximo, la **capacidad** $C$, y luego baja: más coches,
#   más apretados, pasan más despacio, y por hora pasan menos.
#
# El modelo más simple que cumple las tres cosas es un triángulo (Daganzo 1993, ec. 2, p. 7, y ec. 5, p. 19):
#
# $$q = Q(k) = \min\{\,v_f\,k,\; w\,(k_{jam} - k)\,\}.$$
#
# La rama de la izquierda es el **tráfico libre**; la de la derecha, el **congestionado**. Se cortan en la
# **densidad crítica** $k_c = C/v_f$, y la pendiente de la rama congestionada es
#
# $$w = \frac{C}{k_{jam} - k_c}.$$
#
# $w$ tiene unidades de velocidad, y no es la de ningún coche: es la velocidad a la que **viaja hacia atrás una
# perturbación** dentro de una cola (capítulo 3). Dividiendo $Q$ entre $k$ sale la velocidad de los coches:
#
# $$v(k) = \frac{Q(k)}{k} = \begin{cases} v_f & \text{si } k \le k_c,\\[2pt] w\left(\dfrac{k_{jam}}{k} - 1\right) & \text{si } k > k_c. \end{cases}$$
#
# En libre, la velocidad no depende de la densidad; en congestión, cae de $v_f$ a 0 al ir de $k_c$ a $k_{jam}$.
#
# **Los números de este corredor.** `fd_parameters.csv` publica $v_f$, $C$, $k_c$ y $k_{jam}$ de cada tramo (para el
# tramo entero; aquí, por carril):

# %%
por_carril = pd.DataFrame({"v_f (km/h)": VF, "C (veh/h/carril)": CAP / n, "k_c (veh/km/carril)": KC / n,
                           "k_jam (veh/km/carril)": KJ / n, "w (km/h)": W})
print(por_carril.describe(percentiles=[0.1, 0.5, 0.9]).loc[["min", "10%", "50%", "90%", "max"]].round(1).to_string())
w_med, kj_med = np.median(W), np.median(KJ / n)
print(f"\ntiempo entre un coche y el siguiente al pasar la perturbación: T = 1/(w·k_jam) = "
      f"{3600 / (w_med * kj_med):.2f} s")

# %% [markdown]
# Cada número es una frase de tráfico:
#
# - $v_f$ ≈ 117 km/h: con la vía despejada se va a unos 117 km/h (es una autopista de California simulada).
# - $C$ ≈ 2,100 veh/h por carril: por un carril no pasan más de unos 35 coches por minuto, uno cada 1.7 s.
# - $k_{jam}$ = 100 veh/km por carril: parados, cada coche ocupa 10 m (unos 5 de coche y 5 de hueco).
# - $k_c$ ≈ 18 veh/km por carril: la capacidad se alcanza con un coche cada 56 m, todavía a velocidad libre.
# - $w$ ≈ 25.6 km/h: dentro de una cola, un frenazo viaja hacia atrás a unos 26 km/h, 2.1 km cada 5 minutos.
# - Como en la cola hay $k_{jam}$ coches por km, la perturbación pasa de un coche al siguiente en
#   $T = 1/(w\,k_{jam})$ ≈ **1.4 s**: es el «tiempo de reacción efectivo» de la fila (Bando et al. 1996, ec. 25,
#   p. 10; la cuenta es del lab). No es el tiempo de reflejos de un
#   conductor (~0.1 s), sino lo que tarda la fila en transmitir el frenazo.

# %%
i0 = int(np.argmin(np.abs(VF - np.median(VF)) + np.abs(CAP / n - np.median(CAP / n))))
vf, cap, kc, kj = VF[i0], CAP[i0] / n[i0], KC[i0] / n[i0], KJ[i0] / n[i0]
k = np.linspace(0, kj, 400)
q = CS.triangulo(k, vf, cap, kj)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(k, q, color=viz.SERIES[1], lw=2)
ax.fill_between(k[k <= kc], 0, q[k <= kc], color=viz.SERIES[0], alpha=0.08, lw=0)
ax.fill_between(k[k >= kc], 0, q[k >= kc], color=viz.SERIES[1], alpha=0.08, lw=0)
ax.annotate(f"pendiente v_f = {vf:.0f} km/h", (kc * 0.45, vf * kc * 0.45), (kc * 0.6, cap * 0.3), fontsize=8,
            arrowprops=dict(arrowstyle="->", color=viz.INK2))
ax.annotate(f"pendiente −w = −{cap / (kj - kc):.1f} km/h", (kc + 0.5 * (kj - kc), cap / 2), (kc + 0.55 * (kj - kc), cap * 0.75),
            fontsize=8, arrowprops=dict(arrowstyle="->", color=viz.INK2))
ax.axhline(cap, color=viz.INK2, lw=0.6, ls=":")
ax.axvline(kc, color=viz.INK2, lw=0.6, ls=":")
ax.text(kc + 1, cap * 1.02, f"capacidad C = {cap:,.0f}", fontsize=8, color=viz.INK2)
ax.text(kc + 1, 60, f"k_c = {kc:.1f}", fontsize=8, color=viz.INK2)
ax.text(kj - 1, 60, f"k_jam = {kj:.0f}", fontsize=8, color=viz.INK2, ha="right")
ax.text(kc * 0.3, cap * 0.85, "libre", color=viz.SERIES[0], fontsize=9, fontweight="bold")
ax.text(kj * 0.6, cap * 0.9, "congestionado", color=viz.SERIES[1], fontsize=9, fontweight="bold")
ax.set_xlabel("densidad k (veh/km/carril)")
ax.set_ylabel("flujo q (veh/h/carril)")
ax.set_title("El triángulo: flujo frente a densidad", loc="left")
ax.set_ylim(0, cap * 1.12)
ax = axes[1]
vk = np.where(k > 0, q / np.maximum(k, 1e-9), vf)
ax.plot(k, vk, color=viz.SERIES[1], lw=2)
ax.axvline(kc, color=viz.INK2, lw=0.6, ls=":")
ax.set_xlabel("densidad k (veh/km/carril)")
ax.set_ylabel("velocidad v = q/k (km/h)")
ax.set_title("La misma ley, en velocidad", loc="left")
viz.nota(fig, f"Parámetros de un tramo típico de {PANEL} ({C['links'][i0]}), por carril, de fd_parameters.csv.")
CS.guardar(fig, "cap2-triangulo")
plt.show()

# %% [markdown]
# ## 2. Lo medido frente al triángulo
#
# Cada lectura de 5 minutos da un punto $(k, q)$ con $k = q/v$. Con nueve meses de un tramo hay decenas de miles de
# puntos. Se pintan como una nube (más oscuro, más lecturas) junto con dos modelos:
#
# - **el físico**: el triángulo con los parámetros publicados de ese tramo, sin ajustar nada;
# - **el entrenado**: la mediana del flujo medido en cada franja de densidad, una curva que se aprende de los datos
#   sin saber nada de física.
#
# Se comparan dos tramos: el que más se atasca del corredor y uno que casi nunca.

# %%
cola = E & (C["v"] <= 0.6 * VF[None, :, None])
frac_cola = cola.sum((0, 2)) / np.maximum(E.sum((0, 2)), 1)
i_cola = int(np.argmax(frac_cola))
cand = np.flatnonzero((frac_cola < 0.002) & (E.mean((0, 2)) > 0.7) & (np.abs(VF - VF[i_cola]) < 3))
i_libre = int(cand[np.argmin(np.abs(C["mp"][cand] - C["mp"][i_cola]))])


def curva_aprendida(kk, qq, bordes):
    """Mediana del flujo en cada franja de densidad, con al menos 200 lecturas (si no, no se sabe: NaN)."""
    c = 0.5 * (bordes[1:] + bordes[:-1])
    m = np.array([np.median(qq[(kk >= a) & (kk < b)]) if np.sum((kk >= a) & (kk < b)) >= 200 else np.nan
                  for a, b in zip(bordes[:-1], bordes[1:])])
    return c, m


fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, i, etq in ((axes[0], i_libre, "casi nunca en cola"), (axes[1], i_cola, "el que más se atasca")):
    ok = E[:, i]
    kk, qq = K[:, i][ok] / n[i], C["q"][:, i][ok] / n[i]
    viz.diagrama_fundamental(ax, kk, qq, fd.iloc[i], gridsize=60)
    c, m = curva_aprendida(kk, qq, np.arange(0, 101, 2.5))
    ax.plot(c, m, color=viz.SERIES[2], lw=1.6, marker="o", ms=2.5, label="curva aprendida (mediana)")
    ax.set_xlim(0, 100)
    ax.set_title(f"{C['links'][i]}, km {C['mp'][i]:.1f}: {etq} ({100 * frac_cola[i]:.1f} % en cola)", loc="left",
                 fontsize=10)
axes[1].set_ylabel("")
axes[0].legend(loc="upper right")
viz.nota(fig, "Nueve meses de train, lecturas fiables, por carril. Nube: cuántas lecturas caen en cada celda (escala log).")
CS.guardar(fig, "cap2-medido-triangulo")
plt.show()

# %% [markdown]
# Y la cuenta para todo el corredor. La competición mide lo bien que unas lecturas siguen el triángulo con
# `S_FD` $= 1 - \sum|q - Q(k)| / \sum |q|$, por carril (el término de validez de la Tarea 3).
# También se mira, en la rama congestionada, el cociente entre el flujo medido y el que da el triángulo para esa
# densidad.

# %%
Qt = np.where(K <= KC[None, :, None], VF[None, :, None] * K, W[None, :, None] * np.maximum(KJ[None, :, None] - K, 0))
s_fd = 1 - np.abs(C["q"] - Qt)[E].sum() / np.abs(C["q"])[E].sum()
cong = E & (K > KC[None, :, None])
r = (C["q"] / Qt)[cong]
print(f"S_FD de las lecturas reales de {PANEL}: {s_fd:.3f}")
print(f"lecturas en la rama congestionada: {cong.sum():,} ({cong.sum() / E.sum():.1%})")
print(f"  flujo medido / flujo del triángulo: mediana {np.median(r):.4f}; del 10 al 90 %: "
      f"{np.percentile(r, 10):.3f}–{np.percentile(r, 90):.3f}")

# %% [markdown]
# **Lectura.**
#
# - **El triángulo publicado describe los datos casi exacto**: `S_FD` = 0.990, y en la rama congestionada el flujo
#   medido es el del triángulo con una mediana de 1.000. La curva aprendida, que no sabe nada de física, cae encima
#   del triángulo allí donde hay datos.
# - **Esto no pasa con el tráfico real.** En autopistas reales, la nube congestionada se dispersa en dos dimensiones:
#   a la misma densidad le corresponden flujos muy distintos (Helbing 2001, p. 9). Que aquí no se disperse es la
#   huella de un simulador **de primer orden**: los coches del simulador obedecen una ley $q = Q(k)$ sin memoria. Es el
#   argumento más fuerte del lab para construir el gemelo con un modelo de primer orden.
# - **Lo que la curva aprendida no puede ver**: en el tramo que más se atasca, la nube congestionada no llega a la
#   capacidad. Hay un hueco entre el pico del triángulo y la nube. La curva aprendida no sabe qué hay ahí, porque
#   ahí no hay datos; el triángulo dice qué *habría*. Es lo que distingue a una ley de una interpolación.
#
# ## 3. El valle de la velocidad, leído en el triángulo
#
# En el capítulo 1 la velocidad relativa salía bimodal: entre 0.65 y 0.925 de $v_f$ casi no había lecturas. El
# diagrama lo explica. En la rama congestionada, la velocidad depende del flujo que lleva la cola. Despejando $k$ de
# $q = w(k_{jam} - k)$ y dividiendo,
#
# $$\frac{v}{v_f} = \frac{1}{v_f}\,\frac{q\,w}{w\,k_{jam} - q}.$$
#
# Con los parámetros típicos, una cola que lleva el 90 % de la capacidad va a 0.62 de $v_f$; una que lleva el 98 %,
# a 0.9. **El valle son los estados congestionados que llevan más del ~90 % de la capacidad.**

# %%
rel = C["v"] / VF[None, :, None]
qC = C["q"] / CAP[None, :, None]
grupos = {"en cola (v ≤ 0.6·v_f)": E & (rel <= 0.6), "en el valle (0.65–0.925)": E & (rel >= 0.65) & (rel < 0.925),
          "libre (v ≥ 0.925·v_f)": E & (rel >= 0.925)}
filas = []
for nombre, m in grupos.items():
    filas.append({"grupo": nombre, "lecturas": int(m.sum()), "en la rama congestionada": np.mean((K > KC[None, :, None])[m]),
                  "q/C, mediana": np.median(qC[m]), "q/C, p10": np.percentile(qC[m], 10),
                  "q/C, p90": np.percentile(qC[m], 90)})
print(pd.DataFrame(filas).set_index("grupo").round(3).to_string())

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ff = np.linspace(0.3, 1.0, 200)
for i_ in (i0,):
    vr = (ff * CAP[i_]) * W[i_] / (W[i_] * KJ[i_] - ff * CAP[i_]) / VF[i_]
ok = cong
cmap = viz.SEQ.copy()
cmap.set_bad((0, 0, 0, 0))  # celdas sin lecturas: transparentes
h = ax.hist2d(qC[ok], rel[ok], bins=[np.linspace(0.3, 1.05, 80), np.linspace(0, 1.05, 80)], cmap=cmap,
              norm=plt.matplotlib.colors.LogNorm(), rasterized=True)
ax.plot(ff, vr, color=viz.SERIES[1], lw=2, label="rama congestionada del triángulo (tramo típico)")
ax.axhspan(0.65, 0.925, color=viz.SERIES[1], alpha=0.08, lw=0)
ax.text(0.32, 0.79, "valle de la velocidad", fontsize=8, color=viz.SERIES[1])
ax.set_xlabel("flujo / capacidad del tramo, q/C")
ax.set_ylabel("velocidad relativa v/v_f")
ax.set_title("En congestión, la velocidad la fija el flujo que lleva la cola", loc="left")
ax.legend(loc="upper left")
ax.grid(False)
fig.colorbar(h[3], ax=ax, fraction=0.04, label="lecturas")
CS.guardar(fig, "cap2-valle")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - Todas las lecturas de la rama congestionada siguen la curva: la velocidad de una cola la fija el flujo que lleva.
# - Las lecturas del valle están **en la rama congestionada** y llevan entre el 91 y el 99 % de la capacidad: son
#   colas casi a pleno rendimiento, y son rarísimas (21 mil frente a 791 mil en cola; el color está en escala log).
# - Las colas de verdad llevan bastante menos: entre el 50 y el 80 % de la capacidad de su tramo. ¿Por qué? Porque
#   **el flujo de una cola lo fija el cuello que tiene delante**, no el tramo donde está. Y los cuellos dejan pasar
#   menos que los tramos que los alimentan: tienen menos carriles o una incorporación que se lleva su parte, y además,
#   una vez formada la cola, descargan algo por debajo de su capacidad (la **caída de capacidad**, capítulo 3).
# - Por eso la velocidad es bimodal: un tramo o va libre, a $v_f$, o está en la cola de un cuello que lo alimenta con
#   bastante menos de lo que podría llevar, y entonces va despacio. Los estados intermedios exigirían una cola
#   alimentada casi a plena capacidad, y eso casi no ocurre. Es la versión con datos del «diagrama incompleto» de Jin,
#   Gan y Lebacque (p. 14).

# %% [markdown]
# ## 4. Dónde se desvía el triángulo
#
# El triángulo publicado no es perfecto en todos los tramos. La prueba más limpia es la madrugada: de 1 a 4 h casi no
# hay tráfico y todo el mundo debería ir a $v_f$. Se compara, tramo a tramo, la mediana de $v/v_f$ en esas horas en
# este corredor y en `D7_I10_W`, donde el lab encontró la desviación más grande (H7).

# %%
def libre_de_madrugada(c):
    """Mediana por tramo de v/v_f en las lecturas fiables de 1 a 4 h."""
    sel = slice(12, 48)
    vr = np.where(c["elig"][:, :, sel], c["v"][:, :, sel] / c["vf"][None, :, None], np.nan)
    return np.nanmedian(vr.transpose(1, 0, 2).reshape(vr.shape[1], -1), axis=1)


C2 = datos.cubo_train("D7_I10_W")
mad = {PANEL: libre_de_madrugada(C), "D7_I10_W": libre_de_madrugada(C2)}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
for j, (p, m) in enumerate(mad.items()):
    axes[0].hist(m, bins=np.arange(0.8, 1.05, 0.005), color=viz.SERIES[j], alpha=0.8, label=p)
    print(f"{p}: mediana {np.nanmedian(m):.3f}; tramos por debajo de 0.95: {np.sum(m < 0.95)} de {len(m)}; "
          f"mínimo {np.nanmin(m):.3f}")
axes[0].set_xlabel("v/v_f de madrugada (mediana por tramo)")
axes[0].set_ylabel("tramos")
axes[0].legend()
axes[0].set_title("¿Se va a la v_f publicada con la vía vacía?", loc="left", fontsize=10)
axes[1].plot(C2["mp"], mad["D7_I10_W"], color=viz.SERIES[1], marker="o", ms=3, lw=0.8)
axes[1].axhline(1, color=viz.INK2, lw=0.6, ls=":")
axes[1].set_xlabel("kilómetro de D7_I10_W")
axes[1].set_ylabel("v/v_f de madrugada")
axes[1].set_title("D7_I10_W, tramo a tramo", loc="left", fontsize=10)
CS.guardar(fig, "cap2-desviaciones")
plt.show()

# %% [markdown]
# **Lectura.** En `D12_I5_N` todos los tramos van de madrugada a su $v_f$ publicada (mediana 1.00; el más lento, a
# 0.97). En `D7_I10_W` también, salvo tres tramos seguidos hacia el km 12, que van a 0.88–0.90 de su $v_f$ publicada
# **incluso con la vía vacía**: su velocidad libre real es menor que la publicada. Nadie está frenando; el parámetro está mal. Es la clase de desviación que el gemelo del
# capítulo 4 hereda: con la $v_f$ publicada, en esos tramos iría demasiado deprisa.
#
# ## Resumen
#
# - El diagrama fundamental es la ecuación de estado de la carretera: $q = \min\{v_f k,\ w(k_{jam} - k)\}$. Tres
#   números lo fijan, cada uno con su frase: la velocidad libre, la capacidad y el hueco por coche parado; la onda
#   $w$ y el tiempo de 1.4 s entre coches salen de ellos.
# - Los datos siguen el triángulo publicado casi exacto (`S_FD` 0.990; en congestión, cociente 1.000). El simulador
#   es de primer orden.
# - La velocidad es bimodal porque las colas llevan el flujo que les deja su cuello, bastante por debajo de la
#   capacidad; los estados intermedios exigirían colas a plena capacidad.
# - El triángulo falla donde un parámetro publicado está mal, como la $v_f$ de algunos tramos de `D7_I10_W`.
#
# ## Para pensar
#
# 1. Un diagrama con la rama libre recta significa que todos los conductores van a la misma velocidad libre, haya 1
#    o 17 coches por km. ¿Te parece realista? ¿Qué forma tendría la rama libre si cada conductor tuviera su propia
#    velocidad deseada?
# 2. Si en una ciudad los coches fueran más cortos (por ejemplo, todos eléctricos pequeños), ¿qué parámetros del
#    triángulo cambiarían y hacia dónde? ¿Cambiaría la velocidad de la onda $w$?
