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
# # El tráfico con datos · 3. Conservación, ondas y el modelo de celdas
#
# El capítulo 2 dio la ecuación de estado: a cada densidad, su flujo. Falta la dinámica: cómo cambia la densidad
# con el tiempo. Basta una idea más, la más vieja de la física: **los coches no aparecen ni desaparecen**. Con ella:
#
# 1. sale la **ecuación de continuidad** contando coches en una caja;
# 2. junto con el triángulo, da el modelo **LWR** (Lighthill, Whitham y Richards, 1955–56), con sus **ondas** y sus
#    **choques**;
# 3. el cuello de botella se escribe como **demanda y oferta**, con la **caída de capacidad**;
# 4. todo cabe en un programa de veinte líneas, el **modelo de transmisión de celdas** (CTM) de Daganzo, con el que se
#    ve nacer, crecer y deshacerse una cola;
# 5. y se compara con una cola real.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import TwoSlopeNorm

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import cuellos as CU  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import viz  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Contar coches en una caja
#
# Tomemos un trozo de autopista entre los kilómetros $x$ y $x + \Delta x$. Dentro hay $N(t)$ coches. Durante un rato
# corto $\Delta t$ entran por atrás $q(x)\,\Delta t$ coches y salen por delante $q(x + \Delta x)\,\Delta t$. Como no
# hay más puertas (de momento, sin rampas):
#
# $$N(t + \Delta t) = N(t) + \Delta t\,\big[\,q(x) - q(x + \Delta x)\,\big].$$
#
# Es la contabilidad de un almacén: existencias de hoy = las de ayer + entradas − salidas. Daganzo la usa tal cual,
# celda a celda (1993, ec. 1a, p. 5).
#
# Ahora se achica la caja. Con $N = k\,\Delta x$, dividiendo entre $\Delta t\,\Delta x$ y haciendo tender los dos a
# cero, los cocientes se vuelven derivadas:
#
# $$\frac{\partial k}{\partial t} + \frac{\partial q}{\partial x} = 0.$$
#
# Las derivadas son **parciales** porque $k$ y $q$ dependen de dos variables, la posición y el tiempo:
# $\partial k/\partial t$ es cómo cambia la densidad en un punto fijo de la vía (lo que ve un detector), y
# $\partial q/\partial x$, cómo cambia el flujo a lo largo de la vía en un instante (lo que vería una foto aérea). La
# ecuación dice algo muy concreto: **si sale más de lo que entra, la densidad baja**. Es la ecuación de continuidad,
# la misma que conserva la masa de un fluido o la carga eléctrica.
#
# Con rampas, la ecuación gana un término de fuentes y sumideros: lo que entra por las incorporaciones menos lo que
# sale por las salidas (Helbing 2001, ec. 110). La Tarea 3 de la competición puntúa justo esta contabilidad.

# %% [markdown]
# ## 2. Cerrar la ecuación: ondas
#
# Una ecuación con dos incógnitas, $k$ y $q$, no basta. Aquí entra el capítulo 2: el flujo es función de la densidad,
# $q = Q(k)$. Por la regla de la cadena, $\partial q/\partial x = Q'(k)\,\partial k/\partial x$, y queda
#
# $$\frac{\partial k}{\partial t} + Q'(k)\,\frac{\partial k}{\partial x} = 0.$$
#
# Es el **modelo LWR**. Para leerlo, pruébese una solución de la forma $k(x, t) = f(x - c\,t)$: un perfil de densidad
# cualquiera que se desplaza sin deformarse a velocidad $c$. Sustituyendo, $-c f' + Q'(k) f' = 0$, así que
#
# $$c = Q'(k) = \frac{dq}{dk}.$$
#
# **Los cambios de densidad viajan a la velocidad de la pendiente del diagrama** (Lighthill y Whitham 1955, ec. 7,
# p. 11). Con el triángulo, solo hay dos pendientes:
#
# - en **libre**, $c = +v_f$: un cambio viaja hacia delante, con los coches (un pelotón que entra se ve pasar por los
#   detectores a 117 km/h);
# - en **congestión**, $c = -w$: un cambio viaja **hacia atrás**, contra los coches, a ~25 km/h. Un frenazo en la cabeza
#   de una cola llega 2 km más atrás 5 minutos después.
#
# Esto ya dice algo útil para la Tarea 1: para adivinar un detector ciego, el vecino que trae la información es el de
# **aguas arriba** si se va libre, y el de **aguas abajo** si se va en cola.
#
# ## 3. Choques: el frente de una cola
#
# Cuando un estado libre $(k_1, q_1)$ alcanza a uno congestionado $(k_2, q_2)$ más adelante, la densidad salta en un
# frente: un **choque**. Es el final de una cola. ¿A qué velocidad $U$ se mueve? Se cuenta, otra vez, coches: los que
# cruzan el frente por hora, vistos desde el frente, tienen que ser los mismos a un lado y al otro. A un lado van a
# $v_1$ y el frente a $U$, así que lo cruzan $k_1 (v_1 - U) = q_1 - k_1 U$; al otro, $q_2 - k_2 U$. Igualando,
#
# $$U = \frac{q_2 - q_1}{k_2 - k_1}$$
#
# (Lighthill y Whitham 1955, ec. 6, p. 11; Daganzo 1993, ec. 4, p. 12). Es la **pendiente de la cuerda** que une los dos
# estados en el diagrama. Si a la cola llegan más coches de los que salen de ella ($q_1 > q_2$), $U < 0$ y la cola
# crece hacia atrás; si llegan menos, $U > 0$ y se recoge.

# %% [markdown]
# ## 4. El cuello de botella: demanda y oferta
#
# En la frontera entre dos tramos, ¿cuántos coches pasan? Jin, Gan y Lebacque (2013, pp. 5–6) lo escriben con dos
# funciones del triángulo:
#
# - la **demanda** del tramo de atrás, lo que querría mandar: $D(k) = \min\{v_f\,k,\ C\}$. En libre, todo lo que
#   lleva; en cola, su capacidad;
# - la **oferta** del tramo de delante, lo que puede recibir: $S(k) = \min\{C,\ w\,(k_{jam} - k)\}$. En libre, su
#   capacidad; en cola, el hueco que le queda.
#
# Pasa lo menor de las dos: $q = \min\{D_{atrás},\ S_{delante}\}$. Si el tramo de delante es un **cuello** (menos
# carriles, menos capacidad) y la demanda no cabe, se forma una cola detrás.
#
# Y un detalle que importa: **una vez formada la cola, el cuello deja pasar algo menos que su capacidad**. Los coches
# salen de la cola acelerando y dejan huecos. Es la **caída de capacidad** (*capacity drop*). Jin la escribe así
# (ec. 5, p. 6): si la demanda cabe, pasa entera; si no cabe, pasa como mucho $(1 - \Delta)\,C$. Medida en dos cuellos
# reales de Toronto, la caída es del 4–10 % (Cassidy y Bertini 1999); en los 228 cuellos de estos datos, la mediana
# de lo que descargan con cola es el 92.4 % de su capacidad publicada, $\Delta \approx 0.076$ (capítulo 4).
#
# ## 5. El modelo de celdas (CTM)
#
# Daganzo (1993, ecs. 1b y 6) convierte todo lo anterior en un algoritmo. Se parte la autopista en celdas de largo
# $\Delta x$ y el tiempo en tics $\Delta t$. En cada tic:
#
# 1. en cada frontera entre celdas pasa $q = \min\{D_{atrás},\ S_{delante}\}$ (con la caída de capacidad si no cabe);
# 2. cada celda actualiza sus coches con la contabilidad de la sección 1.
#
# La única condición es que en un tic ningún coche se salte una celda: $v_f\,\Delta t \le \Delta x$ (la condición de
# estabilidad, tipo CFL, de Daganzo, p. 6). Con celdas de 200 m y $v_f$ = 110 km/h, el tic es de 6 s. El código está en
# `src/curso_sim.py` (`simular`); su corazón son cuatro líneas:
#
# ```python
# D = np.minimum(vf * k, C)                          # lo que quiere salir de cada celda
# S = np.minimum(C, w * np.maximum(kj - k, 0.0))     # lo que cabe en cada celda
# qi = np.where(D[:-1] <= S[1:], D[:-1], np.minimum(S[1:], (1 - delta) * C[1:]))
# k = k + (q_entra - q_sale) * dt / dx               # conservación, celda a celda
# ```
#
# Nada más. Ni las ondas ni los choques se programan: **salen solos** (Daganzo, p. 13).

# %% [markdown]
# ## 6. Una cola de pizarra
#
# Una autopista inventada de 16 km y 3 carriles que pierde uno entre los km 12 y 13.6: un cuello de botella. Por carril,
# $v_f$ = 110 km/h, $C$ = 2,000 veh/h y $k_{jam}$ = 100 veh/km, así que la autopista lleva hasta 6,000 veh/h y el
# cuello, 4,000. La demanda que llega por la entrada es la de una hora punta: 3,000 veh/h, sube a 4,400 en media hora,
# se mantiene hora y media y vuelve a bajar. La caída de capacidad es la del gemelo del lab, $\Delta$ = 0.044.

# %%
car = CS.carretera(largo_km=16, dx=0.2, carriles=3, vf=110, C_carril=2000, kjam_carril=100, cuellos=[(12.0, 13.6, 2)])
BASE, PICO, DELTA = 3000.0, 4400.0, 0.044


def hora_punta(t, base=BASE, pico=PICO):
    """Demanda en la entrada (veh/h): base, sube de 0.5 a 1 h, pico hasta las 2.5 h, baja hasta las 3 h."""
    return float(np.interp(t, [0, 0.5, 1.0, 2.5, 3.0, 99], [base, base, pico, pico, base, base]))


K0 = np.full(car["nc"], BASE / 110)  # arranca con la demanda base ya circulando, en libre
sim = CS.simular(car, hora_punta, horas=5.0, delta=DELTA, cada_s=60, k0=K0)
print(f"{car['nc']} celdas de {car['dx'] * 1000:.0f} m; tic de 6 s; w = {car['w'][0]:.2f} km/h")
print(f"conservación: |coches dentro − (iniciales + entrados − salidos)| máximo = "
      f"{np.max(np.abs(sim['N'] - (sim['N0'] + sim['entrados'] - sim['salidos']))):.1e} coches")

# %% [markdown]
# La primera comprobación es la contabilidad: a lo largo de cinco horas de simulación, los coches dentro de la
# carretera son exactamente los que entraron menos los que salieron, hasta el redondeo del ordenador. El modelo
# conserva coches **por construcción**.
#
# Ahora, las predicciones de la sección 3, hechas a mano antes de mirar la simulación:

# %%
w3, kj3, cap_b = car["w"][0], car["kjam"][0], car["C"][int(12.5 / 0.2)]
q_cola = (1 - DELTA) * cap_b                      # lo que sale del cuello con cola
k_cola = kj3 - q_cola / w3                        # la cola, en la rama congestionada de 3 carriles
k_pico, k_base = PICO / 110, BASE / 110           # lo que llega, en libre
U_crece = CS.velocidad_choque(PICO, k_pico, q_cola, k_cola)
U_baja = CS.velocidad_choque(BASE, k_base, q_cola, k_cola)
print(f"estado de la cola: q = {q_cola:,.0f} veh/h, k = {k_cola:.1f} veh/km, v = {q_cola / k_cola:.1f} km/h")
print(f"velocidad del final de la cola, según la fórmula: al crecer {U_crece:+.2f} km/h; al deshacerse {U_baja:+.2f} km/h")

xf = CS.cola_cola(sim, car, x_max=12.0)
t = sim["t"]
fases = {"crece": (1.3, 2.4, U_crece), "se deshace": (3.2, 4.1, U_baja)}
for nombre, (a, b, U) in fases.items():
    g = (t > a) & (t < b) & np.isfinite(xf)
    pend = np.polyfit(t[g], xf[g], 1)[0]
    print(f"  {nombre}: el final de la cola simulado se mueve a {pend:+.2f} km/h (fórmula: {U:+.2f})")

# %%
perd = 1 - sim["v"] / car["vf"][None, :]
fig = plt.figure(figsize=(11, 7.4))
ax = fig.add_axes([0.08, 0.36, 0.88, 0.54])
im = CS.espacio_tiempo_km(ax, perd.T, car["bordes"], h0=0.0, dt_h=1 / 60)
ax.axhspan(12.0, 13.6, color=viz.SERIES[1], alpha=0.06, lw=0)
ax.text(0.05, 12.8, "cuello: 2 carriles", fontsize=8, color=viz.SERIES[1], va="center")
for nombre, (a, b, U) in fases.items():
    g = (t > a) & (t < b) & np.isfinite(xf)
    CS.recta(ax, t[g][0], xf[g][0], U, t[g][-1] - t[g][0], color=viz.SERIES[1], lw=1.5, ls="--")
ax.text(1.2, 6.3, f"fórmula del choque:\n{U_crece:+.1f} km/h", fontsize=8, color=viz.SERIES[1])
ax.text(3.45, 6.0, f"{U_baja:+.1f} km/h", fontsize=8, color=viz.SERIES[1])
ax.set_xlabel("")
ax.set_title("Una cola de pizarra: pérdida de velocidad 1 − v/v_f (oscuro = cola)", loc="left")
viz.barra_color(fig, im, [0.08, 0.95, 0.3, 0.012], ticks=[0, 0.4, 0.8], titulo="1 − v/v_f", marca=0.4)
ax2 = fig.add_axes([0.08, 0.07, 0.88, 0.2], sharex=ax)
ax2.plot(t, [hora_punta(x) for x in t], color=viz.INK2, label="demanda en la entrada")
ax2.plot(t, sim["q"][:, int(12.0 / 0.2)], color=viz.SERIES[0], label="flujo que entra en el cuello")
ax2.plot(t, sim["q"][:, int(13.6 / 0.2)], color=viz.SERIES[2], ls="--", label="flujo que sale del cuello")
ax2.axhline(cap_b, color=viz.SERIES[1], lw=0.7, ls=":")
ax2.text(0.02, cap_b + 60, "capacidad del cuello", fontsize=7, color=viz.SERIES[1])
ax2.set_ylim(2000, 4800)
ax2.set_ylabel("veh/h")
ax2.set_xlabel("hora de la simulación")
ax2.legend(loc="lower center", fontsize=7, ncol=3)
CS.guardar(fig, "cap3-cola-pizarra")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **La cola nace en el cuello**, cuando la demanda que llega supera los 4,000 veh/h que caben en dos carriles.
#   Su cabeza se queda quieta en el km 12, donde empiezan los dos carriles, toda la hora punta.
# - **El final de la cola es un choque**: retrocede a −5.6 km/h mientras llegan 4,400 veh/h, y se recoge a +7.1 km/h
#   cuando vuelven a llegar 3,000. Las rectas discontinuas son la fórmula $U = (q_2 - q_1)/(k_2 - k_1)$ escrita antes
#   de simular: la simulación las sigue al primer decimal. El CTM no sabe nada de choques; los fabrica él solo.
# - **El panel de abajo es la caída de capacidad en acción**: antes de la cola, el cuello llega a pasar sus 4,000
#   veh/h; con la cola formada, solo 3,824 ($(1 - \Delta) C$). La diferencia entre lo que llega y lo que sale se
#   queda en la cola, y por eso crece.
# - La forma es la del capítulo 1: un triángulo con la cabeza quieta y el final que va y vuelve. La cola de pizarra se
#   deshace más deprisa de lo que creció porque al final la diferencia entre lo que sale y lo que llega es mayor
#   (824 frente a 576 veh/h).
#
# Lo mismo, como perfiles de densidad en cinco instantes:

# %%
instantes = [0.75, 1.5, 2.5, 3.5, 4.5]
fig, axes = plt.subplots(len(instantes), 1, figsize=(10, 7.6), sharex=True)
for ax, h in zip(axes, instantes):
    f = int(np.argmin(np.abs(t - h)))
    ax.fill_between(car["x"], 0, sim["k"][f] / car["carriles"], step="mid", color=viz.SERIES[0], alpha=0.25, lw=0)
    ax.step(car["x"], sim["k"][f] / car["carriles"], where="mid", color=viz.SERIES[0])
    ax.axhline(car["kc"][0] / 3, color=viz.INK2, lw=0.6, ls=":")
    ax.axvspan(12.0, 13.6, color=viz.SERIES[1], alpha=0.06, lw=0)
    ax.set_ylim(0, 60)
    ax.set_ylabel("veh/km/carril", fontsize=7)
    ax.text(0.1, 45, f"t = {int(h)}:{round(60 * (h % 1)):02d} h", fontsize=8, color=viz.INK)
axes[0].text(15.9, car["kc"][0] / 3 + 2, "densidad crítica", fontsize=7, color=viz.INK2, ha="right")
axes[-1].set_xlabel("posición (km); el tráfico va hacia la derecha")
axes[0].set_title("La densidad a lo largo de la carretera en cinco instantes", loc="left")
CS.guardar(fig, "cap3-perfiles")
plt.show()

# %% [markdown]
# Antes de la hora punta la densidad es baja y uniforme. A la 1:30 hay un escalón: detrás del cuello, una cola de
# ~40 veh/km por carril; delante, tráfico libre. A las 2:30 la cola ocupa casi 8 km. A las 3:30 se está recogiendo
# por detrás, y a las 4:30 no queda nada. En el cuello mismo (sombreado) la densidad por carril es mayor que delante:
# los mismos coches caben en dos carriles.
#
# Y en movimiento (se guarda como GIF en `figures/es/cap3-cola.gif`):

# %%
fig, (axr, axk) = plt.subplots(2, 1, figsize=(8, 3.6), gridspec_kw={"height_ratios": [1, 2.2]}, sharex=True)
fotos = list(range(0, len(t), 3))
ln, = axk.step(car["x"], sim["k"][0] / car["carriles"], where="mid", color=viz.SERIES[0])
axk.axhline(car["kc"][0] / 3, color=viz.INK2, lw=0.6, ls=":")
axk.set_ylim(0, 60)
axk.set_xlim(0, 16)
axk.set_ylabel("veh/km/carril")
axk.set_xlabel("posición (km)")
reloj = axr.text(0.0, 1.25, "", fontsize=9, color=viz.INK, transform=axr.transAxes)


def dibujar(f):
    axr.clear()
    CS.mapa_carretera(axr, car, np.clip(perd[f], 0, 0.8))
    axr.set_xlim(0, 16)
    reloj = axr.text(0.0, 1.15, f"t = {int(t[f])}:{int(round(60 * (t[f] % 1))):02d} h · demanda "
                     f"{hora_punta(t[f]):,.0f} veh/h · oscuro = lento", fontsize=8, color=viz.INK, transform=axr.transAxes)
    ln.set_ydata(sim["k"][f] / car["carriles"])
    return ln, reloj


anim = FuncAnimation(fig, dibujar, frames=fotos, blit=False)
anim.save(viz.carpeta() / "cap3-cola.gif", writer=PillowWriter(fps=10), dpi=80)
plt.close(fig)
print(f"GIF: {len(fotos)} fotos, {(viz.carpeta() / 'cap3-cola.gif').stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# ![La cola de pizarra en movimiento](../../figures/es/cap3-cola.gif)
#
# ## 7. Tres experimentos
#
# ### 7a. ¿Cuánto importa la caída de capacidad?
#
# La misma hora punta con tres caídas: ninguna, la del gemelo (4.4 %) y la mediana medida en los cuellos de estos datos
# (7.6 %). Se mide el largo máximo de la cola, cuánto dura y las **horas de coche en cola**: la suma, para todos los
# coches, del tiempo que pasaron en ella.

# %%
filas = []
for d in (0.0, 0.044, 0.076):
    s_ = CS.simular(car, hora_punta, horas=6.0, delta=d, cada_s=60, k0=K0)
    en = (s_["v"] <= 0.6 * car["vf"][None, :])
    largo = en.sum(1) * car["dx"]
    horas_cola = np.sum((s_["k"] * car["dx"])[en]) / 60
    q2 = (1 - d) * cap_b
    filas.append({"caída Δ": d, "descarga del cuello (veh/h)": q2, "largo máximo (km)": largo.max(),
                  "duración (h)": en.any(1).sum() / 60, "horas de coche en cola": horas_cola,
                  "U al crecer (km/h)": CS.velocidad_choque(PICO, k_pico, q2, kj3 - q2 / w3)})
caida = pd.DataFrame(filas).set_index("caída Δ")
caida.round(2)

# %% [markdown]
# **Lectura.** Con la misma demanda, pasar de no tener caída a la mediana de estos datos (el cuello deja pasar un
# 7.6 % menos con cola) alarga la cola máxima de 6.6 a 10.6 km, y multiplica por 2.5 las horas de coche en cola. Una caída de
# capacidad pequeña tiene un efecto grande porque lo que hace crecer la cola es la **diferencia** entre lo que llega y
# lo que sale, y esa diferencia es pequeña: aquí, 400 veh/h sin caída frente a 704 con la caída mediana.
#
# ### 7b. Una onda dentro de la cola
#
# Durante la cola, a la 1:45, un incidente cierra media autopista justo después del cuello durante 10 minutos. En
# congestión, la sección 2 predice que esa perturbación viaja **hacia atrás a $w$**.

# %%
inc = (13.6, 14.0, 1.75, 1.75 + 10 / 60, 0.5)
sim_i = CS.simular(car, hora_punta, horas=5.0, delta=DELTA, cada_s=60, k0=K0, incidente=inc)
dk = (sim_i["k"] - sim["k"]) / car["carriles"][None, :]
fig, ax = plt.subplots(figsize=(10, 4.4))
im = CS.espacio_tiempo_km(ax, dk.T, car["bordes"], h0=0, dt_h=1 / 60, cmap=viz.DIV, norm=TwoSlopeNorm(0, -30, 30))
i12 = int(round(12.0 / car["dx"])) - 1                  # última celda de 3 carriles antes del cuello
t_entra = t[np.flatnonzero(dk[:, i12] > 5)[0]]          # cuando la perturbación entra en la cola
CS.recta(ax, t_entra, 12.0, -w3, 0.25, color=viz.INK, lw=1.2, ls="--")
ax.text(t_entra + 0.28, 10.0, f"pendiente −w = −{w3:.1f} km/h", fontsize=8, color=viz.INK)
ax.set_xlim(1.4, 3.6)
ax.set_ylim(4, 16)
ax.set_title("Lo que cambia la densidad un incidente de 10 min (rojo = más coches por km)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.03, label="Δk (veh/km/carril)")
CS.guardar(fig, "cap3-onda-incidente")
plt.show()

# %% [markdown]
# **Lectura.** La franja roja es la perturbación: más coches por km detrás del incidente. Primero llena el cuello
# (km 12–13.6) y, al entrar en la cola, viaja hacia atrás por dentro de ella exactamente con la pendiente $-w$ (la recta
# discontinua). Por delante del incidente (km 14–16, azul), mientras dura, pasan menos coches. Cuando la franja llega al
# final de la cola, hacia el km 6, lo empuja hacia atrás: la cola queda más larga que sin incidente (la banda roja que
# sigue al final) y tarda más en deshacerse (la banda de la derecha). Es lo que siente un conductor
# en una cola cuando, sin motivo aparente, todos frenan: la noticia de algo que pasó kilómetros más adelante, minutos
# antes.
#
# ### 7c. La franja biestable
#
# Ahora una demanda **constante** de 3,900 veh/h: menos que la capacidad del cuello (4,000), pero más que lo que
# descarga con cola (3,824). ¿Hay cola o no? Se simula dos veces: tal cual, y con un frenazo de 5 minutos en el cuello
# a la 1:00.

# %%
constante = lambda t_: 3900.0  # noqa: E731
K0b = np.full(car["nc"], 3900.0 / 110)
sin = CS.simular(car, constante, horas=4.0, delta=DELTA, cada_s=60, k0=K0b)
con = CS.simular(car, constante, horas=4.0, delta=DELTA, cada_s=60, k0=K0b, incidente=(12.0, 13.6, 1.0, 1.0 + 5 / 60, 0.7))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, s_, tit in ((axes[0], sin, "sin perturbación"), (axes[1], con, "con un frenazo de 5 min a la 1:00")):
    im = CS.espacio_tiempo_km(ax, (1 - s_["v"] / car["vf"][None, :]).T, car["bordes"], dt_h=1 / 60)
    ax.set_title(tit, loc="left", fontsize=10)
    ax.set_xlabel("hora de la simulación")
axes[1].set_ylabel("")
CS.guardar(fig, "cap3-biestable")
plt.show()
for nombre, s_ in (("sin perturbación", sin), ("con frenazo", con)):
    en = s_["v"] <= 0.6 * car["vf"][None, :]
    print(f"{nombre}: cola a las 4:00 de {en[-1].sum() * car['dx']:.1f} km")

# %% [markdown]
# **Lectura.** Con exactamente la misma demanda, sin perturbación la carretera va libre las cuatro horas, y con un
# frenazo de 5 minutos se forma una cola que **no se deshace**: una vez formada, el cuello solo descarga 3,824 veh/h y
# siguen llegando 3,900. Entre la descarga con cola y la capacidad hay una **franja biestable** (Jin, Gan y Lebacque,
# pp. 11–12): los dos estados son posibles y decide una perturbación. Volverá en el capítulo 6, porque explica parte
# de por qué es tan difícil predecir dónde nace una cola.

# %% [markdown]
# ## 8. Lo medido: la cola del 13 de junio
#
# La cola de pizarra sigue la fórmula del choque al primer decimal. ¿Y la cola real del capítulo 1 (`D12_I5_N`, 13 de
# junio de 2030)? Se mide la velocidad de su final en cada fase, y se compara con la fórmula usando los estados
# medidos a cada lado: los tramos libres justo antes del final (lo que llega) y los primeros tramos dentro de la cola.
# Se usan flujos y densidades **totales**, no por carril: los coches se conservan en total, y el número de carriles
# cambia de un tramo a otro.

# %%
D = CS.dia("D12_I5_N", "2030-06-13")
H = np.arange(288) / 12
cola = (D["v"] <= 0.6 * D["vf"][:, None]) & D["elig"]
zona = (D["mp"] > 50) & (D["mp"] < 70)
fin = np.array([np.flatnonzero(cola[:, t_] & zona).min() if (cola[:, t_] & zona).sum() >= 2 else -1 for t_ in range(288)])
x_fin = np.where(fin >= 0, D["mp"][np.maximum(fin, 0)], np.nan)
filas = []
for nombre, (a, b) in {"crece (14:00–17:10)": (14.0, 17.2), "se deshace (17:25–19:00)": (17.4, 19.0)}.items():
    g = (H >= a) & (H < b) & np.isfinite(x_fin)
    medida = np.polyfit(H[g], x_fin[g], 1)[0]
    est = []
    for t_ in np.flatnonzero(g):
        i = fin[t_]
        arriba = [j for j in range(i - 4, i) if j >= 0 and D["elig"][j, t_] and not cola[j, t_]]
        dentro = [j for j in range(i, i + 4) if D["elig"][j, t_] and cola[j, t_]]
        if arriba and dentro:
            est.append([D["q"][arriba, t_].mean(), D["k"][arriba, t_].mean(), D["q"][dentro, t_].mean(),
                        D["k"][dentro, t_].mean()])
    q1, k1, q2, k2 = np.mean(est, axis=0)
    filas.append({"fase": nombre, "medida (km/h)": medida, "fórmula (km/h)": CS.velocidad_choque(q1, k1, q2, k2),
                  "q llega (veh/h)": q1, "q en la cola (veh/h)": q2, "k llega (veh/km)": k1, "k en la cola (veh/km)": k2,
                  "Δq que haría falta (veh/h)": medida * (k2 - k1)})
real = pd.DataFrame(filas).set_index("fase")
real.round(1)

# %% [markdown]
# **Lectura.**
#
# - **Al deshacerse**, la fórmula acierta el sentido y el orden de magnitud: el final de la cola real avanza a +7.0 km/h
#   y la fórmula con los estados medidos da +4.6.
# - **Al crecer, falla**: el final retrocede a −3.3 km/h, pero los flujos medidos a los dos lados son casi iguales
#   (7,161 frente a 7,056 veh/h), y la fórmula da −0.9. Para retroceder a −3.3 km/h, a la cola tienen que llegar unos
#   400 veh/h más de los que salen, y los detectores ven 105.
# - En las dos fases, a la cuenta le faltan **unos 300 veh/h, el 4 % del flujo**. Es la diferencia que separa una cola
#   que crece de una que se queda quieta, y es del tamaño de lo que mete o saca una sola rampa entre el detector y el
#   final de la cola.
# - El lab lo midió en grande (H2): aplicada a miles de colas con
#   los flujos medidos cada 5 minutos, la fórmula predice desplazamientos del final de 1.7 km de mediana en 30 minutos,
#   cuando los reales son de 0.3 km, y sin correlación entre ambos. **La física es correcta; lo que falta es medir lo
#   que llega con la precisión que la física exige.** Es la primera aparición del muro de la información (capítulo 8).
#
# ### La caída de capacidad, en un cuello real
#
# El lab localizó los cuellos de cada corredor en los datos (`src/cuellos.py`): un **cuello habitual** es el tramo justo
# aguas abajo de la cabeza de una cola que se repite al menos 20 veces, y su **descarga** es la mediana del flujo que
# deja pasar mientras la cola existe. Se compara con lo más que pasó por él sin cola, en el cuello de la cola del
# 13 de junio.

# %%
C = datos.cubo_train("D12_I5_N")
cu = CU.cuellos("D12_I5_N", C, np.arange(len(C["days"])))
hab = cu[cu.habitual].copy()
print(f"cuellos habituales en D12_I5_N: {len(hab)}; descarga/capacidad publicada: mediana {hab.ratio.median():.3f}")
c0 = hab[(hab.link_cuello.isin(D["links"][(D["mp"] > 64) & (D["mp"] < 68)]))].sort_values("n_cabeza").iloc[-1]
j = int(c0.j)
en_cola_cab = CU.cola(C)[:, int(c0.i)]
q_j = C["q"][:, j]
libre_j = C["elig"][:, j] & ~en_cola_cab & ~CU.cola(C)[:, j]
print(f"cuello {c0.link_cuello} (km {C['mp'][j]:.1f}, {C['lanes'][j]:.0f} carriles; cabeza {c0.link}): "
      f"capacidad publicada {c0.cap_cuello:,.0f} veh/h")
print(f"  sin cola, percentil 99 del flujo: {np.percentile(q_j[libre_j], 99):,.0f} veh/h")
print(f"  con cola detrás, mediana del flujo: {c0.descarga:,.0f} veh/h  → caída Δ ≈ "
      f"{1 - c0.descarga / np.percentile(q_j[libre_j], 99):.3f} frente al máximo sin cola")
d0 = list(C["days"]).index("2030-06-13")
fig, ax = plt.subplots(figsize=(10, 3.4))
ok = C["elig"][d0, j]
ax.plot(H, np.where(ok, q_j[d0], np.nan), color=viz.SERIES[0], label=f"flujo en el cuello {c0.link_cuello}")
sombra = np.isfinite(x_fin)  # la cola principal del 13 de junio existe
ax.fill_between(H, 0, 1, where=sombra, transform=ax.get_xaxis_transform(), color=viz.SERIES[1], alpha=0.12, lw=0,
                label="hay cola detrás del cuello")
ax.axhline(c0.cap_cuello, color=viz.INK2, ls=":", lw=0.8)
ax.text(23.8, c0.cap_cuello + 80, "capacidad publicada", fontsize=7, color=viz.INK2, ha="right")
ax.axhline(c0.descarga, color=viz.SERIES[1], ls="--", lw=0.8)
ax.text(0.2, c0.descarga + 80, "descarga con cola (mediana de nueve meses)", fontsize=7, color=viz.SERIES[1])
ax.set_xticks(range(0, 25, 3))
ax.set_xlabel("hora del día (13 de junio de 2030)")
ax.set_ylabel("veh/h (total)")
ax.legend(loc="lower center", fontsize=7)
ax.set_title("La caída de capacidad en un cuello real", loc="left")
CS.guardar(fig, "cap3-cuello-real")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - Por la mañana el cuello lleva lo que le llega, y el flujo sube con la hora. Cuando se forma la cola detrás
#   (sombreado, de 13:40 a 19:00), su flujo **se queda clavado** durante cinco horas en ~6,250 veh/h: lo que el cuello
#   deja pasar con cola. Es el 79 % de su capacidad publicada (7,949 veh/h).
# - La caída respecto a lo más que pasó por él sin cola es pequeña (un 3 %). Con lecturas de 5 minutos es difícil de
#   medir; Cassidy y Bertini la midieron con curvas acumuladas cada 20–30 s. Lo que sí se mide bien es la **descarga**
#   de cada cuello: en los 228 cuellos habituales de los diez corredores es en mediana el 92.4 % de la capacidad
#   publicada, uno de cada cinco descarga por debajo del 80 % (como este), y se repite de un mes a otro con una
#   correlación de 0.981 (capítulo 4). Es el parámetro que más va a importar al construir el gemelo.
#
# ## Resumen
#
# - **Conservación**: $\partial k/\partial t + \partial q/\partial x = 0$. Sale de contar coches en una caja.
# - **LWR**: con $q = Q(k)$, los cambios de densidad viajan a $Q'(k)$: a $+v_f$ en libre y a $-w$ en congestión.
# - **Choques**: el final de una cola se mueve a $U = (q_2 - q_1)/(k_2 - k_1)$. Crece si llega más de lo que sale.
# - **Cuellos**: pasa $\min\{D, S\}$; con cola, como mucho $(1 - \Delta)C$. Entre esa descarga y la capacidad, la
#   carretera es biestable.
# - **CTM**: cuatro líneas de código reproducen todo lo anterior y conservan los coches exactamente.
# - **Con datos reales**, la física acierta en la forma y en la velocidad de los frentes cuando las diferencias de
#   flujo son grandes, y se queda corta cuando dependen de unos pocos cientos de coches por hora que no se miden bien.
#
# ## Para pensar
#
# 1. En la sección 6, la cola se deshace más deprisa de lo que crece. ¿Podrías diseñar una hora punta (con la misma
#    carretera) en la que crezca deprisa y se deshaga despacio? Usa la fórmula del choque antes de simular.
# 2. El CTM exige $v_f\,\Delta t \le \Delta x$. ¿Qué pasaría físicamente, en el modelo, si un coche pudiera saltarse una
#    celda entera en un tic? (Pista: piensa en qué celda «ve» la oferta.)
# 3. En la franja biestable, ¿qué estado elegirías como «normal» si fueras el ingeniero de la autopista? ¿Qué podrías
#    hacer para que una perturbación no rompa el flujo? (Así nacen los semáforos en los accesos, el *ramp metering*.)
