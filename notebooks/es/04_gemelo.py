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
# # El tráfico con datos · 4. El gemelo: el modelo de celdas en el corredor real
#
# La cola de pizarra del capítulo 3 obedecía la física al primer decimal. Pero la pizarra lo sabía todo: dónde estaba
# el cuello, cuánto descargaba y cuántos coches llegaban. En el corredor real hay que **descubrirlo**. Este capítulo
# cuenta cómo se construyó el **gemelo** del lab, un CTM del corredor real, y qué tal reproduce lo medido:
#
# 1. qué cambia de la pizarra a la autopista;
# 2. los cuellos de botella, medidos en los datos;
# 3. cómo se fue arreglando el gemelo, una pieza física cada vez;
# 4. el gemelo en marcha: lo medido frente a lo simulado, y frente a la regla más simple;
# 5. dónde se equivoca, y por qué.
#
# El código del gemelo está en `src/gemelo.py` (celdas y reglas), `src/cuellos.py` (los
# cuellos) y `src/gemelo_t2.py` (el pronóstico a 30 minutos).

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # como mucho 4 hilos

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
import cuellos as CU  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import gemelo as G  # noqa: E402
import gemelo_t1 as GT1  # noqa: E402
import gemelo_t2 as GT2  # noqa: E402
import viz  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)
PANELES = ["D12_I5_N", "D7_I405_N"]
CUBOS = {p: datos.cubo_train(p) for p in PANELES}
for p, c in CUBOS.items():
    c["sentido"] = datos.sentido(p)
    c["feb"] = np.array([str(d).startswith("2031-02") for d in c["days"]])
    print(f"{p}: {len(c['links'])} tramos, {len(c['days'])} días ({c['feb'].sum()} de febrero)")

# %% [markdown]
# ## 1. De la pizarra a la autopista
#
# | | Pizarra (capítulo 3) | Corredor real |
# |---|---|---|
# | Tramos | celdas iguales de 200 m | de 10 m a 7.8 km, cada uno con su detector |
# | Parámetros | los mismos en toda la vía | $v_f$, $C$, $k_{jam}$ de cada tramo, de `fd_parameters.csv` |
# | Cuellos | uno, conocido | decenas por corredor, por descubrir |
# | Lo que llega | la demanda que se le pide | lo que mide un detector en el borde, con huecos y ruido |
# | Rampas | ninguna | 972 publicadas, que mueven poco y mal (sección 3) |
#
# Las celdas se construyen así (`gemelo.celdas`): cada tramo se parte en celdas de 0.5 km como mucho, y las que miden
# menos de lo que un coche recorre en un tic de 6 s (~0.2 km) se unen a la siguiente, para que se cumpla la condición
# de estabilidad del capítulo 3. Cada celda toma la capacidad menor de sus tramos: el cuello manda. El gemelo trabaja
# entre **bordes**, los tramos donde impone lo que mide el detector: el primero y el último del corredor, y los pocos
# donde los parámetros publicados dan $w > v_f$ y el modelo no está definido.

# %%
filas = []
for p, c in CUBOS.items():
    fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
    lon, vf, cap, kj, kc = (fd[x].to_numpy(float) for x in ["length_km", "free_speed_kmh", "capacity_vph", "k_jam",
                                                            "critical_density"])
    L = len(lon)
    bordes = sorted({0, L - 1} | set(np.flatnonzero(cap / (kj - kc) > vf).tolist()))
    nc = sum(G.celdas(lon[b0 + 1:b1], vf[b0 + 1:b1], cap[b0 + 1:b1], kj[b0 + 1:b1], kc[b0 + 1:b1])["nc"]
             for b0, b1 in zip(bordes[:-1], bordes[1:]) if b1 - b0 > 1)
    filas.append({"corredor": p, "tramos": L, "km": lon.sum(), "tramos de borde": len(bordes), "celdas del gemelo": nc})
pd.DataFrame(filas).set_index("corredor").round(1)

# %% [markdown]
# ## 2. Los cuellos, medidos en los datos
#
# El lab localiza los cuellos sin mirar ningún mapa (`src/cuellos.py`, definiciones de H1):
#
# - una **cabeza de cola** es un tramo en cola cuyo vecino de aguas abajo, con lectura fiable, va libre;
# - el **cuello** es ese vecino de aguas abajo, y es **habitual** si su tramo de cabeza lo fue al menos 20 veces;
# - su **descarga** es la mediana del flujo que deja pasar mientras tiene la cola detrás.
#
# Se calibran con junio–enero y se comprueban en febrero, un mes que no se usó.

# %%
filas, cal, feb = [], {}, {}
for p, c in CUBOS.items():
    cal[p] = CU.cuellos(p, c, ~c["feb"])
    feb[p] = CU.cuellos(p, c, c["feb"])
    h = cal[p][cal[p].habitual]
    b = CU.tasas_base(p)
    lect_feb = feb[p].n_cabeza.sum()
    en_hab = feb[p][feb[p].i.isin(h.i)].n_cabeza.sum()
    filas.append({"corredor": p, "cuellos habituales": len(h),
                  "con caída de capacidad publicada": h.caida_capacidad.mean(),
                  "  (todos los tramos)": b["caida_capacidad"] / b["n"],
                  "descarga / capacidad (mediana)": h.ratio.median(), "descargan < 80 %": (h.ratio < 0.8).mean(),
                  "cabezas de febrero en un cuello habitual": en_hab / lect_feb})
pd.DataFrame(filas).set_index("corredor").T.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.5, 1]})
p = "D12_I5_N"
c = CUBOS[p]
h = cal[p][cal[p].habitual]
fd = datos.network(p)["fd"].set_index("link_id").reindex(c["links"])
cap_l = fd.capacity_vph.to_numpy() / fd.lanes.to_numpy()
ax = axes[0]
ax.step(c["mp"], fd.capacity_vph.to_numpy(), where="post", color=viz.MISSING, lw=1, label="capacidad publicada")
grupos = [(h.ratio >= 0.95, viz.SERIES[0], "descarga ≥ 95 % de su capacidad"),
          ((h.ratio >= 0.8) & (h.ratio < 0.95), viz.SERIES[3], "entre el 80 y el 95 %"),
          (h.ratio < 0.8, viz.SERIES[1], "por debajo del 80 %")]
for m, col, etq in grupos:
    ax.scatter(c["mp"][h.j[m]], h.descarga[m], s=np.clip(h.n_cabeza[m] / 8, 8, 160), color=col, edgecolors=viz.INK,
               linewidths=0.3, zorder=3, label=etq)
ax.set_xlabel("kilómetro de D12_I5_N")
ax.set_ylabel("veh/h (total)")
leg = ax.legend(loc="lower left", fontsize=7, markerscale=0.6)
ax.set_title("Dónde están los cuellos y cuánto descargan con cola", loc="left", fontsize=10)
viz.nota(fig, "Cada punto es un cuello habitual (junio–enero); su tamaño, cuántas veces tuvo una cola detrás.")
ax = axes[1]
for j, p_ in enumerate(PANELES):
    m = cal[p_][cal[p_].habitual].merge(feb[p_][feb[p_].n_cabeza >= 10][["i", "ratio"]], on="i", suffixes=("", "_feb"))
    ax.scatter(m.ratio, m.ratio_feb, s=10, color=viz.SERIES[j], label=f"{p_} ({len(m)} cuellos)")
    print(f"{p_}: correlación de la descarga/capacidad, jun–ene frente a febrero: {np.corrcoef(m.ratio, m.ratio_feb)[0, 1]:.3f}")
ax.plot([0.3, 1.1], [0.3, 1.1], color=viz.INK2, lw=0.6, ls=":")
ax.set_xlabel("descarga/capacidad, junio–enero")
ax.set_ylabel("descarga/capacidad, febrero")
ax.legend(fontsize=7)
ax.set_title("Cada cuello descarga lo mismo cada mes", loc="left", fontsize=10)
CS.guardar(fig, "cap4-cuellos")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **Las colas nacen siempre en los mismos sitios.** El 98–99 % de las lecturas de cabeza de cola de febrero caen en
#   un cuello habitual de junio–enero (en los diez corredores, el 99.3 %).
# - **Los cuellos están donde la física dice**: justo aguas abajo de una caída de la capacidad publicada, mucho más a
#   menudo que un tramo cualquiera (aquí, el 87 % y el 69 % de los cuellos frente al 33 % y el 20 % de todos los
#   tramos; en los diez corredores, el 75 % de los 228 cuellos habituales frente al 31 %).
# - **Cada cuello tiene su descarga**, casi siempre por debajo de su capacidad publicada (mediana 92.4 % en los diez
#   corredores) y a veces muy por debajo: uno de cada cinco descarga menos del 80 %. Es la caída de capacidad del
#   capítulo 3, más la parte que se lleva una incorporación.
# - **Y la repite cada mes**: la descarga de febrero está sobre la diagonal (correlación 0.97 y 0.91 en estos dos
#   corredores; 0.981 en los diez).
#   Es un parámetro físico del cuello, no una casualidad del mes. Por eso se puede **calibrar**: medirlo en unos meses y
#   usarlo en otro.

# %% [markdown]
# ## 3. Cómo se arregló el gemelo, una pieza física cada vez
#
# El lab no construyó el gemelo de una vez. Siguió un orden: **primero reproducir lo medido, luego
# calibrar, luego rellenar**. Cada paso fue una hipótesis con su criterio de rechazo escrito antes de medir
# (H6d–H6g). El banco de pruebas: febrero de 2031, los diez
# corredores; en cada lectura de 5 minutos se le da al gemelo el estado medido y se le deja correr; a los 15 minutos se
# compara con lo que pasó. El rival es la **persistencia**, «todo sigue como ahora».
#
# | Paso | Pieza física | En la carretera | Error a 15 min en lo no libre (km/h) |
# |---|---|---|---:|
# | H6d | el CTM con lo publicado | el cuello deja pasar su capacidad publicada y la cola se le vacía | 29.1 |
# | H6e | la descarga de cada cuello (228 parámetros) | cada cuello deja pasar lo que de verdad deja con cola | 24.8 |
# | H6f | un borde de celda en cada cuello | la cabeza de la cola deja de escaparse (en la cabeza: de 41.7 a 28.7) | 22.8 |
# | H6g | sin las rampas publicadas | desaparecen las colas fantasma (en libre: de 7.8 a 5.4) | 22.3 |
# | — | **persistencia** | «todo sigue como ahora» | **15.6** |
#
# Cada fila es una frase de tráfico:
#
# - **H6e**: con la capacidad publicada, el cuello del gemelo dejaba pasar más coches de los que pasan, y la cola se le
#   vaciaba en minutos. Decirle a cada cuello cuánto descarga bajó el error 4.3 km/h, y hizo falta un número por cuello:
#   con un solo cociente para todos, el error subía 3.2 km/h.
# - **H6f**: cuando la cabeza de una cola y la salida de su cuello caían en la misma celda, la celda quedaba medio
#   parada y medio libre, su densidad media no llegaba a la de cola, y la ley del cuello no se activaba. Dibujar el
#   borde de la celda justo en el cuello (como piden Wang y Papageorgiou 2005, p. 145) arregló la cabeza.
# - **H6g**: las rampas publicadas no mueven el tronco: cuando el neto de rampas de un tramo sube o baja, el salto de
#   flujo del tronco no lo acompaña (correlación 0.003). El simulador tenía rampas en esos sitios, pero con otros
#   flujos. Quitarlas eliminó coches falsos; a cambio, el final de la cola se quedó corto.
#
# Y hubo un error de los que enseñan: hasta H6d, el gemelo corría **al revés** en cinco corredores, porque la topología
# publicada dice que en los corredores S y W el tráfico va hacia kilómetros decrecientes, y en los datos va hacia
# crecientes. Lo delató la propia física: las colas tenían la cabeza quieta en su extremo de kilómetro mayor. Corregirlo bajó el error en esos corredores de 57.8 a 37.8 km/h.
#
# El gemelo final, el de H6g, es el que se usa en el resto de la serie. Se corre ahora.

# %% [markdown]
# ## 4. El gemelo en marcha
#
# Para cada lectura de febrero, cada 5 minutos de las 0:00 a las 23:30, el gemelo arranca con la densidad medida en
# cada tramo ($k = q/v$; donde no hay lectura fiable, la última del día) y corre 30 minutos **sin ninguna corrección**,
# con los bordes quietos en su último valor y los cuellos calibrados con junio–enero (`gemelo_t2.pronostico`, el mismo
# que se usa en la Tarea 2). Su pronóstico a 5, 10, …, 30 minutos se compara con lo medido. El rival, la persistencia,
# repite la velocidad medida en el arranque.

# %%
def ultimo_valor(x):
    """Rellena hacia delante en el tiempo (último eje) cada serie, sin cruzar de un día a otro."""
    n = x.shape[-1]
    idx = np.where(np.isfinite(x), np.arange(n), -1)
    idx = np.maximum.accumulate(idx, axis=-1)
    return np.where(idx >= 0, np.take_along_axis(x, np.maximum(idx, 0), axis=-1), np.nan)


RES = {}
for p, c in CUBOS.items():
    dias = np.flatnonzero(c["feb"])
    desc = GT1.descargas(p, c, ~c["feb"])                      # cuellos calibrados con junio–enero
    vis = c["elig"][dias]
    Kd = np.where(vis, c["q"][dias] / np.maximum(c["v"][dias], 1.0), np.nan)
    Vd = np.where(vis, c["v"][dias], np.nan)
    K_arr = ultimo_valor(Kd)                                   # el estado de arranque: la última lectura del día
    T_ = np.arange(0, 288 - 6)                                 # arranques cada 5 min
    nd, L = len(dias), len(c["links"])
    K0 = K_arr[:, :, T_].transpose(0, 2, 1).reshape(-1, L)     # ventanas = (día, arranque)
    Vg = GT2.pronostico(p, c["links"], c["sentido"], K0, desc).reshape(nd, len(T_), L, 6)
    RES[p] = {"dias": dias, "T": T_, "Vg": Vg, "Vd": Vd, "desc": desc}
    print(f"{p}: {nd * len(T_):,} arranques del gemelo, {len(desc)} cuellos calibrados")

# %%
def errores(p):
    """RMSE (km/h) del gemelo y de la persistencia a cada horizonte, en lo no libre y en lo libre de la verdad."""
    r, c = RES[p], CUBOS[p]
    vf = c["vf"][None, None, :]
    filas = []
    for hz in range(1, 7):
        T_ = r["T"]
        verdad = r["Vd"][:, :, T_ + hz].transpose(0, 2, 1)     # (días, arranques, tramos), como el gemelo
        arranque = r["Vd"][:, :, T_].transpose(0, 2, 1)
        gem = r["Vg"][:, :, :, hz - 1]
        ok = np.isfinite(verdad) & np.isfinite(arranque) & np.isfinite(gem)
        for estado, m in (("no libre", ok & (verdad < 0.9 * vf)), ("libre", ok & (verdad >= 0.9 * vf))):
            filas.append({"corredor": p, "minutos": 5 * hz, "estado": estado, "lecturas": int(m.sum()),
                          "gemelo": np.sqrt(np.mean((gem - verdad)[m] ** 2)),
                          "persistencia": np.sqrt(np.mean((arranque - verdad)[m] ** 2))})
    return pd.DataFrame(filas)


ERR = pd.concat([errores(p) for p in PANELES], ignore_index=True)
ERR[ERR.minutos.isin([5, 15, 30])].set_index(["corredor", "estado", "minutos"]).round(2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, p in zip(axes, PANELES):
    e = ERR[(ERR.corredor == p) & (ERR.estado == "no libre")]
    ax.plot(e.minutos, e.gemelo, marker="o", color=viz.SERIES[2], label="gemelo (física calibrada)")
    ax.plot(e.minutos, e.persistencia, marker="o", color=viz.INK2, label="persistencia («todo sigue igual»)")
    ax.set_xlabel("minutos después del arranque")
    ax.set_title(f"{p}: lecturas no libres de febrero", loc="left", fontsize=10)
    ax.set_xticks(range(5, 31, 5))
axes[0].set_ylabel("RMSE de velocidad (km/h)")
axes[0].legend()
CS.guardar(fig, "cap4-horizonte")
plt.show()

# %% [markdown]
# **Lectura.**
#
# - **A los 5 minutos pierde en los dos corredores**: el gemelo arranca de una foto con huecos, y en su primer paso ya
#   se separa de lo medido; la persistencia, a 5 minutos, casi siempre acierta.
# - **Con el horizonte, la persistencia empeora más deprisa**, porque las colas se mueven y ella no. En **`D7_I405_N`**
#   el gemelo la alcanza antes de los 15 minutos y a los 30 la mejora con claridad (17.2 frente a 22.1 km/h). Es el
#   corredor de más cola de los diez y donde ningún cuello descarga por debajo del 80 % de lo publicado: la física,
#   calibrada, es la buena.
# - En **`D12_I5_N`** el gemelo solo empata a los 30 minutos (28.1 frente a 28.2).
# - Es el patrón de los diez corredores (H6g): a los 15 minutos, el gemelo gana en dos y pierde en los demás; en
#   conjunto, 22.3 km/h frente a 15.6 de la persistencia.
#
# ¿Dónde se equivoca? Un día de febrero de `D12_I5_N`, con el gemelo reiniciado desde lo medido cada 30 minutos:

# %%
p = "D12_I5_N"
r, c = RES[p], CUBOS[p]
fecha = "2031-02-12"
d = int(np.flatnonzero(np.array([str(x) for x in c["days"][r["dias"]]]) == fecha)[0])
dia_sim = np.full((len(c["links"]), 288), np.nan)
for T0 in range(0, 282, 6):                                   # cada 30 min, un arranque nuevo
    dia_sim[:, T0 + 1:T0 + 7] = r["Vg"][d, T0]
real = r["Vd"][d]
bordes_km = np.r_[c["mp"], c["mp"][-1] + c["length"][-1]]
h0, h1 = 12, 21
sl = slice(h0 * 12, h1 * 12)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharex=True, sharey=True)
perd = lambda v: 1 - v / c["vf"][:, None]  # noqa: E731
im0 = CS.espacio_tiempo_km(axes[0], perd(real)[:, sl], bordes_km, h0=h0)
CS.espacio_tiempo_km(axes[1], perd(dia_sim)[:, sl], bordes_km, h0=h0)
im2 = CS.espacio_tiempo_km(axes[2], (dia_sim - real)[:, sl], bordes_km, h0=h0, cmap=viz.DIV,
                           norm=TwoSlopeNorm(0, -60, 60))
for ax, tit in zip(axes, ["lo medido", "el gemelo, reiniciado cada 30 min", "error: gemelo − medido (km/h)"]):
    ax.set_title(tit, loc="left", fontsize=10)
    ax.set_ylim(20, 72.6)
for ax in axes[1:]:
    ax.set_ylabel("")
fig.subplots_adjust(top=0.8, wspace=0.06)
viz.barra_color(fig, im0, [0.13, 0.92, 0.2, 0.015], ticks=[0, 0.4, 0.8], titulo="1 − v/v_f", marca=0.4)
viz.barra_color(fig, im2, [0.68, 0.92, 0.2, 0.015], titulo="azul = el gemelo va más lento; rojo = más rápido")
viz.suptitulo(fig, f"{p}, {fecha}, de {h0}:00 a {h1}:00", y=1.0)
CS.guardar(fig, "cap4-dia")
plt.show()

# %% [markdown]
# **Lectura.** El gemelo reproduce **dónde** están las colas y su **cuerpo**: lo oscuro del centro coincide. Los
# errores se concentran en los **bordes** de la cola: franjas rojas (el gemelo va libre donde la realidad ya está en
# cola) y azules (el gemelo sigue en cola donde la realidad ya se liberó), sobre todo al final de la cola, el extremo de
# aguas arriba, que es el que se mueve. Cada 30 minutos el gemelo se reinicia desde lo medido y el error vuelve a
# empezar.
#
# ## 5. Dónde se equivoca, y por qué
#
# Se clasifica cada lectura de febrero por su posición respecto de la cola en ese momento (lo medido):
#
# - **cabeza**: en cola, con el vecino de aguas abajo libre;
# - **final**: en cola, con el vecino de aguas arriba libre;
# - **cuerpo**: en cola, con los dos vecinos en cola;
# - **antes de la cola**: libre, con el vecino de aguas abajo en cola (donde la cola va a llegar si crece).

# %%
def posiciones(V, vf):
    """Clase de cada lectura (días, tramos, pasos) según su posición respecto de la cola medida."""
    q = V <= 0.6 * vf[None, :, None]
    lib = np.isfinite(V) & ~q
    abajo_lib = np.zeros_like(q)
    abajo_lib[:, :-1] = lib[:, 1:]
    arriba_lib = np.zeros_like(q)
    arriba_lib[:, 1:] = lib[:, :-1]
    abajo_q = np.zeros_like(q)
    abajo_q[:, :-1] = q[:, 1:]
    return {"cabeza": q & abajo_lib, "final": q & arriba_lib & ~abajo_lib, "cuerpo": q & ~abajo_lib & ~arriba_lib,
            "antes de la cola": lib & abajo_q}


filas = []
hz = 3  # 15 minutos
for p in PANELES:
    r, c = RES[p], CUBOS[p]
    T_ = r["T"]
    verdad = r["Vd"][:, :, T_ + hz]                          # (días, tramos, arranques)
    arranque = r["Vd"][:, :, T_]
    gem = r["Vg"][:, :, :, hz - 1].transpose(0, 2, 1)
    ok = np.isfinite(verdad) & np.isfinite(arranque) & np.isfinite(gem)
    for nombre, m in posiciones(verdad, c["vf"]).items():
        m = m & ok
        filas.append({"corredor": p, "posición": nombre, "lecturas": int(m.sum()),
                      "gemelo": np.sqrt(np.mean((gem - verdad)[m] ** 2)),
                      "sesgo del gemelo": np.mean((gem - verdad)[m]),
                      "persistencia": np.sqrt(np.mean((arranque - verdad)[m] ** 2))})
POS = pd.DataFrame(filas).set_index(["corredor", "posición"])
POS.round(1)

# %% [markdown]
# **Lectura.**
#
# - **En el cuerpo de la cola** está su menor error (19 km/h en `D12_I5_N`; 11 en `D7_I405_N`, donde mejora a la
#   persistencia) y casi sin sesgo: lo que pasa dentro de una cola lo fijan el cuello y el triángulo, y los dos están
#   calibrados.
# - **En la cabeza** se equivoca como la persistencia (27–31 km/h): está quieta en el cuello, y el cuello está bien
#   puesto (H6f).
# - **En el final de la cola y justo antes**, el error es el más grande (36–51 km/h), y el **sesgo** dice hacia dónde:
#   en el final, el gemelo va demasiado rápido (+17 a +31 km/h: deja libre lo que ya es cola) y justo antes, demasiado
#   lento (−18 a −29: pone cola donde aún no la hay). El final de su cola está en otro sitio.
#
# **Por qué.** El final de una cola es un choque, y su velocidad es $U = (q_2 - q_1)/(k_2 - k_1)$ (capítulo 3). El
# gemelo sabe $q_2$ y $k_2$ (los fija el cuello), pero $q_1$, **lo que llega**, lo saca del borde de arriba, que está a
# kilómetros, y entre medias el tronco gana y pierde coches por rampas cuyo flujo real no se publica. En el capítulo 3
# bastaban ~300 veh/h de error en lo que llega para estropear la velocidad del final; en 15 minutos, 200 veh/h de
# error son medio kilómetro de cola. **El gemelo tiene bien la física y mal
# la entrada.**
#
# El lab intentó aprender esa entrada del propio tronco: con las rampas «típicas» de cada hora (H6h) o con las del
# propio día (H6i). Las dos se refutaron: lo que cambia de un día a otro vive en las colas, no en coches que entran.
#
# ## Resumen
#
# - El gemelo es el CTM del capítulo 3 con las celdas del corredor real, los parámetros publicados y tres arreglos
#   físicos: la descarga medida de cada cuello, un borde de celda en cada cuello y sin las rampas publicadas.
# - Los cuellos son el gran acierto: siempre los mismos, en caídas de capacidad, con una descarga propia que se repite
#   cada mes (correlación 0.981).
# - El gemelo reproduce dónde están las colas, su cabeza y su cuerpo. Falla en el final, que depende de lo que llega.
# - Solo, pierde con la persistencia en la mayoría de los corredores. Por eso, en las tareas, el lab no lo usa solo,
#   sino como **dato** de un modelo entrenado (capítulos 5 y 6).
#
# ## Para pensar
#
# 1. El gemelo gana a la persistencia en `D7_I405_N`, el corredor con más cola. ¿Por qué crees que la física ayuda más
#    donde más colas hay? (Pista: ¿qué hace la persistencia cuando la cola se mueve?)
# 2. Si pudieras poner **un** detector más en el corredor para mejorar el gemelo, ¿dónde lo pondrías: en un cuello, en
#    medio de un tramo largo o justo en una rampa? Razónalo con la fórmula del choque.
