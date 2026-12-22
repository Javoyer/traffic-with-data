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
# # El tráfico con datos · 5. Rellenar lo borrado (Tarea 1)
#
# **La pregunta de carretera**: un detector no envió su lectura, o Kaggle la borró. ¿Qué habría marcado?
#
# Es la Tarea 1 de la competición, la que más pesa (0.35, y otro 0.15 la Tarea 3, que la juzga con la física). Es
# **offline**: para rellenar una lectura vale usar todo el mes publicado, antes y después. En este capítulo se
# comparan cuatro maneras de rellenar, de la más ingenua a la que acabó en el leaderboard:
#
# 1. **la costumbre**: lo que ese detector suele marcar a esa hora ese día de la semana;
# 2. **la interpolación**: una recta entre la lectura de antes y la de después del mismo detector;
# 3. **el gemelo**: la física del capítulo 4 corriendo el día entero y corrigiéndose con lo que se ve;
# 4. **el modelo entrenado**: un LightGBM que aprendió de ocho meses cómo se rellena un hueco, con y sin el gemelo
#    como dato.
#
# El banco es el del lab: febrero de 2031, con las máscaras oficiales de `train`, en el corredor `D12_I5_N`. Los dos
# LightGBM no se reentrenan aquí: se leen sus predicciones, guardadas en `results/` (entrenadas con
# junio–enero).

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
import baselines as B  # noqa: E402
import curso_sim as CS  # noqa: E402
import datos  # noqa: E402
import gemelo as G  # noqa: E402
import gemelo_t1 as GT1  # noqa: E402
import viz  # noqa: E402
from task1.baseline_task1_historical_mean import station_lanes  # noqa: E402

viz.estilo("es")
pd.set_option("display.width", 160)
P = "D12_I5_N"
c = datos.cubo_train(P)
c["sentido"] = datos.sentido(P)
mes = np.array([str(d)[:7] for d in c["days"]])
FEB, ENE = mes == "2031-02", mes == "2031-01"
carriles = pd.Series(station_lanes(datos.REL / "corridors" / P)).reindex(c["links"]).fillna(pd.Series(c["lanes"],
                                                                                                     index=c["links"]))
LAN = carriles.to_numpy(float)
obj = c["target"] & c["elig"]                         # lecturas borradas que puntúan
print(f"{P}: objetivos de la Tarea 1 en febrero: {obj[FEB].sum():,}; en enero: {obj[ENE].sum():,}")
print("regímenes de febrero:", pd.Series(c["regime"][FEB]).value_counts().sort_index().to_dict())

# %% [markdown]
# ## 1. Cómo se puntúa
#
# Por régimen de borrado (R1, R2, R3), la competición calcula el error cuadrático medio (RMSE) de la velocidad y del
# flujo por carril en las lecturas borradas fiables, y los convierte en una nota entre 0 y 1:
#
# $$S_{state} = 0.54\,\max\!\left(0,\ 1 - \frac{\mathrm{RMSE}_v}{25\ \text{km/h}}\right) + 0.46\,\max\!\left(0,\ 1 - \frac{\mathrm{RMSE}_q}{600\ \text{veh/h/carril}}\right).$$
#
# Equivocarse 2.5 km/h en velocidad cuesta lo mismo que equivocarse 60 coches por hora y carril en flujo; los dos
# pesan casi igual. Luego se promedian los tres regímenes.

# %%
def s_state(pv, pq, m):
    """S_state promediando los regímenes, sobre las lecturas `m` (días, tramos, pasos)."""
    notas, rv, rq = [], [], []
    for r in ("R1", "R2", "R3"):
        mm = m & (c["regime"] == r)[:, None, None]
        if not mm.any():
            continue
        ev = np.sqrt(np.mean((pv - c["v"])[mm] ** 2))
        eq = np.sqrt(np.mean(((pq - c["q"]) / LAN[None, :, None])[mm] ** 2))
        notas.append(0.54 * max(0, 1 - ev / 25) + 0.46 * max(0, 1 - eq / 600))
        rv.append(ev)
        rq.append(eq)
    return np.mean(notas), np.mean(rv), np.mean(rq)

# %% [markdown]
# ## 2. Cuatro maneras de rellenar
#
# **La costumbre** (`baselines.perfil`): la media de lo publicado en ese tramo, a esa hora y ese día de la semana, en
# los otros meses. Es el «martes promedio».
#
# **La interpolación** (`baselines.interp`): una recta entre la última lectura publicada antes del hueco y la primera
# después, en el mismo detector. El tráfico casi no cambia en 5 minutos (capítulo 1), así que suele acertar.
#
# **El gemelo** (`gemelo_t1.filtro` y `gemelo.suavizar`, H6k). En dos pasadas:
#
# - **hacia delante** (el *filtro*): el gemelo del capítulo 4 recorre el día entero desde las 0:00 y, al empezar cada
#   lectura, toma la densidad medida en las celdas que se ven. Donde una lectura está borrada, la deduce de los vecinos
#   y de cómo viajan las ondas;
# - **hacia atrás** (el *suavizado*): cuando el detector vuelve a verse, dice cuánto se equivocaba el gemelo, y ese
#   error se reparte en línea recta por el hueco.
#
# Y al gemelo **solo se le cree una fracción** $\lambda$: la reconstrucción es
# $\text{interpolación} + \lambda\,(\text{gemelo} - \text{interpolación})$. Es la idea de un filtro de Kalman con poca
# ganancia (Wang y Papageorgiou 2005, ec. 13): fiarse del modelo solo en
# la medida en que sabe algo que los datos no dicen. $\lambda$ se aprende en enero, por **tipo de hueco**, según lo
# que marcó el mismo detector antes y después:
#
# - **frente**: en cola a un lado y no al otro (un frente de cola cruzó el detector dentro del hueco);
# - **cola**: no libre a los dos lados;
# - **libre**: el resto.

# %%
def tipo_y_largo(c):
    """Tipo de hueco (0 libre, 1 cola, 2 frente) y largo del hueco (lecturas) de cada celda, con lo publicado."""
    av = c["avail"]
    nt = av.shape[2]
    idx = np.broadcast_to(np.arange(nt), av.shape)
    prev = np.maximum.accumulate(np.where(av, idx, -1), axis=2)
    nxt = np.minimum.accumulate(np.where(av, idx, nt)[:, :, ::-1], axis=2)[:, :, ::-1]
    v = np.where(av, c["v"], np.nan)
    rel = v / c["vf"][None, :, None]
    ra = np.where(prev >= 0, np.take_along_axis(rel, np.clip(prev, 0, nt - 1), 2), np.nan)
    rd = np.where(nxt < nt, np.take_along_axis(rel, np.clip(nxt, 0, nt - 1), 2), np.nan)
    frente = (ra <= 0.6) != (rd <= 0.6)
    frente &= np.isfinite(ra) & np.isfinite(rd)
    cola = (ra < 0.9) & (rd < 0.9) & ~frente
    tipo = np.where(frente, 2, np.where(cola, 1, 0))
    largo = np.minimum(nxt, nt) - np.maximum(prev, -1) - 1
    return tipo, largo


TIPO, LARGO = tipo_y_largo(c)
NOMBRES = {0: "libre", 1: "cola", 2: "frente"}
prof = B.perfil(c, FEB)
interp = B.interp(c, prof)

GEM = {}
for nombre, m, cal in (("enero", ENE, ~(ENE | FEB)), ("febrero", FEB, ~FEB)):
    dias = np.flatnonzero(m)
    desc = GT1.descargas(P, c, cal)                            # cuellos calibrados sin el mes ni febrero
    Vf, Qf = GT1.filtro(P, c, dias, desc)
    vis = (c["avail"] & c["elig"])[dias]
    borde = ~np.isfinite(Vf)
    Vs = np.clip(G.suavizar(np.where(borde, 0.0, Vf), c["v"][dias], vis), 1.0, None)
    Qs = np.clip(G.suavizar(np.where(borde, 0.0, Qf), c["q"][dias], vis), 0.0, None)
    GEM[nombre] = {"dias": dias, "v": np.where(borde, np.nan, Vs), "q": np.where(borde, np.nan, Qs)}

# λ por tipo de hueco, ajustada por mínimos cuadrados en las lecturas borradas de enero
LAM = {}
d = GEM["enero"]["dias"]
for x in ("v", "q"):
    for t_, nombre in NOMBRES.items():
        m = obj[d] & (TIPO[d] == t_) & np.isfinite(GEM["enero"][x])
        a = (GEM["enero"][x] - interp[x][d])[m]
        b = (c[x][d] - interp[x][d])[m]
        LAM[(x, nombre)] = float(np.clip(np.sum(a * b) / np.sum(a * a), 0, 1))
print("λ aprendidas en enero (cuánto creerle al gemelo):")
print(pd.Series(LAM).unstack().round(2).to_string())

# %% [markdown]
# Las $\lambda$ ya dicen mucho.
#
# - **En velocidad**, dentro de una cola y en libre, casi cero: ahí el gemelo no sabe nada que la recta no sepa. **En
#   los huecos con frente, 0.46**: el gemelo sabe algo que la recta ignora, *cuándo* cruzó el frente el detector. Son
#   las mismas que obtuvo el lab para este corredor (0.46, 0.01 y 0.04; en los diez, 0.33–0.64 en los frentes y
#   0.00–0.11 dentro de la cola; H6k).
# - **En flujo**, el gemelo también ayuda en libre (0.64). En libre las ondas de flujo viajan con los coches a $v_f$
#   (capítulo 3): un pelotón que pasó por el detector de atrás pasa por este poco después, y el gemelo lo sabe.
#
# Ahora se construyen las cuatro reconstrucciones de febrero, y se leen las dos del LightGBM.

# %%
def leer_control(nombre):
    """Predicción guardada de febrero de `results/` para este corredor, como cubos (v, q)."""
    df = pd.read_parquet(ROOT / "results" / f"task1_{nombre}_{P}_2031-02.parquet")
    di = np.flatnonzero(FEB)[0] + df.day.to_numpy() - 1
    li = df.link_id.astype(str).map({x: i for i, x in enumerate(c["links"])}).to_numpy()
    ti = df.step.to_numpy()
    out = {x: np.full(c["v"].shape, np.nan, np.float32) for x in ("v", "q")}
    out["v"][di, li, ti] = df.speed_kmh.to_numpy()
    out["q"][di, li, ti] = df.flow_vph.to_numpy()
    return out


d = GEM["febrero"]["dias"]
gemelo = {x: interp[x].copy() for x in ("v", "q")}
for x in ("v", "q"):
    lam = np.vectorize(lambda t_: LAM[(x, NOMBRES[t_])])(TIPO[d])
    g = GEM["febrero"][x]
    gemelo[x][d] = np.where(np.isfinite(g), interp[x][d] + lam * (g - interp[x][d]), interp[x][d])
METODOS = {"costumbre": prof, "interpolación": interp, "gemelo (H6k)": gemelo,
           "LightGBM (v1)": leer_control("lightgbm"), "LightGBM + gemelo (H6l)": leer_control("lightgbm_twin")}
mf = obj & FEB[:, None, None]
for nombre, pr in METODOS.items():
    falta = np.isnan(pr["v"][mf]).sum()
    assert falta == 0, f"{nombre}: faltan {falta} predicciones"
print(f"cinco reconstrucciones de las {mf.sum():,} lecturas borradas fiables de febrero")

# %% [markdown]
# ## 3. Lo medido frente a lo reconstruido
#
# El techo: ninguna reconstrucción puede adivinar el **ruido de lectura** del detector (capítulo 1). Con el ruido
# medido por el variograma en este corredor, separando libre y cola y pesando por el estado de las lecturas borradas
# de febrero, sale el techo de `S_state` de este corredor.

# %%
def var_ruido(x, est):
    """σ² = 2γ(1) − γ(2) del variograma (capítulo 1), en pares fiables del mismo estado."""
    g = [0.5 * np.mean((x[:, :, l:] - x[:, :, :-l])[est[:, :, l:] & est[:, :, :-l]].astype(float) ** 2) for l in (1, 2)]
    return max(2 * g[0] - g[1], 0.0)


rel = c["v"] / c["vf"][None, :, None]
qlan = c["q"] / LAN[None, :, None]
libre, encola = c["elig"] & (rel >= 0.9), c["elig"] & (rel <= 0.6)
fr = np.mean(rel[mf] <= 0.6)
sv = np.sqrt((1 - fr) * var_ruido(c["v"], libre) + fr * var_ruido(c["v"], encola))
sq = np.sqrt((1 - fr) * var_ruido(qlan, libre) + fr * var_ruido(qlan, encola))
techo = 0.54 * (1 - sv / 25) + 0.46 * (1 - sq / 600)
print(f"ruido: σ_v ≈ {sv:.2f} km/h, σ_q ≈ {sq:.1f} veh/h/carril → techo de S_state ≈ {techo:.3f} en {P}")

filas = []
for nombre, pr in METODOS.items():
    s, ev, eq = s_state(pr["v"], pr["q"], mf)
    nl = mf & (rel < 0.9)
    filas.append({"método": nombre, "S_state": s, "RMSE velocidad (km/h)": ev, "RMSE flujo (veh/h/carril)": eq,
                  "RMSE velocidad, no libre": np.sqrt(np.mean((pr["v"] - c["v"])[nl] ** 2))})
TAB = pd.DataFrame(filas).set_index("método")
TAB.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
col = [viz.MISSING, viz.INK2, viz.SERIES[2], viz.SERIES[0], viz.SERIES[6]]
ax = axes[0]
ax.barh(TAB.index[::-1], TAB.S_state[::-1], color=col[::-1])
ax.axvline(techo, color=viz.SERIES[1], ls="--", lw=1)
ax.text(techo, -0.65, f"techo del ruido ≈ {techo:.3f}", color=viz.SERIES[1], fontsize=7, ha="right")
ax.set_xlim(0.6, 1.0)
for i, v in enumerate(TAB.S_state[::-1]):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlabel("S_state (febrero)")
ax.set_title(f"La nota de la Tarea 1 en {P}", loc="left", fontsize=10)
ax = axes[1]
for j, (nombre, pr) in enumerate(METODOS.items()):
    if nombre == "costumbre":
        continue
    xs, ys = [], []
    for t_, tn in NOMBRES.items():
        m = mf & (TIPO == t_)
        xs.append(tn)
        ys.append(np.sqrt(np.mean((pr["v"] - c["v"])[m] ** 2)))
    ax.plot(xs, ys, marker="o", color=col[j], label=nombre)
ax.set_ylabel("RMSE de velocidad (km/h)")
ax.set_title("El error según el tipo de hueco", loc="left", fontsize=10)
ax.legend(fontsize=7)
CS.guardar(fig, "cap5-notas")
plt.show()
for t_, tn in NOMBRES.items():
    print(f"huecos de tipo {tn}: {np.mean(TIPO[mf] == t_):.2%} de las lecturas borradas")

# %% [markdown]
# **Lectura.**
#
# - **La costumbre pierde con todo**: cada día es distinto, y el «martes promedio» no sabe si hoy hay cola.
# - **La interpolación ya está cerca del techo**: el tráfico casi no cambia en 5 minutos, y casi siempre hay una
#   lectura del mismo detector a 5 o 10 minutos.
# - **El gemelo mejora a la interpolación** (0.913 → 0.921), y en velocidad la mejora está en los **huecos con
#   frente** (de 28.7 a 24.8 km/h): ahí la recta dibuja un frenazo lento donde hubo un escalón, y el gemelo, que ve a
#   los vecinos, sabe cuándo llegó el frente.
# - **El LightGBM gana a los dos** (0.941): aprendió de ocho meses cómo se rellena un hueco con lo de antes, lo de
#   después y los vecinos. **Con el gemelo como dato gana un poco más** (0.944; en los frentes, de 17.2 a 16.0 km/h).
#   Juntos reconstruyen mejor que cada uno por separado.
# - Los huecos con frente son el 0.7 % de lo borrado, y los de dentro de una cola, el 3.5 %. Por eso la física, que es
#   donde más ayuda, mueve poco la nota media, que manda el tráfico libre (el 96 %).
# - El **techo** de este corredor es ≈ 0.968 (ruido de 0.9 km/h y 17 veh/h por carril); al LightGBM con el gemelo le
#   quedan 0.024. En los diez corredores, el techo es ≈ 0.956.
#
# ## 4. Dos huecos con frente, vistos de cerca
#
# Se buscan en febrero dos huecos largos (3 lecturas o más) con un frente dentro: aquel en que el gemelo más mejora a
# la recta, y aquel en que la recta más se equivoca.

# %%
cand = mf & (TIPO == 2) & (LARGO >= 3)
mejora = np.where(cand, np.abs(interp["v"] - c["v"]) - np.abs(gemelo["v"] - c["v"]), -np.inf)
peor = np.where(cand, np.abs(interp["v"] - c["v"]), -1)
casos = {"donde el gemelo más ayuda": np.unravel_index(np.argmax(mejora), mejora.shape),
         "donde la recta más se equivoca": np.unravel_index(np.argmax(peor), peor.shape)}
H = np.arange(288) / 12
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
for ax, (tit, (dd, ll, tt)) in zip(axes, casos.items()):
    t0, t1 = max(tt - 14, 0), min(tt + 14, 287)
    sl = slice(t0, t1 + 1)
    pub = c["avail"][dd, ll] & c["elig"][dd, ll]
    ax.plot(H[sl], c["v"][dd, ll, sl], color=viz.INK, lw=2.2, label="lo que pasó")
    ax.scatter(H[sl][pub[sl]], c["v"][dd, ll, sl][pub[sl]], color=viz.INK, s=18, zorder=4, label="lo publicado")
    hueco = ~c["avail"][dd, ll]
    for nombre, j in (("interpolación", 1), ("gemelo (H6k)", 2), ("LightGBM + gemelo (H6l)", 4)):
        pr = METODOS[nombre]["v"][dd, ll]
        ax.plot(H[sl], np.where(hueco[sl], pr[sl], np.nan), color=col[j], marker="o", ms=3, label=nombre)
    ax.axhline(0.6 * c["vf"][ll], color=viz.INK2, lw=0.6, ls=":")
    CS.eje_horas(ax, 0.5)
    ax.set_title(f"{tit}\n{c['links'][ll]} (km {c['mp'][ll]:.1f}), {c['days'][dd]}", loc="left", fontsize=9)
axes[0].set_ylabel("velocidad (km/h)")
axes[0].legend(fontsize=7, loc="best")
CS.guardar(fig, "cap5-hueco-frente")
plt.show()

# %% [markdown]
# **Lectura.** Los puntos negros son lo que se publica; la línea gruesa, lo que de verdad pasó (con cortes donde la
# lectura no es fiable). Dentro del hueco, la **recta** une lo de antes con lo de después y dibuja un cambio lento y
# uniforme, cuando el frente pasó de golpe.
#
# - **A la izquierda**, el gemelo vio pasar el frente por los detectores vecinos y dibuja el escalón cerca del momento
#   en que ocurrió.
# - **A la derecha**, el gemelo se queda pegado a la recta: el frente llegó al final de un hueco de una hora, y el
#   gemelo no lo vio venir (o puso el final de la cola en otro sitio, capítulo 4). El LightGBM con el gemelo, que además
#   sabe cuánto suelen durar estas colas, se acerca más.
#
# El gemelo no acierta siempre; acierta lo bastante a menudo como para que creerle la mitad ($\lambda$ ≈ 0.46) sea lo
# mejor en promedio.
#
# ## 5. Cuanto más largo el hueco, más falta hace la física

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 288)]
etq = ["1", "2", "3–4", "5–8", "9+"]
for j, (nombre, pr) in enumerate(METODOS.items()):
    if nombre == "costumbre":
        continue
    ys = [np.sqrt(np.mean((pr["v"] - c["v"])[mf & (LARGO >= a) & (LARGO <= b) & (rel < 0.9)] ** 2)) for a, b in bins]
    ax.plot(etq, ys, marker="o", color=col[j], label=nombre)
ax.set_xlabel("largo del hueco (lecturas de 5 min)")
ax.set_ylabel("RMSE de velocidad, no libre (km/h)")
ax.legend(fontsize=7)
ax.set_title("El error en lo no libre según lo largo que es el hueco", loc="left", fontsize=10)
CS.guardar(fig, "cap5-largo-hueco")
plt.show()
print({e: int((mf & (LARGO >= a) & (LARGO <= b)).sum()) for e, (a, b) in zip(etq, bins)})

# %% [markdown]
# **Lectura.** Con un hueco de una lectura, todos los métodos aciertan parecido: lo de antes y lo de después están a
# 5 minutos. Cuanto más largo el hueco, más se aleja la recta, porque dentro pueden pasar más cosas, y más ayuda saber
# cómo viajan las ondas.
#
# ## 6. En los diez corredores, y en el leaderboard
#
# Lo de arriba es un corredor. En los diez, con el mismo banco de febrero, el lab midió:
#
# | Reconstrucción | `S_state` | En lo no libre (km/h) | Hipótesis |
# |---|---:|---:|---|
# | interpolación temporal | 0.911 | 7.13 | regla simple |
# | gemelo con $\lambda$ por tipo de hueco | 0.917 | 6.54 | H6k, confirmada |
# | LightGBM | 0.9330 | 5.03 | `v1` |
# | LightGBM + gemelo | 0.9354 | 4.74 | H6l, confirmada |
# | LightGBM + gemelo, con el triple de muestra | 0.9369 | 4.54 | H13, confirmada |
# | techo del ruido de lectura | ≈ 0.956 | | variograma |
#
# - En el **leaderboard público** (marzo), la Tarea 1 de `v6` sacó ≈ 0.91–0.92: marzo es otra carretera, con otra
#   semilla del simulador. El lab cerró parte de esa caída enseñándole al LightGBM las lecturas publicadas del propio
#   mes: oculta al azar una parte de lo publicado y aprende a reconstruirlo (es offline, está permitido). En el banco de
#   marzo, de 0.9233 a 0.9261 (H21) y a 0.9271 con tres máscaras (H23); en el público, `v13` y `v14`.
# - La **Tarea 3** (`S_physics`) no se entrega: se calcula sobre lo que se rellena aquí. Un tercio es lo bien que se
#   sigue el triángulo (capítulo 2, ~0.99 sin hacer nada especial) y dos tercios, la contabilidad de coches del capítulo
#   3 entre lecturas. Esa contabilidad compara cambios de coches que son en buena parte **ruido de lectura**: hasta un
#   oráculo que conociera el estado sin ruido sacaría ~0.66. Es uno de los muros del capítulo 8.
#
# ## Resumen
#
# - Rellenar una lectura borrada es, sobre todo, mirar lo que marcó el mismo detector justo antes y justo después: la
#   interpolación ya se acerca al techo del ruido.
# - La física aporta **el instante en que un frente cruza el detector**: en los huecos con frente, el gemelo baja el
#   error de la recta; dentro de una cola o en libre no sabe nada más ($\lambda \approx 0$).
# - El modelo entrenado gana a los dos, y con el gemelo como dato gana un poco más. La nota media se mueve poco porque
#   los frentes son menos del 1 % de lo borrado.
#
# ## Para pensar
#
# 1. La $\lambda$ del gemelo en los frentes sale cerca de 0.5 y no de 1. ¿Qué significa que «solo hay que creerle la
#    mitad»? ¿En qué se equivoca el gemelo cuando acierta el momento del frente?
# 2. La competición borra al azar. Si en vez de eso borrara siempre las lecturas de 17:00 a 19:00 de un detector, ¿qué
#    método perdería más y cuál menos? ¿Y si borrara un detector entero todo el día?
