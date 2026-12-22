"""Common style of the figures, the language of their labels and the folder where they are saved.

    viz.estilo("en")            # style, English labels, figures in figures/en/
    viz.estilo("es")            # the same in Spanish, figures in figures/es/
"""
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
IDIOMA = "en"
TEXTOS = {
    "en": {"triangulo": "published triangle", "prediccion": "prediction", "k": "density k = q/v (veh/km/lane)",
           "q": "flow q (veh/h/lane)", "hora": "hour", "posicion": "position (km)"},
    "es": {"triangulo": "triángulo publicado", "prediccion": "predicción", "k": "densidad k = q/v (veh/km/carril)",
           "q": "flujo q (veh/h/carril)", "hora": "hora", "posicion": "posición (km)"},
}

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MISSING = "#c9c8c2"
NEUTRAL = "#f0efec"
# Fixed categorical order; it never cycles.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = ["#e6f0fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# Arms of the diverging map, same number of steps: blue = below, red = above.
DIV_BLUE = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"]
DIV_RED = ["#f9d3d2", "#f19c9b", "#e9716f", "#e34948", "#b93636", "#8c2424"]

SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
SEQ.set_bad(MISSING)
DIV = LinearSegmentedColormap.from_list("div_blue_red", DIV_BLUE + [NEUTRAL] + DIV_RED)
DIV.set_bad(MISSING)


def estilo(idioma="en"):
    """Apply the style to matplotlib and choose the language of the shared labels ("en" or "es")."""
    global IDIOMA
    IDIOMA = idioma
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
        "lines.linewidth": 1.4,
    })


def texto(clave):
    """A shared label in the chosen language."""
    return TEXTOS[IDIOMA][clave]


def carpeta():
    """Folder of the figures in the chosen language: figures/<language>/."""
    path = ROOT / "figures" / IDIOMA
    path.mkdir(parents=True, exist_ok=True)
    return path


def suptitulo(fig, titulo, y=1.02):
    """Figure title aligned to the left, like the other titles."""
    fig.suptitle(titulo, x=0.06, y=y, ha="left", fontsize=11, fontweight="bold", color=INK)


def nota(fig, pie):
    """Footnote in secondary ink, below the axes (bbox_inches="tight" includes it)."""
    fig.text(0.01, -0.02, pie, fontsize=7, color=INK2, va="top")


def barra_color(fig, mappable, rect, ticks=None, titulo=None, marca=None):
    """Small horizontal colour bar. `rect` in figure coordinates; `marca` draws a threshold."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.tick_params(labelsize=7, colors=INK2, length=2)
    cb.outline.set_visible(False)
    if titulo:
        cb.ax.set_title(titulo, fontsize=7, color=INK2, loc="left")
    if marca is not None:
        cb.ax.axvline(marca, color=INK, lw=1)
    return cb


def triangulo(fd_row, n=400):
    """Published triangle of a link, per lane. `fd_row` is a row of fd_parameters.csv."""
    lanes = fd_row["lanes"]
    vf, cap = fd_row["free_speed_kmh"], fd_row["capacity_vph"] / lanes
    kc, kj = fd_row["critical_density"] / lanes, fd_row["k_jam"] / lanes
    k = np.linspace(0, kj, n)
    q = np.where(k <= kc, vf * k, cap / (kj - kc) * (kj - k))
    return k, q, dict(vf=vf, cap=cap, kc=kc, kj=kj, w=cap / (kj - kc))


def diagrama_fundamental(ax, k_lane, q_lane, fd_row, titulo=None, pred=None, gridsize=55):
    """Observed cloud (log hexbin) and published triangle; `pred=(k, q)` adds predictions on top."""
    hb = ax.hexbin(k_lane, q_lane, gridsize=gridsize, bins="log", cmap=SEQ, mincnt=1, linewidths=0)
    k, q, _ = triangulo(fd_row)
    ax.plot(k, q, color=SERIES[1], lw=2, label=texto("triangulo"))
    if pred is not None:
        ax.scatter(*pred, s=8, color=SERIES[2], edgecolors=SURFACE, linewidths=0.5, label=texto("prediccion"))
    ax.set_xlabel(texto("k"))
    ax.set_ylabel(texto("q"))
    if titulo:
        ax.set_title(titulo, loc="left", fontsize=10)
    return hb
