#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# figura_consumo.py
# v1.3  (2026-12-22)
#
# Hace la figura del paper con lo que tarda CICFlowMeter en procesar cada
# ataque, a partir de lo que deja paso5_consumo_cfm.py (consumo_cfm/trozos.csv),
# sin volver a medir nada. Una barra por cada trozo de 2 minutos de cada
# ataque, en orden de hora y agrupadas por ataque (dia 1 a la izquierda y
# dia 2 a la derecha), con su ritmo: tiempo que tarda CICFlowMeter / 120 s de
# captura. La linea discontinua en 1 es el tiempo real: las barras por encima
# (en rojo y con su valor) son trozos que CICFlowMeter no procesa a tiempo.
# Debajo de cada ataque va su nombre y los paquetes por segundo que trae la
# captura. Solo se dibujan los trozos de ataque (la mayoria de sus paquetes
# son del atacante; asi quedan fuera PortMap y UDP-lag del dia 1, que no
# tienen ataque) y de al menos DUR_MIN segundos (el ultimo trozo de cada
# ataque suele ser de pocos segundos y su ritmo no dice nada). Textos en
# ingles (TEXTOS), tamano de doble columna IEEE y PDF con las fuentes
# incrustadas, ademas de un PNG; en Jupyter (%run figura_consumo.py, o pegado
# en una celda) ensena la imagen en el cuaderno, sin cambiar nada de
# matplotlib, y lista en pantalla lo que va en cada barra. Todos los textos
# salen de FUENTE (ejes, leyenda, nombres de los ataques, paq/s y valores de
# las barras rojas), salvo que se fije aparte alguno de FUENTE_*. El tamano de
# la figura no cambia (ANCHO_IN x ALTO_IN): los margenes se ajustan solos a la
# letra y la leyenda usa las columnas que quepan a lo ancho, asi que en LaTeX
# la letra sale del tamano pedido; con letra grande, sube ALTO_IN. Si los
# nombres de los ataques no caben se giran (GIRO_NOMBRES) y, para que no se
# pisen, por defecto solo lleva valor la peor barra roja de cada ataque
# (VALORES).
#
# Lee:     consumo_cfm/trozos.csv
# Escribe: figuras_paper/consumo_cfm.pdf y .png
# Uso:     python3 figura_consumo.py     o en Jupyter:  %run figura_consumo.py   (segundos)
# =============================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ------------------------- CONFIGURACION -------------------------
AQUI      = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script (o la del cuaderno)
BASE      = AQUI                                    # carpeta de este script
TROZOS    = f"{BASE}/consumo_cfm/trozos.csv"
SALIDA    = f"{BASE}/figuras_paper"
DIAS      = {"03_11": "03-11 (test day)", "01_12": "01-12 (training day)"}   # en este orden, de izquierda a derecha
DUR_MIN   = 60                                            # trozos mas cortos (s) no se dibujan
ANCHO_IN, ALTO_IN = 7.16, 3.0                             # doble columna IEEE
ANCHO_JUPYTER = 1100                                      # pixeles con los que se ensena en el cuaderno
FUENTE    = 9                                           # puntos: ejes, leyenda (todo)
FUENTE_ATAQUES = None                                     # nombres de los ataques; None = FUENTE - 0.5
FUENTE_PAQ     = 8                                     # paq/s bajo cada ataque; None = FUENTE - 1.5
FUENTE_VALORES = 8                                     # valores de las barras rojas; None = FUENTE - 2
FUENTE_LEYENDA = None                                     # None = FUENTE
COLUMNAS_LEYENDA = None                                   # columnas de la leyenda; None = las que quepan (3, 2 o 1)
VALORES   = "max"                                         # valor encima de las barras rojas: "todos", "max" (el peor
                                                          # trozo de cada ataque) o "ninguno"
GIRO_NOMBRES = None                                       # grados de los nombres de los ataques; None = 0, o 35 si no caben
NOMBRES   = {"Portmap": "PortMap", "UDPLag": "UDP-Lag", "UDP-lag": "UDP-Lag", "Syn": "SYN"}   # el resto: sin el prefijo DrDoS_
TEXTOS    = {"y": "CICFlowMeter time / capture time",
             "tiempo_real": "real time",
             "ok": "2-min chunk processed in time",
             "mal": "2-min chunk slower than real time",
             "paq": "pkt/s"}
# -----------------------------------------------------------------

TINTA, TINTA2, SERIE, MAL, FONDO = "#0b0b0b", "#52514e", "#2a78d6", "#d03b3b", "#ffffff"
REJILLA, EJE = "#e1e0d9", "#c3c2b7"


def nombre(lab):
    return NOMBRES.get(lab, lab.replace("DrDoS_", ""))


def miles(x):
    return f"{x / 1000:.0f}k" if x >= 1000 else f"{x:.0f}"


def figura(tr):
    tr = tr[(tr["estado"] == "ok") & (tr["paq_ataque"] > 0.5 * tr["paquetes"])].copy()
    tr["dia"] = tr["dia"].astype(str)
    barras, grupos, cortes = [], [], []
    x = 0.0
    for d, (dia, titulo) in enumerate(DIAS.items()):
        t = tr[tr["dia"] == dia]
        if t.empty:
            continue
        if d and barras:
            cortes.append(x - 1.5)
        x0_dia = x
        orden = t.groupby("ataque")["inicio_utc"].min().sort_values().index
        for ata in orden:
            g = t[t["ataque"] == ata].sort_values("trozo")
            entrada = g["paquetes"].sum() / g["dur_s"].sum()              # paq/s que trae (todos sus trozos)
            g = g[g["dur_s"] >= DUR_MIN]
            if g.empty:
                continue
            xs = x + np.arange(len(g))
            for xi, r in zip(xs, g.itertuples()):
                barras.append((xi, r.ritmo, dia, ata, r.trozo, r.paquetes / r.dur_s, r.t_neto_s))
            grupos.append((xs.mean(), nombre(ata), entrada))
            x = xs[-1] + 2.8
        grupos.append((None, titulo, (x0_dia, x - 2.8)))
        x += 1.5
    if not barras:
        raise SystemExit(f"ERROR: no hay trozos de ataque en {TROZOS}")

    fig = Figure(figsize=(ANCHO_IN, ALTO_IN), layout="constrained")   # el layout encaja todo en el tamano
    fig.patch.set_facecolor(FONDO)
    ax = fig.add_subplot()
    ax.set_facecolor(FONDO)
    b = pd.DataFrame(barras, columns=["x", "ritmo", "dia", "ataque", "trozo", "paq_s", "t"])
    malo = b["ritmo"] > 1
    ax.bar(b["x"], b["ritmo"], width=0.8, color=np.where(malo, MAL, SERIE), lw=0, zorder=3)
    rojas = b[malo]
    if VALORES == "max":
        rojas = rojas.loc[rojas.groupby(["dia", "ataque"])["ritmo"].idxmax()]
    elif VALORES == "ninguno":
        rojas = rojas.iloc[:0]
    for r in rojas.itertuples():
        ax.text(r.x, r.ritmo + 0.04, f"{r.ritmo:.2f}".replace("0.", "."), ha="center", va="bottom",
                fontsize=F_VALORES, color=TINTA, rotation=90, zorder=4)
    ymax = max(3.0, float(b["ritmo"].max()) * (1.12 + 0.012 * F_VALORES))   # sitio para los valores
    ax.axhline(1, color=TINTA2, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.text(b["x"].min() - 0.6, 1.03, TEXTOS["tiempo_real"], ha="left", va="bottom", fontsize=F_PAQ + 0.5,
            color=TINTA2)
    for c in cortes:
        ax.axvline(c, color=EJE, lw=0.6, zorder=1)
    ax.set_ylim(0, ymax)
    ax.set_xlim(b["x"].min() - 1, b["x"].max() + 1)
    ax.set_xticks([])
    ax.yaxis.grid(True, color=REJILLA, lw=0.4, zorder=0)
    ax.set_ylabel(TEXTOS["y"], color=TINTA2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(EJE)
    ax.spines["left"].set_color(EJE)
    ax.tick_params(colors=TINTA2, labelsize=FUENTE, length=2.5)
    abajo = ("data", "axes fraction")                       # x en datos, y pegado al eje: no depende de ymax
    y_nom = -0.4 * F_ATAQUES                                # puntos bajo el eje
    noms, paqs = [], []
    for xm, txt, extra in grupos:
        if xm is None:                                          # titulo del dia, arriba
            a0, a1 = extra
            ax.text((a0 + a1) / 2, ymax * 0.985, txt, ha="center", va="top", fontsize=FUENTE, color=TINTA)
        else:                                                   # nombre del ataque y paq/s, debajo
            noms.append(ax.annotate(txt, (xm, 0), xycoords=abajo, xytext=(0, y_nom), textcoords="offset points",
                                    ha="center", va="top", fontsize=F_ATAQUES, color=TINTA))
            paqs.append(ax.annotate(miles(extra), (xm, 0), xycoords=abajo, xytext=(0, 0),
                                    textcoords="offset points", ha="center", va="top", fontsize=F_PAQ, color=TINTA2))
    paqs.append(ax.annotate(TEXTOS["paq"], (b["x"].min() - 1.2, 0), xycoords=abajo, xytext=(0, 0),
                            textcoords="offset points", ha="right", va="top", fontsize=F_PAQ, color=TINTA2))
    fig.canvas.draw()
    giro = GIRO_NOMBRES
    if giro is None:                                        # si dos nombres seguidos se pisan, se giran
        ee = [n.get_window_extent() for n in noms]
        giro = 35 if any(a.x1 + 2 > c.x0 for a, c in zip(ee, ee[1:])) else 0
    if giro:
        for n in noms:
            n.set(rotation=giro, ha="right", va="top", rotation_mode="anchor")
            n.xyann = (0.3 * F_ATAQUES, y_nom)
        fig.canvas.draw()
    alto = max(n.get_window_extent().height for n in noms) * 72 / fig.dpi   # en puntos
    for q in paqs:                                          # los paq/s, debajo de los nombres
        q.xyann = (q.xyann[0], y_nom - alto - 0.35 * F_PAQ)
    ley = [Patch(fc=SERIE, ec="none", label=TEXTOS["ok"]), Patch(fc=MAL, ec="none", label=TEXTOS["mal"]),
           Line2D([], [], color=TINTA2, lw=0.8, ls=(0, (4, 3)), label=TEXTOS["tiempo_real"])]
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    for ncol in ([COLUMNAS_LEYENDA] if COLUMNAS_LEYENDA else [3, 2, 1]):   # None: las que quepan a lo ancho
        leg = fig.legend(handles=ley, loc="outside lower center", ncol=ncol, frameon=False, fontsize=F_LEYENDA,
                         handlelength=1.6, columnspacing=1.6)
        fig.canvas.draw()
        if leg.get_window_extent().width <= 0.98 * fig.bbox.width or ncol == 1:
            break
        leg.remove()
    lab = ax.yaxis.label                                    # etiqueta del eje y mas larga que el eje: a dos lineas
    if lab.get_window_extent().height > 0.95 * ax.get_window_extent().height and "\n" not in lab.get_text():
        t = lab.get_text()
        i = t.find(" / ") + 2 if " / " in t else t.rfind(" ", 0, len(t) // 2 + 1)
        lab.set_text(t[:i].rstrip() + "\n" + t[i:].lstrip())
        fig.canvas.draw()

    os.makedirs(SALIDA, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SALIDA, f"consumo_cfm.{ext}"), dpi=300, facecolor=FONDO)
    print(f"[+] {SALIDA}/consumo_cfm.pdf y .png")
    print("    Barras dibujadas (dia, ataque: ritmo de cada trozo de 2 min; paq/s que trae la captura):")
    for (dia, ata), g in b.groupby(["dia", "ataque"], sort=False):
        e = next(z for xm, n, z in grupos if xm is not None and n == nombre(ata) and abs(xm - g["x"].mean()) < 1e-6)
        print(f"      {dia} {nombre(ata):8s} " + " ".join(f"{v:.2f}" for v in g["ritmo"]) + f"   ({miles(e)} pkt/s)")
    if "ipykernel" in sys.modules:                              # en Jupyter: se ensena la imagen guardada
        from IPython.display import Image, display
        display(Image(filename=os.path.join(SALIDA, "consumo_cfm.png"), width=ANCHO_JUPYTER))
    return fig


def main():
    global F_ATAQUES, F_PAQ, F_VALORES, F_LEYENDA
    F_ATAQUES = FUENTE - 0.5 if FUENTE_ATAQUES is None else FUENTE_ATAQUES
    F_PAQ = FUENTE - 1.5 if FUENTE_PAQ is None else FUENTE_PAQ
    F_VALORES = FUENTE - 2 if FUENTE_VALORES is None else FUENTE_VALORES
    F_LEYENDA = FUENTE if FUENTE_LEYENDA is None else FUENTE_LEYENDA
    estilo = {"font.size": FUENTE, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
              "xtick.major.width": 0.6, "ytick.major.width": 0.6}
    if not os.path.exists(TROZOS):
        raise SystemExit(f"ERROR: no encuentro {TROZOS}: lanza antes paso5_consumo_cfm.py")
    tr = pd.read_csv(TROZOS, dtype={"dia": str})
    with matplotlib.rc_context(estilo):                         # el estilo solo vale para esta figura
        figura(tr)


if __name__ == "__main__":
    main()