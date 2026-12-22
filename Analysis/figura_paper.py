#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# figura_paper.py
# v1.6  (2026-12-22)
#
# Hace la figura del paper con el trafico del atacante de cada dia, a partir
# de lo que deja describe_ataques.py (perfil_<dia>.csv y ataques.csv), sin
# volver a leer los PCAP, y la guarda en PDF (con fuentes TrueType
# incrustadas) y PNG; lanzada desde Jupyter (%run figura_paper.py, o pegada
# en una celda) ademas la dibuja en el cuaderno. Todo va en una sola grafica:
# con el eje y de la izquierda, los paquetes/s del atacante capturados (media
# en 10 s, escala logaritmica); con el eje y de la derecha, una fila por
# etiqueta del dataset oficial, con los segundos en los que hay flujos
# oficiales de esa etiqueta (marcas oscuras) y, si MOSTRAR_CIC, el horario que
# publica CIC (rectangulo gris sin relleno), para que se vea en la misma
# figura donde esta el trafico y donde puso cada etiqueta el dataset
# original. Detras van
# sombreadas las franjas observadas de cada ataque, con su nombre arriba; las
# franjas en las que el atacante no pasa de UMBRAL_SIN paquetes/s de mediana
# (Portmap y UDP-lag del dia 1, WebDDoS) van rayadas. Lo que se sale del rango
# de horas dibujado se marca con un triangulo en el borde y se lista en
# pantalla, para el pie de la figura. Textos en ingles (TEXTOS) y tamano de
# doble columna IEEE (7,16 pulgadas). La figura se hace sin pyplot, asi que
# no depende del modo de dibujo de matplotlib que haya en el cuaderno ni le
# cambia nada; en Jupyter se ensena una vez por dia la imagen que acaba de
# guardar (el PNG, igual que el PDF). Todos los textos salen de FUENTE (ejes,
# marcas, leyenda y nombres de los ataques), salvo que se fije aparte
# FUENTE_ATAQUES o FUENTE_LEYENDA. El tamano de la figura no cambia (ANCHO_IN x
# ALTO_IN): los margenes se ajustan solos a la letra y la leyenda usa las
# columnas que quepan a lo ancho, asi que en LaTeX la letra sale del tamano
# pedido. Si con letra grande el grafico queda bajo, sube ALTO_IN.
#
# Lee:     descripcion_ataques/perfil_<dia>.csv y descripcion_ataques/ataques.csv
# Escribe: figuras_paper/trafico_<dia>.pdf y .png
# Uso:     python3 figura_paper.py     o en Jupyter:  %run figura_paper.py   (segundos)
# =============================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ------------------------- CONFIGURACION -------------------------
AQUI      = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script (o la del cuaderno)
BASE      = AQUI                                    # carpeta de este script
ENTRADA   = f"{BASE}/descripcion_ataques"
SALIDA    = f"{BASE}/figuras_paper"
DIAS      = ["03_11", "01_12"]
DESFASE_H = {"01_12": -4, "03_11": -3}                    # hora local de la captura - UTC
RANGO     = {"03_11": ("09:35", "11:45"), "01_12": ("10:25", "14:15")}   # horas que se dibujan
ANCHO_IN, ALTO_IN = 7.16, 3.6                             # doble columna IEEE
ANCHO_JUPYTER = 1100                                      # pixeles con los que se ensena en el cuaderno
FUENTE    = 10                                            # puntos: ejes, marcas, leyenda (todo)
FUENTE_ATAQUES = None                                     # nombres de los ataques arriba; None = FUENTE - 0.5
FUENTE_LEYENDA = 9                                     # None = FUENTE
COLUMNAS_LEYENDA = None                                   # columnas de la leyenda; None = las que quepan (3, 2 o 1)
MOSTRAR_CIC = True                                        # barra con el horario publicado por CIC
UMBRAL_SIN = 50                                           # mediana de paq/s por debajo: franja "sin ataque" (rayada)
NOMBRES   = {"Portmap": "PortMap", "UDPLag": "UDP-Lag", "UDP-lag": "UDP-Lag", "Syn": "SYN"}   # el resto: sin el prefijo DrDoS_
TEXTOS    = {"y_izq": "Attacker packets/s (captured, 10-s mean)",
             "y_dcha": "Label in the official dataset",
             "x": "Local time of the capture",
             "trafico": "Attacker packets/s (left axis)",
             "filas": "Official CSV flows (right axis)",
             "cic": "Published CIC schedule (right axis)",
             "franja": "Observed attack window",
             "sin": "Window without attack traffic"}
# -----------------------------------------------------------------

TINTA, TINTA2, SERIE, FONDO = "#0b0b0b", "#52514e", "#2a78d6", "#ffffff"
BANDA, CIC, FILAS, RAYA = "#e4e2dc", "#8f8c84", "#3d3c38", "#bdbab2"
ZONA_FILAS = 0.78          # parte de abajo del eje derecho que ocupan las filas (arriba van los nombres)


def nombre(lab):
    return NOMBRES.get(lab, lab.replace("DrDoS_", ""))


def figura(dia, perfil, ata):
    dh = pd.Timedelta(hours=DESFASE_H[dia])
    t = pd.to_datetime(perfil["seg_utc"], unit="s") + dh
    fecha = t.iloc[0].strftime("%Y-%m-%d")
    x0, x1 = pd.Timestamp(f"{fecha} {RANGO[dia][0]}"), pd.Timestamp(f"{fecha} {RANGO[dia][1]}")
    p = perfil.set_index(t)
    pps = p["att_pk"].resample("10s").sum() / 10
    pps = pps[(pps.index >= x0) & (pps.index < x1)]
    a = ata[ata["dia"] == dia].copy()
    if a.empty:
        raise SystemExit(f"ERROR: ataques.csv no tiene el dia {dia}")
    a["ini"] = pd.to_datetime(fecha + " " + a["desde"])
    a["fin"] = pd.to_datetime(fecha + " " + a["hasta"]) + pd.Timedelta(seconds=1)
    a = a.sort_values("ini").reset_index(drop=True)
    med = {r.ataque: p.loc[(p.index >= r.ini) & (p.index < r.fin), "att_pk"].median() for r in a.itertuples()}
    a["sin"] = [not (med[r.ataque] >= UMBRAL_SIN) for r in a.itertuples()]

    fig = Figure(figsize=(ANCHO_IN, ALTO_IN), layout="constrained")   # sin pyplot; el layout encaja todo en el tamano
    ax2 = fig.add_subplot()                                 # ax2: eje derecho (etiquetas oficiales), al fondo
    ax = ax2.twinx()                                        # ax: eje izquierdo (paquetes/s), encima
    ax.yaxis.tick_left()
    ax.yaxis.set_label_position("left")
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    fig.patch.set_facecolor(FONDO)
    ax2.set_facecolor(FONDO)
    for x in (ax, ax2):
        x.spines["top"].set_visible(False)
        x.tick_params(colors=TINTA2, labelsize=FUENTE, length=2.5)

    # franjas observadas (al fondo) y su nombre arriba
    arriba = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for r in a.itertuples():
        if r.fin <= x0 or r.ini >= x1:
            continue
        b0, b1 = max(r.ini, x0), min(r.fin, x1)
        ax2.axvspan(b0, b1, color=BANDA, lw=0, zorder=0, hatch="////" if r.sin else None,
                    fill=not r.sin, ec=RAYA if r.sin else None)
        ax.text(b0 + (b1 - b0) / 2, 0.985, nombre(r.ataque), transform=arriba, rotation=90, ha="center", va="top",
                fontsize=F_ATAQUES, color=TINTA2 if r.sin else TINTA)

    # eje derecho: una fila por etiqueta oficial (de abajo arriba, en orden de hora)
    n = len(a)
    desborda = []
    for y, r in enumerate(a.itertuples()):
        cic = isinstance(r.cic, str) and "-" in r.cic
        if cic:
            c0 = pd.Timestamp(f"{fecha} {r.cic.split('-')[0]}")
            c1 = pd.Timestamp(f"{fecha} {r.cic.split('-')[1]}") + pd.Timedelta(minutes=1)
            if MOSTRAR_CIC and c1 > x0 and c0 < x1:
                ax2.barh(y, min(c1, x1) - max(c0, x0), left=max(c0, x0), height=0.6, fill=False, ec=CIC,
                         lw=0.7, zorder=1)
        fuera_d, fuera_i = [], []
        col = f"filas_{r.ataque}"
        if col in p.columns:
            f = p[col].resample("10s").sum()
            f = f[f > 0]
            dentro = f[(f.index >= x0) & (f.index < x1)]
            ax2.scatter(dentro.index, np.full(len(dentro), y), marker="|", s=16, lw=0.7, color=FILAS, zorder=2)
            if len(f) and f.index.max() >= x1:
                fuera_d.append(f"flows to {f.index.max():%H:%M}")
            if len(f) and f.index.min() < x0:
                fuera_i.append(f"flows from {f.index.min():%H:%M}")
        if cic and MOSTRAR_CIC:
            if c1 > x1:
                fuera_d.insert(0, f"CIC to {r.cic.split('-')[1]}")
            if c0 < x0:
                fuera_i.insert(0, f"CIC from {r.cic.split('-')[0]}")
        for notas, xb, mk in ((fuera_d, x1, ">"), (fuera_i, x0, "<")):
            if notas:
                color = FILAS if any(s.startswith("flows") for s in notas) else "#9c9a93"
                ax2.plot([xb], [y], marker=mk, ms=3.5, color=color, clip_on=False, zorder=5, ls="none")
                desborda.append(f"{nombre(r.ataque)}: " + ", ".join(notas))
    ax2.set_yticks(range(n), [nombre(l) for l in a["ataque"]], color=TINTA2)
    ax2.set_ylim(-0.7, (n - 0.3) / ZONA_FILAS)
    ax2.spines["right"].set_bounds(-0.5, n - 0.5)
    ax2.set_ylabel(TEXTOS["y_dcha"], color=TINTA2)

    # eje izquierdo: trafico del atacante
    ax.plot(pps.index, pps.to_numpy(), color=SERIE, lw=0.8, drawstyle="steps-post", zorder=3)
    ax.set_yscale("symlog", linthresh=10, linscale=0.4)
    ax.set_ylim(0, 2e7)
    ax.set_yticks([0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.spines["left"].set_bounds(0, 1e6)
    ax.set_ylabel(TEXTOS["y_izq"], color=TINTA2)

    ax2.set_xlim(x0, x1)
    ax2.set_xlabel(TEXTOS["x"], color=TINTA2)
    ax2.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 15, 30, 45] if dia == "03_11" else [0, 30]))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ley = [Line2D([], [], color=SERIE, lw=1.2, label=TEXTOS["trafico"]),
           Line2D([], [], color=FILAS, marker="|", ls="none", markersize=6, label=TEXTOS["filas"])]
    if MOSTRAR_CIC:
        ley.append(Patch(fc="none", ec=CIC, lw=0.7, label=TEXTOS["cic"]))
    ley += [Patch(fc=BANDA, ec="none", label=TEXTOS["franja"]),
            Patch(fc=FONDO, ec=RAYA, hatch="////", label=TEXTOS["sin"])]
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    for ncol in ([COLUMNAS_LEYENDA] if COLUMNAS_LEYENDA else [3, 2, 1]):   # None: las que quepan a lo ancho
        leg = fig.legend(handles=ley, loc="outside lower center", ncol=ncol, frameon=False, fontsize=F_LEYENDA,
                         handlelength=1.6, columnspacing=1.5)
        fig.canvas.draw()
        if leg.get_window_extent().width <= 0.98 * fig.bbox.width or ncol == 1:
            break
        leg.remove()
    for eje in (ax, ax2):                                   # etiqueta del eje y mas larga que el eje: a dos lineas
        lab = eje.yaxis.label
        if lab.get_window_extent().height > 0.95 * eje.get_window_extent().height and "\n" not in lab.get_text():
            t = lab.get_text()
            i = t.find(" (") if " (" in t else t.rfind(" ", 0, len(t) // 2 + 1)
            lab.set_text(t[:i] + "\n" + t[i + 1:].lstrip())
            fig.canvas.draw()

    os.makedirs(SALIDA, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SALIDA, f"trafico_{dia}.{ext}"), dpi=300, facecolor=FONDO)
    print(f"[+] {SALIDA}/trafico_{dia}.pdf y .png")
    if desborda:
        print("    Fuera del rango dibujado (triangulos en el borde; para el pie de la figura):")
        for d in desborda:
            print(f"      {d}")
    if "ipykernel" in sys.modules:                          # en Jupyter: se ensena la imagen guardada
        from IPython.display import Image, display
        display(Image(filename=os.path.join(SALIDA, f"trafico_{dia}.png"), width=ANCHO_JUPYTER))
    return fig


def main():
    global F_ATAQUES, F_LEYENDA
    F_ATAQUES = FUENTE - 0.5 if FUENTE_ATAQUES is None else FUENTE_ATAQUES
    F_LEYENDA = FUENTE if FUENTE_LEYENDA is None else FUENTE_LEYENDA
    estilo = {"font.size": FUENTE, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
              "xtick.major.width": 0.6, "ytick.major.width": 0.6}
    ata = pd.read_csv(os.path.join(ENTRADA, "ataques.csv"), dtype={"dia": str})
    for c in ("desde", "hasta", "cic"):
        if c not in ata.columns:
            raise SystemExit(f"ERROR: {ENTRADA}/ataques.csv no tiene la columna '{c}': lanza paso1_describe_ataques.py")
    for dia in DIAS:
        ruta = os.path.join(ENTRADA, f"perfil_{dia}.csv")
        if not os.path.exists(ruta):
            print(f"!! no encuentro {ruta}: me salto el dia {dia}")
            continue
        with matplotlib.rc_context(estilo):                 # el estilo solo vale para esta figura
            figura(dia, pd.read_csv(ruta), ata)


if __name__ == "__main__":
    main()