#!/usr/bin/env python3
# graficas_bateria.py v1.11 (2026-12-22)
#
# Analiza una o varias baterias de la emulacion (bateria.sh) y hace sus tablas y
# figuras. Lee solo las carpetas de bateria que le digas (CARPETAS o los
# argumentos), sin subcarpetas; para juntar varias baterias de X, pon todas sus
# carpetas. En cada (X, depth) se suman todos los ataques de todas las
# ejecuciones. Si hay lanzador_*.csv (lanza_ataques.py), el tipo de ataque sale
# de ahi y no de SECUENCIA, y se descartan las ejecuciones de la grafica de
# escalado (multiplicador distinto de SOLO_MULTIPLICADOR), con sus sondeos. Los
# ficheros vacios que deja el controlador al arrancar con el hosts.json anterior
# (sin ningun ataque) se ignoran solos. Figuras en ingles y sin titulo: la
# leyenda da los switches del arbol (2^depth - 1) y los ataques se escriben como
# en el paper (SYN, UDP-Lag); en fig_cpu_media, durante el ataque linea continua
# y en reposo rayada con marcador hueco (mismo color por depth). La fuente, los
# tamanos de letra y de las figuras y DESPLAZA (separar un poco en horizontal
# las series de cada X para que no se tapen las barras de error) se cambian en
# CONFIGURACION.
#
# Que es una ejecucion: los CSV del medidor (ataques_, drops_, recursos_)
# comparten la fecha del nombre; una ejecucion vale si su ataques_ tiene al
# menos un ataque. Los del controlador (sondeos_) se suman todos los que tengan
# filas.
#
# Salida (en SALIDA = <primera carpeta>/graficas):
#   resumen_bateria.csv   una fila por (X, depth) con todas las cifras
#   ataques_todos.csv     todos los ataques, con su ejecucion y tipo
#   ejecuciones.csv       que ejecuciones se han usado
#   fig_mitigacion, fig_cpu_max, fig_cpu_media, fig_mitigacion_tipo (.png y .pdf)
#
# Uso:  python3 graficas_bateria.py <carpeta bateria> [<carpeta bateria> ...]   (sin argumentos: CARPETAS)
import sys
import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================== CONFIGURACION ==============================
CARPETAS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "log_ctrl_PoC_sindup")]   # carpetas de las baterias a juntar
SECUENCIA = ["LDAP", "MSSQL", "NetBIOS", "Syn", "UDP"]   # orden en que lanza_ataques.py los alterna (por defecto)
NOMBRE_FIG = {"Syn": "SYN", "UDP-lag": "UDP-Lag"}        # como se escriben en las figuras
CLASE_OK = {"LDAP": "reflexion", "MSSQL": "reflexion", "NetBIOS": "reflexion",
            "Syn": "exploit-tcp", "UDP": "exploit-udp"}
QUITA_ARRANQUE = 15        # s de recursos que se descartan al principio de cada ejecucion
SOLO_MULTIPLICADOR = 1     # solo las tandas a la tasa original del PCAP (las de escalado van en grafica_escalado.py)
DEPTHS_COLOR = {2: "#2a78d6", 4: "#eb6834", 6: "#1baf7a", 8: "#eda100"}
DEPTHS_MARCA = {2: "o", 4: "s", 6: "^", 8: "D"}
# --- aspecto de las figuras ---
FUENTE        = "DejaVu Sans"       # familia de letra (p. ej. "Times New Roman", "Arial", "DejaVu Sans")
FUENTE_EJES   = 11                  # nombre de los ejes
FUENTE_NUMEROS = 10                 # numeros de los ejes
FUENTE_LEYENDA = 9                  # leyenda
FUENTE_ANOTA  = 9                   # rotulos X y X/2
TAM_FIG       = (7, 3)            # pulgadas (ancho, alto) de las figuras
TAM_MARCA     = 7                   # tamano de los marcadores
GROSOR_LINEA  = 2
DESPLAZA      = 0.05               # separacion horizontal entre series en un mismo X (0 = misma vertical)
# ==========================================================================
if len(sys.argv) > 1:
    CARPETAS = sys.argv[1:]
CARPETAS = [os.path.abspath(os.path.expanduser(c)) for c in CARPETAS]
for c in CARPETAS:
    if not os.path.isdir(c):
        sys.exit(f"no existe {c}")
SALIDA = os.path.join(CARPETAS[0], "graficas")
print("baterias:", ", ".join(CARPETAS))
os.makedirs(SALIDA, exist_ok=True)
PAT = re.compile(r"^(?P<tipo>[a-z]+)_X(?P<x>[\d.]+)_tree(?P<d>\d+)_(?P<f>\d{8}_\d{6})\.csv$")


def lista(tipo):
    """[(X, depth, fecha, ruta)] de un tipo de CSV."""
    r = []
    for f in [g for c in CARPETAS for g in glob.glob(os.path.join(c, f"{tipo}_*.csv"))]:
        m = PAT.match(os.path.basename(f))
        if m:
            r.append((float(m["x"]), int(m["d"]), m["f"], f))
    return r


def lee(f):
    try:
        return pd.read_csv(f)
    except Exception:
        return pd.DataFrame()


# ------------------------------- lectura -------------------------------
import time as _t
LZ = []                                                   # lo que lanzo lanza_ataques.py
for f in [g for c in CARPETAS for g in glob.glob(os.path.join(c, "lanzador_*.csv"))]:
    m = re.match(r"^lanzador_M([\d.]+)_tree(\d+)_", os.path.basename(f))
    t = lee(f)
    if m and not t.empty:
        t["depth"] = int(m.group(2))
        LZ.append(t)
LZ = pd.concat(LZ, ignore_index=True) if LZ else pd.DataFrame(columns=["t_lanzado_epoch", "depth", "ataque", "multiplicador"])


def del_lanzador(t0, d):
    """(ataque, multiplicador, metodo) del lanzador para un ataque del medidor, o Nones si no hay."""
    c = LZ[(LZ.depth == d) & ((LZ.t_lanzado_epoch - t0).abs() < 5)]
    if not len(c):
        return None, None, None
    r = c.loc[(c.t_lanzado_epoch - t0).abs().idxmin()]
    return r.ataque, float(r.multiplicador), (r.metodo if "metodo" in r and isinstance(r.metodo, str) else "propuesto")


def epoch(fecha):
    return _t.mktime(_t.strptime(fecha, "%Y%m%d_%H%M%S"))


ataques, recursos, drops, sondeos, ejec, validas = [], [], [], [], [], []
for x, d, fecha, f in sorted(lista("ataques")):
    a = lee(f)
    if a.empty:
        continue                                          # fichero del arranque, sin ataques
    lz = [del_lanzador(t0, d) for t0 in a.t0_epoch]
    mul = [m for _, m, _ in lz if m is not None]
    if mul and max(mul) != SOLO_MULTIPLICADOR:
        continue                                          # tanda de la grafica de escalado
    if any(me == "baseline" for _, _, me in lz):
        continue                                          # tanda del metodo baseline (controlador sin deteccion)
    validas.append((x, d, epoch(fecha)))
    a["ataque"] = [t if t is not None else SECUENCIA[(n - 1) % len(SECUENCIA)] for (t, _, _), n in zip(lz, a.n)]
    a["multi_ok"] = [c == CLASE_OK.get(t) for c, t in zip(a.clase, a.ataque)]
    a["X"], a["depth"], a["ejecucion"] = x, d, fecha
    ataques.append(a)
    ejec.append(dict(X=x, depth=d, ejecucion=fecha, ataques=len(a), mitigados=int(a.mitigado.sum())))
    base = os.path.join(os.path.dirname(f), os.path.basename(f).replace("ataques_", "{}_", 1))
    r = lee(base.format("recursos"))
    if not r.empty:
        r = r[r.flowstats > 0].iloc[QUITA_ARRANQUE:].copy()
        r["X"], r["depth"], r["ejecucion"] = x, d, fecha
        recursos.append(r)
    dr = lee(base.format("drops"))
    if not dr.empty:
        dr["X"], dr["depth"], dr["ejecucion"] = x, d, fecha
        drops.append(dr)
for x, d, fecha, f in lista("sondeos"):
    s = lee(f)
    if not any(x == vx and d == vd and abs(epoch(fecha) - ve) <= 10 for vx, vd, ve in validas):
        continue                                          # sondeos de una tanda descartada
    if not s.empty:
        s["X"], s["depth"], s["ejecucion"] = x, d, fecha
        sondeos.append(s)
if not ataques:
    sys.exit(f"no hay ningun ataque en {", ".join(CARPETAS)}")
A = pd.concat(ataques, ignore_index=True)
R = pd.concat(recursos, ignore_index=True) if recursos else pd.DataFrame(columns=["X", "depth", "en_ataque", "cpu_proceso"])
D = pd.concat(drops, ignore_index=True) if drops else pd.DataFrame(columns=["X", "depth", "tipo"])
S = pd.concat(sondeos, ignore_index=True) if sondeos else pd.DataFrame()
E = pd.DataFrame(ejec)

# ------------------------------- resumen -------------------------------
fil = []
for (x, d), a in A.groupby(["X", "depth"]):
    m = a[a.mitigado == 1]
    r = R[(R.X == x) & (R.depth == d)]
    rep = r[r.en_ataque == 0]
    dr = D[(D.X == x) & (D.depth == d)]
    so = S[(S.X == x) & (S.depth == d)] if not S.empty else pd.DataFrame()
    fila = dict(X=x, depth=d, ejecuciones=int((E.X == x).mul(E.depth == d).sum()), ataques=len(a),
                mitigados=int(a.mitigado.sum()),
                mit_media=m.mitigacion_s.mean(), mit_std=m.mitigacion_s.std(),
                mit_min=m.mitigacion_s.min(), mit_max=m.mitigacion_s.max(),
                det_media=m.deteccion_s.mean(),
                inst_media_ms=1e3 * m.instalacion_s.mean(), inst_max_ms=1e3 * m.instalacion_s.max(),
                sondeo1=int((m.sondeo_regla == 1).sum()), sondeo_max=int(m.sondeo_regla.max()) if len(m) else 0,
                cpumax_media=a.cpu_max.mean(), cpumax_min=a.cpu_max.min(), cpumax_max=a.cpu_max.max(),
                cpumedia_ataque=a.cpu_media.mean(),
                cpu_reposo=rep.cpu_proceso.mean(), cpu_reposo_max=rep.cpu_proceso.max(),
                rss_max=a.rss_mb_max.max(),
                drops_ataque=int((dr.tipo == "ataque").sum()),
                drops_hacia_atacante=int((dr.tipo == "hacia_atacante").sum()),
                drops_falsos=int((dr.tipo == "falso").sum()),
                multi_ok=int(a.multi_ok.sum()))
    if not so.empty:
        ronda = so.groupby(["ejecucion", "sondeo"]).ms_total.sum()
        fila.update(ms_ronda_media=ronda.mean(), ms_ronda_max=ronda.max(),
                    sondeos_saltados=int(so.groupby("ejecucion").saltados_total.max().sum()))
    fil.append(fila)
T = pd.DataFrame(fil).sort_values(["X", "depth"])
T.to_csv(os.path.join(SALIDA, "resumen_bateria.csv"), index=False)
A.to_csv(os.path.join(SALIDA, "ataques_todos.csv"), index=False)
E.sort_values(["X", "depth", "ejecucion"]).to_csv(os.path.join(SALIDA, "ejecuciones.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print(f"{len(E)} ejecuciones, {len(A)} ataques, {int(A.mitigado.sum())} mitigados\n")
print(T[["X", "depth", "ejecuciones", "ataques", "mitigados", "mit_media", "mit_min", "mit_max",
         "cpumax_media", "cpumax_min", "cpumax_max", "cpu_reposo", "drops_falsos", "drops_hacia_atacante",
         "multi_ok"]].round(3).to_string(index=False))
if (D.tipo == "falso").any():
    print("\nDROPS DE TRAFICO BENIGNO:")
    print(D[D.tipo == "falso"].to_string(index=False))
else:
    print("\nningun drop de trafico benigno")
print("\nmulticlase: aciertos / total por tipo de ataque")
print(A.groupby("ataque").multi_ok.agg(["sum", "count"]).to_string())

# ------------------------------- graficas -------------------------------
TXT, TXT2, GRID, FONDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": FUENTE, "font.size": FUENTE_NUMEROS, "axes.labelsize": FUENTE_EJES,
                     "xtick.labelsize": FUENTE_NUMEROS, "ytick.labelsize": FUENTE_NUMEROS,
                     "legend.fontsize": FUENTE_LEYENDA, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
XS = sorted(T.X.unique())
DEPTHS = sorted(T.depth.unique())
DES = {d: f for d, f in zip(DEPTHS, np.exp(np.linspace(-DESPLAZA, DESPLAZA, len(DEPTHS))) if len(DEPTHS) > 1 else [1.0])}
XR = np.array([min(XS) * 0.8, max(XS) * 1.3])
YT = [v for v in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) ]


def n_txt():
    lo, hi = T.ataques.min(), T.ataques.max()
    return f"n = {lo} ataques por punto" if lo == hi else f"n = {lo}-{hi} ataques por punto"


def ejes_x(ax):
    ax.set_xscale("log")
    ax.set_xticks(XS)
    ax.set_xticklabels([f"{x:g}" for x in XS])
    ax.minorticks_off()
    ax.set_xlim(min(XS) * 0.75, max(XS) * 1.8)
    ax.set_xlabel("Polling period X (s)")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def eje_y_log(ax, lo, hi):
    ax.set_yscale("log")
    t = [v for v in YT if lo * 0.7 <= v <= hi * 1.5]
    ax.set_yticks(t)
    ax.set_yticklabels([f"{v:g}" for v in t])
    ax.minorticks_off()


def referencias(ax):
    ax.plot(XR, XR, color=TXT2, lw=1, ls="--")
    ax.plot(XR, XR / 2, color=TXT2, lw=1, ls=":")
    ax.text(XR[1] * 1.03, XR[1], "X", color=TXT2, fontsize=FUENTE_ANOTA, va="center")
    ax.text(XR[1] * 1.03, XR[1] / 2, "X/2", color=TXT2, fontsize=FUENTE_ANOTA, va="center")


def serie(ax, col, lo, hi):
    for d in DEPTHS:
        t = T[T.depth == d].sort_values("X")
        ax.errorbar(t.X * DES[d], t[col], yerr=[t[col] - t[lo], t[hi] - t[col]], color=DEPTHS_COLOR.get(d, TXT2),
                    marker=DEPTHS_MARCA.get(d, "o"), ms=TAM_MARCA, lw=GROSOR_LINEA, capsize=3, elinewidth=1.2, mec=FONDO,
                    mew=1, label=leyenda(d))


def leyenda(d):
    return f"Tree depth {d} ({2 ** d - 1} switches)"


def guarda(fig, nombre):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SALIDA, f"{nombre}.{ext}"))
    plt.close(fig)


# 1) tiempo de mitigacion
fig, ax = plt.subplots(figsize=TAM_FIG)
referencias(ax)
serie(ax, "mit_media", "mit_min", "mit_max")
ejes_x(ax)
eje_y_log(ax, T.mit_min.min(), T.mit_max.max())
ax.set_ylabel("Mitigation time (s)")
ax.legend(frameon=False, loc="upper left")
guarda(fig, "fig_mitigacion")

# 2) pico de CPU por ataque
fig, ax = plt.subplots(figsize=TAM_FIG)
serie(ax, "cpumax_media", "cpumax_min", "cpumax_max")
ejes_x(ax)
ax.set_ylim(0, None)
ax.set_ylabel("Peak controller CPU\n(% of one core)")
ax.legend(frameon=False)
guarda(fig, "fig_cpu_max")

# 3) CPU media: durante el ataque (linea continua) y en reposo (rayada, marcador hueco), misma grafica
from matplotlib.lines import Line2D
fig, ax = plt.subplots(figsize=TAM_FIG)
for d in DEPTHS:
    t = T[T.depth == d].sort_values("X")
    c, mk = DEPTHS_COLOR.get(d, TXT2), DEPTHS_MARCA.get(d, "o")
    ax.plot(t.X, t.cpumedia_ataque, color=c, marker=mk, ms=TAM_MARCA, lw=GROSOR_LINEA, mec=FONDO, mew=1)
    ax.plot(t.X, t.cpu_reposo, color=c, marker=mk, ms=TAM_MARCA, lw=GROSOR_LINEA, ls=(0, (4, 2)),
            mfc=FONDO, mec=c, mew=1.5)
ejes_x(ax)
ax.set_ylim(0, None)
ax.set_ylabel("Mean controller CPU\n(% of one core)")
h = [Line2D([], [], color=DEPTHS_COLOR.get(d, TXT2), marker=DEPTHS_MARCA.get(d, "o"), ms=TAM_MARCA,
            ls="none", mec=FONDO, label=leyenda(d)) for d in DEPTHS]
h += [Line2D([], [], color=TXT2, lw=GROSOR_LINEA, label="During attack (15 s)"),
      Line2D([], [], color=TXT2, lw=GROSOR_LINEA, ls=(0, (4, 2)), marker="o", mfc=FONDO, mec=TXT2, ms=TAM_MARCA,
             label="Idle (benign traffic only)")]
# (los depth solo con su marcador; el tipo de linea, en gris, dice si es ataque o reposo)
ax.legend(handles=h, frameon=False)
guarda(fig, "fig_cpu_media")

# 4) mitigacion por tipo de ataque (todas las depth juntas)
COLT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MKT = ["o", "s", "^", "D", "v", "P", "X", "*"]
tipos = [t for t in SECUENCIA if t in set(A.ataque)]
mt = A[A.mitigado == 1].groupby(["X", "ataque"]).mitigacion_s.mean().unstack()
fig, ax = plt.subplots(figsize=TAM_FIG)
ax.plot(XR, XR / 2, color=TXT2, lw=1, ls=":")
ax.text(XR[1] * 1.03, XR[1] / 2, "X/2", color=TXT2, fontsize=FUENTE_ANOTA, va="center")
for i, tp in enumerate(tipos):
    ax.plot(mt.index * np.exp(DESPLAZA * (2 * i / max(1, len(tipos) - 1) - 1)), mt[tp], color=COLT[i % 8], marker=MKT[i % 8], ms=TAM_MARCA, lw=GROSOR_LINEA,
            mec=FONDO, mew=1, label=NOMBRE_FIG.get(tp, tp))
ejes_x(ax)
eje_y_log(ax, np.nanmin(mt.values), np.nanmax(mt.values))
ax.set_ylabel("Mean mitigation time (s)")
ax.legend(frameon=False, ncol=2)
guarda(fig, "fig_mitigacion_tipo")
print(f"\n{n_txt()}; tablas y figuras en {SALIDA}")