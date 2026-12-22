#!/usr/bin/env python3
# grafica_escalado.py v2.14 (2026-12-22)
#
# Compara lo que gasta el metodo propuesto con lo que gasta el baseline del paper,
# CICFlowMeter V4, a las mismas tasas de ataque (x la tasa original de CIC-DDoS2019):
#   - Propuesto: la bateria de la emulacion (bateria.sh) en CARPETAS: memoria = RSS
#     maximo del controlador en el ataque, CPU = media durante el ataque (medidor.py).
#   - CICFlowMeter: escalado_cfm.csv de paso5b_escalado_cfm.py (120 s de captura con los
#     paquetes de 120*m s del ataque): memoria = RAM_GB; CPU = CPU_media_% / 100 x ritmo, los
#     nucleos que necesita para ir al ritmo de la captura (procesa offline mas rapido que la
#     captura); con CPU_TIEMPO_REAL = False, CPU_media_% tal cual. Los trozos que no caben en
#     la memoria de Java (16 GB) no tienen valor.
# En cada tasa se dibuja la media de los ataques con su [min, max], una curva por metodo;
# CICFlowMeter, solo en las tasas en las que caben todos sus ataques. Por encima del limite
# (LIMITE_GB en memoria, NUCLEOS_MAQUINA en CPU) va una franja sombreada (ahi no cabe o no va
# en tiempo real) y debajo de cada tasa, cuantos ataques no caben ("3/5 OOM"). Lo que se
# dibuja en las tasas en las que algun ataque no cabe lo elige FALLOS:
#   "puntos"      (la figura del paper) cada ataque que cabe, cuadrado hueco con su valor
#                 medido; cada uno que no cabe, triangulo arriba en la franja, sin valor
#   "triangulos"  como "puntos", pero cada ataque que no cabe va a la altura de su valor
#                 extrapolado de sus propias medidas a tasas mas bajas (recta en log-log de sus
#                 ULTIMOS_PUNTOS ultimas tasas medidas; en memoria, como poco LIMITE_GB). En CPU,
#                 la que llevaba gastada su ejecucion cuando se paro / segundos de captura
#                 (cpu_s / dur_s, cota inferior) o, si no se lanzo, la de la tasa anterior.
#                 Valores en escalado_triangulos.csv
#   "extrapola"   media, min y max extrapolados (recta en log-log) de las tasas en las que caben
#                 todos, en gris y discontinua (NOMBRE_EXTRA)
#   "mixto"       punto gris (media, min y max) de todos los ataques: medidos si caben y, si no,
#                 extrapolados de sus propias medidas (en memoria, como poco LIMITE_GB; en CPU,
#                 como poco lo que gastaron antes de quedarse sin memoria). Valores en
#                 escalado_mixto.csv
# En escalado_resumen.csv van tambien los valores medidos de los que caben.
# Salida (en <primera carpeta>/graficas):
#   escalado_ataques.csv   un ataque del propuesto por fila (tasa, CPU, memoria, mitigacion)
#   escalado_resumen.csv   una fila por metodo y tasa (ataques, fallos, media/min/max)
#   fig_escalado_memoria, fig_escalado_cpu, fig_escalado_mitigacion (.png y .pdf)
#
# Uso:  python3 grafica_escalado.py [<carpeta bateria> ...]   (sin argumentos: CARPETAS)
import os
import re
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.lines

def _busca(*rel):
    """Primera ruta que exista entre ../Analysis/<rel> (repositorio) y ../CICDDoS2019_CSV/<rel> (portatil)."""
    for raiz in ("Analysis", "CICDDoS2019_CSV"):
        p = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", raiz, *rel))
        if os.path.exists(p):
            return p
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Analysis", *rel))


# ============================== CONFIGURACION ==============================
CARPETAS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "log_ctrl_Comparativa_sindup")]   # baterias del propuesto
CFM_ESCALADO = _busca("consumo_cfm_escalado", "escalado_cfm.csv")   # de paso5b_escalado_cfm.py
LIMITE_GB = 16             # memoria de Java en paso5b (JAVA_MEM): por encima, sin memoria
NUCLEOS_MAQUINA = 16       # nucleos de la maquina de paso5b: por encima, CICFlowMeter no va en tiempo real
EXTRAPOLA = True           # (solo con FALLOS = "extrapola") extrapolacion en gris
FALLOS    = "puntos"       # tasas con ataques que no caben: "puntos", "triangulos", "extrapola" o "mixto" (ver arriba)
ULTIMOS_PUNTOS = 3         # (mixto y triangulos) tasas medidas de cada ataque con las que se extrapola el suyo
CPU_TIEMPO_REAL = True     # CPU de CICFlowMeter en nucleos para ir al ritmo de la captura (False = tal cual)
SOLO_X     = None          # p. ej. 1: usar solo las tandas con ese X (None = todas)
SOLO_DEPTH = None          # p. ej. 4 (None = todas)
TOLERANCIA = 5             # s maximos entre la hora del lanzador y el primer packet-in del medidor
COLOR_PROP, COLOR_CFM = "#0e4486", "#508bd3"
COLOR_EXTRA = "#8d8b85"     # extrapolacion de CICFlowMeter
SOMBRA      = "#eeece6"     # zona por encima del limite
NOMBRE_PROP = "Proposed (in-controller)"
NOMBRE_CFM  = "CICFlowMeter V4 (baseline)"
NOMBRE_EXTRA = "CICFlowMeter V4 (extrapolated)"
NOMBRE_UNO   = "CICFlowMeter V4 (each attack that fits)"
NOMBRE_OOM   = "CICFlowMeter V4 (out of memory)"
NOMBRE_MIXTO = "CICFlowMeter V4 (including OOM attacks)"
NOMBRE_TRI   = "CICFlowMeter V4 (OOM, estimated)"
COLOR_OOM    = "#52514e"
# --- aspecto de las figuras (como graficas_bateria.py) ---
FUENTE         = "DejaVu Sans"
FUENTE_EJES    = 11
FUENTE_NUMEROS = 10
FUENTE_LEYENDA = 9
FUENTE_ANOTA   = 9
TAM_FIG        = (7, 3)
TAM_MARCA      = 7
GROSOR_LINEA   = 2
DESPLAZA       = 0.06      # separacion horizontal entre metodos en cada tasa (0 = misma vertical)
# ==========================================================================
if len(sys.argv) > 1:
    CARPETAS = sys.argv[1:]
CARPETAS = [os.path.abspath(os.path.expanduser(c)) for c in CARPETAS]
for c in CARPETAS:
    if not os.path.isdir(c):
        sys.exit(f"no existe {c}")
SALIDA = os.path.join(CARPETAS[0], "graficas")
os.makedirs(SALIDA, exist_ok=True)
P_LANZ = re.compile(r"^lanzador_M(?P<m>[\d.]+)_tree(?P<d>\d+)_(?:[a-z]+_)?(?P<f>\d{8}_\d{6})\.csv$")
P_ATQ = re.compile(r"^ataques_X(?P<x>[\d.]+)_tree(?P<d>\d+)_(?P<f>\d{8}_\d{6})\.csv$")


def busca(patron):
    """CSV de las carpetas de CARPETAS (sin subcarpetas)."""
    return sorted(g for c in CARPETAS for g in glob.glob(os.path.join(c, patron)))


def lee(f):
    try:
        return pd.read_csv(f)
    except Exception:
        return pd.DataFrame()


# --------------------------- propuesto (emulacion) ---------------------------
L = []
for f in busca("lanzador_*.csv"):
    m = P_LANZ.match(os.path.basename(f))
    t = lee(f)
    if m and not t.empty:
        if "metodo" in t and (t.metodo != "propuesto").any():
            continue                                   # tandas que no son del metodo propuesto
        t["depth"], t["ejecucion"] = int(m["d"]), m["f"]
        L.append(t)
if not L:
    sys.exit(f"no hay lanzador_*.csv en {CARPETAS}: espera a que acabe al menos una tanda de bateria.sh")
L = pd.concat(L, ignore_index=True)
A = []
for f in busca("ataques_*.csv"):
    m = P_ATQ.match(os.path.basename(f))
    t = lee(f)
    if m and not t.empty:
        t["X"], t["depth_a"] = float(m["x"]), int(m["d"])
        A.append(t)
A = pd.concat(A, ignore_index=True) if A else pd.DataFrame(columns=["t0_epoch", "depth_a", "X"])

fil = []
for _, r in L.iterrows():
    c = A[(A.depth_a == r.depth) & ((A.t0_epoch - r.t_lanzado_epoch).abs() < TOLERANCIA)]
    a = c.loc[(c.t0_epoch - r.t_lanzado_epoch).abs().idxmin()] if len(c) else None
    pps = np.nansum([r.pps_real_ida, r.pps_real_vuelta])
    fil.append(dict(ejecucion=r.ejecucion, n=r.n, ataque=r.ataque, multiplicador=float(r.multiplicador),
                    depth=r.depth, pps_real=pps if pps > 0 else np.nan,
                    X=a.X if a is not None else np.nan,
                    mitigado=a.mitigado if a is not None else np.nan,
                    mitigacion_s=a.mitigacion_s if a is not None else np.nan,
                    cpu_nucleos=a.cpu_media / 100 if a is not None else np.nan,
                    cpu_max_nucleos=a.cpu_max / 100 if a is not None else np.nan,
                    ram_gb=a.rss_mb_max / 1024 if a is not None else np.nan,
                    packetin=a.packetin_ataque if a is not None else np.nan))
E = pd.DataFrame(fil)
if SOLO_X is not None:
    E = E[E.X == SOLO_X]
if SOLO_DEPTH is not None:
    E = E[E.depth == SOLO_DEPTH]
E.to_csv(os.path.join(SALIDA, "escalado_ataques.csv"), index=False)
sin = int(E.X.isna().sum())
print(f"propuesto: {len(E)} ataques en {E.ejecucion.nunique()} tandas ({', '.join(CARPETAS)}); "
      f"depth {[int(v) for v in sorted(E.depth.unique())]}, m {[float(v) for v in sorted(E.multiplicador.unique())]}; "
      f"mitigados {int(E.mitigado.sum())} de {len(E) - sin}" + (f"; {sin} sin pareja en ataques_*.csv" if sin else ""))
Ep = E.dropna(subset=["X"])

# --------------------------- CICFlowMeter (paso5b) ---------------------------
if os.path.exists(CFM_ESCALADO):
    C = pd.read_csv(CFM_ESCALADO, dtype={"dia": str})
    C["multiplicador"] = C.multiplicador.astype(float)
    C["ok"] = C.estado.eq("ok")
    C["ram_gb"] = C.RAM_GB.where(C.ok)
    cpu = C["CPU_media_%"] / 100 * (C.ritmo if CPU_TIEMPO_REAL else 1)
    C["cpu_nucleos"] = cpu.where(C.ok)
    C["pps_real"] = C.paq_s
    print(f"CICFlowMeter: {len(C)} medidas de {CFM_ESCALADO}; fallos de memoria: {int((~C.ok).sum())}")
else:
    C = pd.DataFrame(columns=["ataque", "multiplicador", "ok", "ram_gb", "cpu_nucleos", "pps_real"])
    print(f"AVISO: todavia no hay {CFM_ESCALADO} (paso5b_escalado_cfm.py): solo se dibuja el propuesto")


def agrega(df, col):
    """Por multiplicador: media, min y max de col (sin los fallos) y cuantos ataques hay y fallan."""
    g = df.groupby("multiplicador")
    out = pd.DataFrame({"media": g[col].mean(), "min": g[col].min(), "max": g[col].max(),
                        "ataques": g.size(), "fallos": g[col].apply(lambda v: int(v.isna().sum()))})
    return out


filas = []
for nombre, df in (("propuesto", Ep), ("cicflowmeter", C)):
    if df.empty:
        continue
    for col in ("ram_gb", "cpu_nucleos", "pps_real"):
        a = agrega(df, col).reset_index()
        a.insert(0, "medida", col)
        a.insert(0, "metodo", nombre)
        filas.append(a)
R = pd.concat(filas, ignore_index=True)
R.round(4).to_csv(os.path.join(SALIDA, "escalado_resumen.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print("\n" + R.round(3).to_string(index=False))

# ------------------------------- graficas -------------------------------
TXT, TXT2, GRID, FONDO = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": FUENTE, "font.size": FUENTE_NUMEROS, "axes.labelsize": FUENTE_EJES,
                     "xtick.labelsize": FUENTE_NUMEROS, "ytick.labelsize": FUENTE_NUMEROS,
                     "legend.fontsize": FUENTE_LEYENDA, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
FMT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
MS = sorted(set(Ep.multiplicador) | set(C.multiplicador))


def guarda(fig, nombre):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SALIDA, f"{nombre}.{ext}"))
    plt.close(fig)


def eje_x(ax, etiquetas=None):
    ax.set_xscale("log", base=2)
    ax.set_xticks(MS)
    ax.set_xticklabels(etiquetas or [f"{m:g}x" for m in MS])
    ax.minorticks_off()
    ax.set_xlim(min(MS) / 1.6, max(MS) * 1.6)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curva(ax, g, des, color, marca, nombre):
    g = g[g.media.notna()]
    if g.empty:
        return
    ax.errorbar(g.index * des, g.media, yerr=[g.media - g["min"], g["max"] - g.media], color=color, marker=marca,
                ms=TAM_MARCA, lw=GROSOR_LINEA, capsize=3, elinewidth=1.2, mec=FONDO, mew=1, label=nombre)


def extrapola(g, ms):
    """Ajuste potencial (recta en log-log) de media, min y max de g en ms."""
    lx = np.log(np.asarray(g.index, float))
    out = pd.DataFrame(index=ms)
    for c in ("media", "min", "max"):
        a, b = np.polyfit(lx, np.log(g[c].astype(float)), 1)
        out[c] = np.exp(a * np.log(ms) + b)
    out["min"] = np.minimum(out["min"], out["media"])
    out["max"] = np.maximum(out["max"], out["media"])
    return out


def mixto(col, ms, limite=None):
    """Por tasa de ms: media, min y max de los ataques, medidos si caben y, si no, extrapolados de sus
    propias medidas (ajuste potencial de sus ULTIMOS_PUNTOS ultimas tasas medidas; como poco limite)."""
    filas, det = [], []
    for m in ms:
        v = []
        for ata, g in C.groupby("ataque"):
            r = g[g.multiplicador == m]
            if len(r) and pd.notna(r[col].iloc[0]):
                v.append(float(r[col].iloc[0]))
                det.append(dict(multiplicador=m, ataque=ata, medida=col, valor=v[-1], tipo="medido"))
                continue
            ok = g[g[col].notna() & (g.multiplicador < m)].sort_values("multiplicador").tail(ULTIMOS_PUNTOS)
            if len(ok) < 2:
                continue
            a, b = np.polyfit(np.log(ok.multiplicador.astype(float)), np.log(ok[col].astype(float)), 1)
            e = float(np.exp(a * np.log(m) + b))
            tipo = "extrapolado"
            if limite is not None and col == "ram_gb":
                e = max(e, limite)
            if col == "cpu_nucleos":                           # lo que gasto antes de quedarse sin memoria
                cota = cota_cpu(g, m)
                if cota > e:
                    e, tipo = cota, "cota (CPU gastada sin terminar)"
            v.append(e)
            det.append(dict(multiplicador=m, ataque=ata, medida=col, valor=e, tipo=tipo))
        if v:
            filas.append(dict(multiplicador=m, media=np.mean(v), min=np.min(v), max=np.max(v)))
    return pd.DataFrame(filas).set_index("multiplicador"), pd.DataFrame(det)


def extrapola_ataque(g, m, col, limite=None):
    """Valor de un ataque a la tasa m extrapolado de sus propias medidas a tasas mas bajas (recta en log-log
    de sus ULTIMOS_PUNTOS ultimas tasas medidas); en memoria, como poco limite. None si no hay 2 tasas medidas."""
    ok = g[g[col].notna() & (g.multiplicador < m)].sort_values("multiplicador").tail(ULTIMOS_PUNTOS)
    if len(ok) < 2:
        return None
    a, b = np.polyfit(np.log(ok.multiplicador.astype(float)), np.log(ok[col].astype(float)), 1)
    e = float(np.exp(a * np.log(m) + b))
    if limite is not None and col == "ram_gb":
        e = max(e, limite)
    return e


DETALLE_TRI = []


def cota_cpu(g, m):
    """Nucleos equivalentes que gasto un ataque que no cupo, antes de pararse: cpu_s / s de captura (cota
    inferior: no termino). Si no se lanzo a la tasa m, la cota de la tasa anterior en la que fallo."""
    f = g[(g.multiplicador <= m) & g.cpu_s.notna() & ~g.ok].sort_values("multiplicador")
    if f.empty:
        return 0.0
    r = f.iloc[-1]
    return float(r.cpu_s / r.dur_s)


DETALLE_MIXTO = []


def figura(nombre, col, etiqueta_y, limite=None, texto_limite="", nota_oom=""):
    fig, ax = plt.subplots(figsize=TAM_FIG)
    d = np.exp(DESPLAZA)
    gp = agrega(Ep, col)
    curva(ax, gp, 1 / d, COLOR_PROP, "o", NOMBRE_PROP)
    gc = agrega(C, col) if not C.empty else pd.DataFrame(columns=["media", "min", "max", "ataques", "fallos"])
    # CICFlowMeter medido: solo las tasas en las que caben todos los ataques (y las de antes del primer fallo)
    m_fallo = min([m for m, r in gc.iterrows() if r.fallos] or [np.inf])
    medido = gc[(gc.index < m_fallo) & gc.media.notna()]
    curva(ax, medido, d, COLOR_CFM, "s", NOMBRE_CFM)
    # desde la primera tasa con fallos: extrapolacion de lo medido, en gris y discontinua
    ext = pd.DataFrame(columns=["media", "min", "max"])
    m_ext = [m for m in gc.index if m >= m_fallo]
    uno = C[(C.multiplicador >= m_fallo) & C[col].notna()] if not C.empty else C
    oom_c = C[(C.multiplicador >= m_fallo) & C[col].isna()] if not C.empty else C
    tri = pd.DataFrame(columns=["multiplicador", "valor"])
    if FALLOS == "triangulos" and m_ext:                    # medidos (cuadrados) y extrapolados (triangulos)
        filas = []
        for r in oom_c.itertuples():
            g_at = C[C.ataque == r.ataque]
            if col == "cpu_nucleos":                           # lo que llevaba gastado la ejecucion
                e = cota_cpu(g_at, r.multiplicador) or None
            else:
                e = extrapola_ataque(g_at, r.multiplicador, col, limite)
            if e is not None:
                filas.append(dict(multiplicador=r.multiplicador, ataque=r.ataque, medida=col, valor=e))
        tri = pd.DataFrame(filas, columns=["multiplicador", "ataque", "medida", "valor"])
        DETALLE_TRI.append(tri)
        todos = pd.concat([uno[["multiplicador", "ataque"]].assign(valor=uno[col].astype(float), tipo="medido"),
                           tri[["multiplicador", "ataque", "valor"]].assign(tipo="extrapolado")], ignore_index=True)
        ya = set()
        for m, g in todos.groupby("multiplicador"):          # todos los ataques de la tasa, separados en horizontal
            g = g.sort_values("ataque")
            n = len(g)
            xs = m * d * np.exp(0.06 * (np.arange(n) - (n - 1) / 2))
            for x, r in zip(xs, g.itertuples()):
                if r.tipo == "medido":
                    ax.plot([x], [r.valor], ls="none", marker="s", ms=TAM_MARCA, mfc=FONDO, mec=COLOR_CFM, mew=1.6,
                            color=COLOR_CFM, zorder=3, label=None if NOMBRE_UNO in ya else NOMBRE_UNO)
                    ya.add(NOMBRE_UNO)
                else:
                    ax.plot([x], [r.valor], ls="none", marker="^", ms=TAM_MARCA + 1, color=COLOR_EXTRA, mec=FONDO,
                            mew=0.8, zorder=4, label=None if NOMBRE_TRI in ya else NOMBRE_TRI)
                    ya.add(NOMBRE_TRI)
    elif FALLOS == "mixto" and m_ext and len(medido):       # medidos + extrapolados de cada ataque, en gris
        ext, det = mixto(col, m_ext, limite)
        DETALLE_MIXTO.append(det)
        ax.plot(np.r_[medido.index[-1], ext.index] * d, np.r_[medido.media.iloc[-1], ext.media], color=COLOR_EXTRA,
                ls="--", lw=GROSOR_LINEA, zorder=2)
        ax.errorbar(ext.index * d, ext.media, yerr=[ext.media - ext["min"], ext["max"] - ext.media], ls="none",
                    color=COLOR_EXTRA, marker="s", ms=TAM_MARCA, mfc=FONDO, mec=COLOR_EXTRA, mew=1.5, capsize=3,
                    elinewidth=1.2, label=NOMBRE_MIXTO, zorder=3)
    elif FALLOS == "puntos" and m_ext:                       # cada ataque medido y los que no caben
        for i, (m, g) in enumerate(uno.groupby("multiplicador")):   # separados en horizontal para que no se tapen
            n = len(g)
            xs = m * d * np.exp(0.07 * (np.arange(n) - (n - 1) / 2))
            ax.plot(xs, g[col], ls="none", marker="s", ms=TAM_MARCA, mfc=FONDO, mec=COLOR_CFM, mew=1.6,
                    color=COLOR_CFM, label=NOMBRE_UNO if i == 0 else None, zorder=3)
    elif EXTRAPOLA and m_ext and len(medido) >= 2:
        ext = extrapola(medido, np.array(m_ext, float))
        ax.plot(np.r_[medido.index[-1], ext.index] * d, np.r_[medido.media.iloc[-1], ext.media], color=COLOR_EXTRA,
                ls="--", lw=GROSOR_LINEA, zorder=2)
        ax.errorbar(ext.index * d, ext.media, yerr=[ext.media - ext["min"], ext["max"] - ext.media], ls="none",
                    color=COLOR_EXTRA, marker="s", ms=TAM_MARCA, mfc=FONDO, mec=COLOR_EXTRA, mew=1.5, capsize=3,
                    elinewidth=1.2, label=NOMBRE_EXTRA, zorder=3)
        print(f"\nextrapolacion de CICFlowMeter ({col}):\n" + ext.round(2).to_string())
    ax.set_yscale("log")
    vals = pd.concat([gp[["min", "max"]], medido[["min", "max"]], ext[["min", "max"]]]).stack().dropna().astype(float)
    if FALLOS in ("puntos", "triangulos") and len(uno):
        vals = pd.concat([vals, uno[col].astype(float)])
    if FALLOS == "triangulos" and len(tri):
        vals = pd.concat([vals, tri.valor.astype(float)])
    abajo = 10 ** np.floor(np.log10(vals.min()))            # que haya una marca por debajo de los puntos
    arriba = max(vals.max(), limite or 0) * 4
    ax.set_ylim(abajo if abajo >= vals.min() / 5 else vals.min() / 2, arriba)
    if limite is not None:                                   # por encima del limite: no cabe / no da abasto
        ax.axhspan(limite, arriba, color=SOMBRA, lw=0, zorder=0)
        ax.axhline(limite, color=TXT2, lw=1, ls=":", zorder=1)
        ax.text(min(MS) / 1.45, limite * 1.15, texto_limite, color=TXT, fontsize=FUENTE_ANOTA, va="bottom", ha="left")
    if FALLOS == "puntos" and len(oom_c):                    # los que no caben, arriba en la franja
        y_oom = arriba / 1.8
        for m, g in oom_c.groupby("multiplicador"):
            n = len(g)
            xs = m * d * np.exp(0.07 * (np.arange(n) - (n - 1) / 2))
            ax.plot(xs, np.full(n, y_oom), ls="none", marker="^", ms=TAM_MARCA, color=COLOR_OOM, mec=FONDO, mew=0.8,
                    zorder=4, label=NOMBRE_OOM if m == oom_c.multiplicador.min() else None)
    # en cada tasa, cuantos ataques no caben en la memoria de CICFlowMeter (debajo de la tasa)
    oom = {m: f"\n{int(r.fallos)}/{int(r.ataques)} OOM" for m, r in gc.iterrows() if r.fallos}
    eje_x(ax, [f"{m:g}x" + oom.get(m, "") for m in MS])
    ax.yaxis.set_major_formatter(FMT)
    ax.set_xlabel("Attack rate (x original CIC-DDoS2019 rate)"
                  + (f"\n(OOM: {nota_oom or f'attacks that do not fit in the {LIMITE_GB:g} GB of CICFlowMeter memory'})"
                     if oom else ""))
    ax.set_ylabel(etiqueta_y)
    # leyenda encima: 1a columna CICFlowMeter y debajo su extrapolacion; 2a columna el propuesto
    hl = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    for t in (NOMBRE_EXTRA, NOMBRE_MIXTO):
        if t in hl:
            hl[t] = matplotlib.lines.Line2D([], [], color=COLOR_EXTRA, ls="--", lw=GROSOR_LINEA, marker="s",
                                            ms=TAM_MARCA, mfc=FONDO, mec=COLOR_EXTRA, mew=1.5)
    orden = [t for t in (NOMBRE_CFM, NOMBRE_UNO, NOMBRE_EXTRA, NOMBRE_MIXTO, NOMBRE_TRI, NOMBRE_OOM, NOMBRE_PROP) if t in hl]
    ax.legend([hl[t] for t in orden], orden, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=2 if len(orden) > 1 else 1, borderaxespad=0.3, columnspacing=1.5)
    guarda(fig, nombre)


figura("fig_escalado_memoria", "ram_gb", "Memory (GB)", limite=LIMITE_GB if not C.empty else None,
       texto_limite=f"Out of memory (> {LIMITE_GB:g} GB)",
       nota_oom=f"over {LIMITE_GB:g} GB of CICFlowMeter memory; triangles extrapolated" if FALLOS == "triangulos" else "")
figura("fig_escalado_cpu", "cpu_nucleos", "CPU (cores)", limite=NUCLEOS_MAQUINA if not C.empty else None,
       texto_limite=f"More cores than the machine has ({NUCLEOS_MAQUINA:g})",
       nota_oom=f"over {LIMITE_GB:g} GB of CICFlowMeter memory; CPU used before failing" if FALLOS == "mixto" else
       f"over {LIMITE_GB:g} GB of CICFlowMeter memory; CPU used until it failed" if FALLOS == "triangulos" else "")

if DETALLE_TRI:                                              # lo que va en los triangulos
    DT = pd.concat(DETALLE_TRI, ignore_index=True)
    DT.round(4).to_csv(os.path.join(SALIDA, "escalado_triangulos.csv"), index=False)
    print("\ntriangulos (ataques que no caben, extrapolados de sus propias medidas):\n" + DT.round(2).to_string(index=False))

if DETALLE_MIXTO:                                            # lo que va en los puntos grises
    DM = pd.concat(DETALLE_MIXTO, ignore_index=True)
    DM.round(4).to_csv(os.path.join(SALIDA, "escalado_mixto.csv"), index=False)
    print("\npuntos grises (medidos + extrapolados de cada ataque que no cabe):\n"
          + DM.round(2).to_string(index=False))

# mitigacion del propuesto frente a la tasa
KP = {m: (Ep[Ep.multiplicador == m].pps_real.min() / 1e3, Ep[Ep.multiplicador == m].pps_real.max() / 1e3)
      for m in MS if (Ep.multiplicador == m).any()}
g = agrega(Ep, "mitigacion_s")
if not g.empty:
    fig, ax = plt.subplots(figsize=TAM_FIG)
    curva(ax, g, 1, COLOR_PROP, "o", None)
    xs = Ep.X.unique()
    if len(xs) == 1:
        ax.axhline(xs[0] / 2, color=TXT2, lw=1, ls=":")
        ax.text(max(MS) * 1.5, xs[0] / 2, "X/2", color=TXT2, fontsize=FUENTE_ANOTA, va="bottom", ha="right")
    eje_x(ax, [f"{m:g}x\n({KP[m][0]:.1f}-{KP[m][1]:.0f})" if m in KP and KP[m][0] < 10 else
               f"{m:g}x\n({KP[m][0]:.0f}-{KP[m][1]:.0f})" if m in KP else f"{m:g}x" for m in MS])
    ax.set_xlabel("Attack rate (x original PCAP rate; real kpkt/s range)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FMT)
    ax.set_ylabel("Mitigation time (s)")
    guarda(fig, "fig_escalado_mitigacion")
lentos = Ep[Ep.mitigacion_s > 2 * Ep.X].sort_values("mitigacion_s", ascending=False)
if len(lentos):
    print(f"\nataques mitigados en mas de 2X ({len(lentos)}):\n"
          + lentos[["multiplicador", "ataque", "pps_real", "mitigacion_s", "cpu_max_nucleos", "packetin"]]
          .round(2).to_string(index=False))
print(f"\ntablas y figuras en {SALIDA}")