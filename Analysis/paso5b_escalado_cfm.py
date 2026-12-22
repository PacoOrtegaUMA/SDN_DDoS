#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# paso5b_escalado_cfm.py
# v1.2  (2026-12-22)
#
# Paso 5b: como sube lo que gasta CICFlowMeter V4 cuando el ataque va mas rapido,
# para compararlo con el metodo propuesto a las mismas tasas (grafica_escalado.py).
# NO toca paso5_consumo_cfm.py ni sus resultados: usa sus funciones (escribir el
# pcap, pasar CICFlowMeter, medir tiempo, CPU y memoria, esperar a que se enfrie la
# CPU, leer los flujos) importandolo, y escribe en su propia carpeta (SALIDA).
#
# Para cada ataque de ATAQUES (dia DIA) y cada multiplicador m de MULTIPLICADORES:
# se cogen los TROZO_S*m segundos del ataque desde el principio de su franja
# (descripcion_ataques/ventanas.csv, paso 1) con TODO el trafico, como paso5, y se
# comprimen sus tiempos en TROZO_S segundos (120 s, lo que CICFlowMeter tiene
# abierto un flujo). Asi un trozo a x4 tiene 4 veces los paquetes y los flujos
# DISTINTOS de x1 en el mismo tiempo, como un ataque 4 veces mas rapido (m < 1:
# menos ataque estirado a 120 s). Se le pasa CICFlowMeter con -Xmx JAVA_MEM (como
# paso5) y se mide lo mismo que en paso5. Si se queda sin memoria (OutOfMemoryError)
# o tarda mas de MAX_S (Java atascado liberando memoria al llegar al limite), es un
# fallo de memoria y no hay valor. Con SALTA_SI_FALLA, si un ataque ya falla a un m,
# los m mayores no se lanzan y se apuntan como fallo. Con QUITA_DUPLICADOS se quitan
# los duplicados de captura con el mismo criterio que pasoB1_dataset_openflow.py y
# prepara_pcaps.py (misma longitud IP, identificador IP, direcciones y 40 primeros
# bytes de transporte, a menos de DUP_S; columna duplicados_quitados): asi
# CICFlowMeter procesa el mismo trafico que llega al controlador en la emulacion (la
# mitad de los paquetes de la captura). Si en SALIDA hay un escalado_cfm.csv medido
# con duplicados, el script se para.
#
# Cada medida se apunta en escalado_cfm.csv en cuanto termina: si se corta, al
# relanzarlo sigue donde se quedo.
#
# Lee:     paso5_consumo_cfm.py (en esta misma carpeta), PCAP_<DIA>,
#          descripcion_ataques/ventanas.csv, CICFlowMeter V4
# Escribe: SALIDA/escalado_cfm.csv (una fila por ataque y m) y SALIDA/escalado_cfm.txt
# Uso:     python3 paso5b_escalado_cfm.py   (en tmux, con el portatil enchufado, fresco y sin
#          hacer otra cosa; una o dos horas)
# =============================================================

import os
import sys
import time
import shutil
import struct
from collections import deque
from fractions import Fraction
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paso5_consumo_cfm as p5                   # sus funciones, sin cambiar nada de paso5

# ------------------------- CONFIGURACION -------------------------
DIA       = "03_11"                              # el dia de los PCAP de la emulacion
ATAQUES   = ["NetBIOS", "LDAP", "MSSQL", "UDP", "Syn"]   # los de la emulacion
MULTIPLICADORES = [0.25, 0.5, 1, 2, 4]           # los mismos que bateria.sh
TROZO_S   = 120
JAVA_MEM  = "16g"                                # limite de memoria de Java: si no cabe, fallo
MAX_S     = 900                                  # si tarda mas, Java esta atascado en el limite: fallo
SALTA_SI_FALLA = True                            # si falla a un m, no se lanzan los m mayores de ese ataque
SALIDA    = f"{p5.D}/consumo_cfm_escalado"
TMP       = f"{SALIDA}/temporal"
MARGEN_GB = 10                                   # sitio libre que se deja en el disco ademas del trozo
QUITA_DUPLICADOS = True                          # quita los duplicados de captura (como pasoB1 y prepara_pcaps)
DUP_S     = 0.001                                # duplicado: mismo paquete a menos de esto (s)
# -----------------------------------------------------------------

RES = os.path.join(SALIDA, "escalado_cfm.csv")
p5.TMP, p5.SALIDA, p5.JAVA_MEM, p5.MAX_S = TMP, SALIDA, JAVA_MEM, MAX_S    # lo que usan sus funciones
_LOG = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def firma(d, link):
    """Lo que identifica un duplicado de captura (longitud IP, IP ID, IPs y 40 bytes de transporte, sin MAC
    ni TTL), como en pasoB1; None si no es IPv4 (esos paquetes se dejan)."""
    if link == 1:
        off, et = 14, d[12:14]
        while et == b"\x81\x00" and len(d) >= off + 4:
            et, off = d[off + 2:off + 4], off + 4
        if et != b"\x08\x00":
            return None
    elif link == 113:
        if d[14:16] != b"\x08\x00":
            return None
        off = 16
    else:
        off = 0
    if len(d) < off + 20 or (d[off] >> 4) != 4:
        return None
    ihl = (d[off] & 0x0F) * 4
    return d[off + 2:off + 6] + d[off + 12:off + 20] + d[off + ihl:off + ihl + 40]


def escribe_comprimido(frag, a, m, ruta):
    """Escribe en ruta los paquetes de [a, a + TROZO_S*m) con sus tiempos comprimidos a [a, a + TROZO_S),
    sin los duplicados de captura si QUITA_DUPLICADOS. Devuelve (bytes, paquetes, duplicados quitados)."""
    g, end, nano, link = frag[0][3][0], frag[0][3][1], frag[0][3][2], frag[0][3][3]
    fmt, div = end + "IIII", (10 ** 9 if nano else 10 ** 6)
    f_m = Fraction(m).limit_denominator(1000)
    b = a + TROZO_S * float(f_m)
    A, B = int(round(a * div)), int(round(b * div))
    W = int(round(DUP_S * div))                                # ventana de duplicados, en unidades del pcap
    vistos, cola, ndup = {}, deque(), 0                        # firma -> instante; se mantiene entre ficheros
    n = 0
    with open(ruta, "wb") as o:
        o.write(g)
        for t1, t2, p, _ in frag:
            if t1 >= b or t2 <= a:
                continue
            with open(p, "rb", buffering=1 << 22) as f:
                f.read(24)
                while True:
                    ph = f.read(16)
                    if len(ph) < 16:
                        break
                    s, fr, incl, orig = struct.unpack(fmt, ph)
                    T = s * div + fr
                    if A <= T < B:
                        d = f.read(incl)
                        if QUITA_DUPLICADOS:
                            k = firma(d, link)
                            if k is not None:
                                while cola and T - cola[0][0] > W:
                                    t_, k_ = cola.popleft()
                                    if vistos.get(k_) == t_:
                                        del vistos[k_]
                                if k in vistos:
                                    ndup += 1
                                    continue
                                vistos[k] = T
                                cola.append((T, k))
                        Tn = A + (T - A) * f_m.denominator // f_m.numerator
                        o.write(struct.pack(fmt, Tn // div, Tn % div, incl, orig) + d)
                        n += 1
                    else:
                        f.seek(incl, 1)
    return os.path.getsize(ruta), n, ndup


COLUMNAS = ["dia", "ataque", "multiplicador", "inicio_utc", "s_originales", "dur_s", "MB", "paquetes_trozo", "paq_s",
            "flujos", "flujos_ataque", "paquetes", "paq_ataque", "t_s", "t_neto_s", "ritmo", "cpu_s", "CPU_media_%",
            "CPU_pico_%", "RAM_GB", "RAM_GB_al_parar", "estado", "t_escribir_s", "espera_s", "temp_inicio_C",
            "temp_max_C", "MHz_media", "duplicados_quitados"]


def apunta(fila):
    """Anade una fila a RES, siempre con las mismas columnas y en el mismo orden."""
    pd.DataFrame([fila]).reindex(columns=COLUMNAS).to_csv(RES, mode="a", index=False, header=not os.path.exists(RES))


def main():
    global _LOG
    if not os.path.exists(os.path.join(p5.CFM_BIN, "cfm")):
        raise SystemExit(f"ERROR: no encuentro cfm en {p5.CFM_BIN}")
    if not os.path.exists(p5.VENTANAS):
        raise SystemExit(f"ERROR: no encuentro {p5.VENTANAS}: lanza antes el paso 1 (describe_ataques.py)")
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "escalado_cfm.txt"), "a", encoding="utf-8")
    log(f"\npaso5b_escalado_cfm.py v1.2  ({time.strftime('%Y-%m-%d %H:%M')})")
    log(f"DIA={DIA}  ATAQUES={ATAQUES}  MULTIPLICADORES={MULTIPLICADORES}  TROZO_S={TROZO_S}  "
        f"JAVA_MEM={JAVA_MEM}  MAX_S={MAX_S}  SALTA_SI_FALLA={SALTA_SI_FALLA}  "
        f"QUITA_DUPLICADOS={QUITA_DUPLICADOS}  DUP_S={DUP_S}")
    muertos = p5.mata_huerfanos()
    if muertos:
        log(f"!! Habia {len(muertos)} procesos de una ejecucion anterior todavia vivos (pids {muertos}): matados")
        time.sleep(1)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)

    ven = pd.read_csv(p5.VENTANAS, dtype={"dia": str})
    ven = ven[ven["dia"] == DIA].set_index("ataque")
    falta = [x for x in ATAQUES if x not in ven.index]
    if falta:
        raise SystemExit(f"ERROR: {p5.VENTANAS} no tiene {falta} del dia {DIA}")
    for x in ATAQUES:
        dur = ven.loc[x, "t_fin_utc"] - ven.loc[x, "t_ini_utc"]
        if dur < TROZO_S * max(MULTIPLICADORES):
            log(f"!! {x}: su franja dura {dur:.0f} s y a x{max(MULTIPLICADORES):g} hacen falta "
                f"{TROZO_S * max(MULTIPLICADORES):.0f} s: ese trozo lleva solo lo que hay")

    hechos = pd.read_csv(RES, dtype={"dia": str}) if os.path.exists(RES) else pd.DataFrame()
    if len(hechos) and QUITA_DUPLICADOS and "duplicados_quitados" not in hechos.columns:
        raise SystemExit(f"ERROR: {RES} se midio con duplicados de captura: muevelo a otra carpeta y relanza")
    hecho = set(zip(hechos["ataque"], hechos["multiplicador"])) if len(hechos) else set()
    pend = [(x, m) for m in sorted(MULTIPLICADORES) for x in ATAQUES if (x, float(m)) not in hecho]
    log(f"{len(hecho)} medidas ya hechas en una ejecucion anterior: se saltan; quedan {len(pend)}")

    frag = p5.ficheros(DIA)
    arr = p5.arranque(frag)
    log(f"Arranque de CICFlowMeter (1 paquete, mediana de 3): {arr['s']:.2f} s, {arr['cpu_s']:.2f} s de CPU, "
        f"{arr['kb'] / 1e6:.2f} GB  (se resta al tiempo de cada trozo)")
    t0c = p5.temperatura()
    umbral = t0c + 5 if t0c is not None else None
    if umbral is not None:
        log(f"Temperatura de la CPU al lanzar: {t0c:.0f} C; antes de cada trozo se espera a bajar de {umbral:.0f} C")
    sal = os.path.join(TMP, "cfm_salida")
    t_ini = time.time()
    for n, (ata, m) in enumerate(pend, 1):
        a = float(ven.loc[ata, "t_ini_utc"])
        base = {"dia": DIA, "ataque": ata, "multiplicador": float(m),
                "inicio_utc": pd.Timestamp(a, unit="s").strftime("%H:%M:%S"), "s_originales": TROZO_S * m,
                "dur_s": TROZO_S}
        if SALTA_SI_FALLA and os.path.exists(RES):
            r = pd.read_csv(RES, dtype={"dia": str})
            mal = r[(r.ataque == ata) & (r.multiplicador < m) & (r.estado != "ok")]
            if len(mal):
                m0 = mal.multiplicador.min()
                apunta({**base, "RAM_GB": np.nan, "estado": f"sin memoria (no lanzado: ya falla a x{m0:g})"})
                log(f"  {n}/{len(pend)} {ata} x{m:g}: no se lanza, ya falla a x{m0:g}")
                continue
        need = p5.tamano_maximo(frag, a, a + TROZO_S * m) + MARGEN_GB * 1e9
        libre = shutil.disk_usage(TMP).free
        if libre < need:
            raise SystemExit(f"ERROR: el trozo de {ata} x{m:g} puede ocupar {need / 1e9 - MARGEN_GB:.0f} GB y solo hay "
                             f"{libre / 1e9:.0f} GB libres en {TMP} (dejando {MARGEN_GB} GB). Libera sitio y relanza: "
                             f"sigue donde se quedo.")
        pcap = os.path.join(TMP, f"{DIA}_{ata}_x{m:g}.pcap")
        t = time.time()
        by, npk_trozo, ndup = escribe_comprimido(frag, a, m, pcap)
        t_esc = time.time() - t
        shutil.rmtree(sal, ignore_errors=True)
        os.makedirs(sal)
        espera, t_antes = p5.enfria(umbral) if umbral is not None else (0.0, None)
        res = p5.corre_cfm(pcap, sal)
        ok = res["estado"] == "ok"
        if res["estado"] == "cortado":
            res["estado"] = f"sin memoria (mas de {MAX_S} s)"
        nf, npk, na, npa = p5.lee_flujos(sal, DIA) if ok else (np.nan,) * 4
        os.remove(pcap)
        shutil.rmtree(sal, ignore_errors=True)
        neto = max(res["s"] - arr["s"], 0)
        fila = {**base, "MB": round(by / 1e6, 1), "paquetes_trozo": npk_trozo, "paq_s": round(npk_trozo / TROZO_S),
                "flujos": nf, "flujos_ataque": na, "paquetes": npk, "paq_ataque": npa,
                "t_s": round(res["s"], 2), "t_neto_s": round(neto, 2), "ritmo": round(neto / TROZO_S, 3),
                "cpu_s": round(res["cpu_s"], 2), "CPU_media_%": round(100 * res["cpu_s"] / res["s"]),
                "CPU_pico_%": round(res["cpu_pico"]),
                "RAM_GB": round(res["kb"] / 1e6, 2) if ok else np.nan,
                "RAM_GB_al_parar": round(res["kb"] / 1e6, 2),
                "estado": res["estado"], "t_escribir_s": round(t_esc, 1), "espera_s": round(espera),
                "temp_inicio_C": round(t_antes) if t_antes is not None else np.nan,
                "temp_max_C": round(res["temp_max"]) if res["temp_max"] == res["temp_max"] else np.nan,
                "MHz_media": round(res["mhz"]) if res["mhz"] == res["mhz"] else np.nan,
                "duplicados_quitados": ndup}
        apunta(fila)
        quedan = (time.time() - t_ini) / n * (len(pend) - n)
        log(f"  {n}/{len(pend)} {ata} x{m:g}: {npk_trozo:,} paquetes en {TROZO_S} s ({fila['paq_s']:,} paq/s), "
            f"{by / 1e9:.2f} GB ({ndup:,} duplicados quitados); {res['s']:.1f} s, ritmo {fila['ritmo']:.2f}, CPU {fila['CPU_media_%']}%, "
            f"{fila['RAM_GB_al_parar']:.1f} GB [{res['estado']}]"
            + (f", {nf:,} flujos" if ok else "") + f"  [{espera:.0f} s enfriando]  quedan ~{quedan / 60:.0f} min")

    r = pd.read_csv(RES, dtype={"dia": str})
    r = r.sort_values(["multiplicador", "ataque"], key=lambda c: c.map({x: i for i, x in enumerate(ATAQUES)})
                      if c.name == "ataque" else c).reset_index(drop=True)
    r.to_csv(RES, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log("\n" + r[["ataque", "multiplicador", "paq_s", "flujos", "ritmo", "CPU_media_%", "RAM_GB", "estado"]]
            .to_string(index=False))
    log(f"\n[+] Resultados en {RES}")
    shutil.rmtree(TMP, ignore_errors=True)
    _LOG.close()


if __name__ == "__main__":
    main()
