#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# paso5_consumo_cfm.py
# v1.3  (2026-12-22)
#
# Paso 5: mide lo que le cuesta a CICFlowMeter V4 procesar cada ataque de los dos
# dias de CIC-DDoS2019: tiempo, memoria y CPU. Usa las mismas franjas que
# describe_ataques.py (descripcion_ataques/ventanas.csv), asi que hay que
# lanzar ese antes. Cada franja se parte en trozos consecutivos de TROZO_S
# segundos (120 s, el tiempo que CICFlowMeter tiene abierto un flujo); cada
# trozo se escribe como un pcap con TODO el trafico de esos segundos (ataque y
# fondo, tal cual), se le pasa CICFlowMeter y se mide: el tiempo de reloj, el
# tiempo de CPU (de Java y todos sus hilos, que usan varios nucleos), la CPU
# en % (tiempo de CPU / tiempo de reloj, media del trozo y pico en 1 s; 100 %
# = un nucleo entero) y la memoria maxima del proceso. Al tiempo se le resta
# lo que tarda en arrancar Java (se mide antes con un pcap de 1 paquete).
# Ritmo = tiempo de proceso / segundos del trozo: mayor que 1 significa que
# CICFlowMeter no da abasto en tiempo real. De la salida de CICFlowMeter cuenta
# los flujos, los paquetes y cuantos son del ataque (atacante <-> victima), y
# saca la memoria por flujo (memoria del trozo menos la del arranque, entre sus
# flujos). Un trozo es "de ataque" si la mayoria de sus paquetes son del
# atacante; el resumen por ataque se da en esos trozos y, aparte, el ritmo de
# la franja entera. Un flujo que cruza de un trozo al siguiente sale partido en
# dos (pocos: los de los ultimos segundos de cada trozo). Apunta cada trozo en
# trozos.csv en cuanto termina y borra su pcap y su CSV: si se corta, al
# relanzarlo sigue donde se quedo. Antes de escribir un trozo comprueba que
# hay sitio en disco (un trozo de NTP o TFTP puede ocupar unos 9 GB). Si se
# para (Ctrl-C o error), mata tambien el CICFlowMeter que estaba corriendo, y
# al arrancar mata cualquier CICFlowMeter que haya quedado de una ejecucion
# anterior (si no, seguiria escribiendo en el CSV del trozo siguiente, que
# saldria con el doble de flujos y mas lento). Los trozos de REPETIR que se
# midieron sin esperar a que se enfrie la CPU se quitan de trozos.csv (se
# guardan en trozos_repetidos.csv) y se vuelven a medir; los que ya se midieron
# esperando no se repiten, asi que si se corta se puede relanzar sin tocar nada. El resumen da tambien los paquetes por segundo de la
# captura y los que procesa CICFlowMeter: ritmo = el primero / el segundo.
# Como el portatil se calienta y baja la frecuencia (el mismo trozo de DNS
# dio 0,65 frio y 1,89 caliente), antes de cada trozo espera a que la CPU baje
# de ENFRIAR_C grados (por defecto, la temperatura al lanzar el script mas 5),
# como mucho ESPERA_MAX_S; si no encuentra sensor de temperatura, descansa
# PAUSA_SIN_SENSOR segundos despues de cada trozo de mas de 30 s. Apunta en trozos.csv la
# temperatura al empezar el trozo y la maxima, la frecuencia media de la CPU
# y lo que espero, para poder ver que no es el calor.
#
# Lee:     PCAP_01_12, PCAP_03_11, descripcion_ataques/ventanas.csv, CICFlowMeter V4
# Escribe: SALIDA/trozos.csv (una fila por trozo), SALIDA/consumo_cfm.csv
#          (una fila por dia y ataque) y SALIDA/consumo_cfm.txt
# Uso:     python3 paso5_consumo_cfm.py   (en tmux, con el portatil enchufado, fresco y sin
#          hacer otra cosa; varias horas los dos dias). Para probar antes con un
#          solo ataque: SOLO = [("03_11", "Syn")]
# =============================================================

import os
import glob
import time
import shutil
import signal
import struct
import subprocess
import numpy as np
import pandas as pd

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
D         = AQUI                                    # carpeta de este script
VENTANAS  = f"{D}/descripcion_ataques/ventanas.csv"
CFM_BIN   = os.environ.get("CFM_BIN", os.path.join(AQUI, "..", "CICFlowMeter", "build", "distributions",
                                              "CICFlowMeter-4.0", "bin"))   # CICFlowMeter V4 compilado (o variable CFM_BIN)
SALIDA    = f"{D}/consumo_cfm"
TMP       = f"{SALIDA}/temporal"          # aqui van los pcap de cada trozo (en un disco con sitio)
ATACANTE  = "172.16.0.5"
VICTIMA   = {"01_12": "192.168.50.1", "03_11": "192.168.50.4"}
TROZO_S   = 120
JAVA_MEM  = "16g"
MAX_S     = 1800                          # si un trozo tarda mas, se corta y se apunta como "cortado"
MARGEN_GB = 10                            # sitio libre que se deja en el disco ademas del trozo
SOLO      = None                          # None = todos; p. ej. [("03_11", "Syn")] para probar
REPETIR   = ([("01_12", "DrDoS_NTP", k) for k in range(4)]      # trozos que se vuelven a medir (dia, ataque,
             + [("01_12", "TFTP", k) for k in range(1, 7)]      # trozo): los pesados, con la maquina fria.
             + [("01_12", "DrDoS_DNS", k) for k in range(5)])   # los ya medidos esperando a que se enfrie no se repiten
ENFRIAR_C = None                            # grados a los que esperar antes de cada trozo; None = al lanzar + 5
ESPERA_MAX_S = 600                          # espera maxima por trozo
PAUSA_SIN_SENSOR = 120                      # si no hay sensor: descanso tras cada trozo de mas de 30 s
# -----------------------------------------------------------------

TROZOS = os.path.join(SALIDA, "trozos.csv")
TICK = os.sysconf("SC_CLK_TCK")
NCPU = os.cpu_count()
_LOG = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def info_pcap(path):
    """(cabecera, endian, nano, linktype, t_primer_paquete) o None si no es pcap clasico."""
    with open(path, "rb") as f:
        g = f.read(24)
        if len(g) < 24:
            return None
        m = g[:4]
        if m in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            end = "<"
        elif m in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            end = ">"
        else:
            return None
        nano = m in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        link = struct.unpack(end + "I", g[20:24])[0] & 0xFFFF
        ph = f.read(16)
        if len(ph) < 16:
            return None
        s, fr, _, _ = struct.unpack(end + "IIII", ph)
    return g, end, nano, link, s + fr / (1e9 if nano else 1e6)


def ficheros(dia):
    """Ficheros pcap del dia ordenados por su primer paquete: (t1, t1 del siguiente, ruta, info)."""
    frag = []
    for p in glob.glob(os.path.join(D, f"PCAP_{dia}", "**", "*"), recursive=True):
        if os.path.isfile(p):
            i = info_pcap(p)
            if i is not None:
                frag.append((i[4], p, i))
    if not frag:
        raise SystemExit(f"ERROR: no hay PCAP en {D}/PCAP_{dia}")
    frag.sort(key=lambda x: x[0])
    formatos = {(i[1], i[2], i[3]) for _, _, i in frag}
    if len(formatos) > 1:
        raise SystemExit(f"ERROR: los pcap del dia {dia} no tienen todos el mismo formato: {formatos}")
    sig = [x[0] for x in frag[1:]] + [float("inf")]
    return [(t1, t2, p, i) for (t1, p, i), t2 in zip(frag, sig)]


def escribe_trozo(frag, a, b, ruta):
    """Escribe en ruta todos los paquetes con a <= t < b. Los ficheros que caen enteros dentro se copian
    tal cual; los de los bordes se leen paquete a paquete. Devuelve los bytes escritos."""
    g, end, nano = frag[0][3][0], frag[0][3][1], frag[0][3][2]
    fmt, div = end + "IIII", (1e9 if nano else 1e6)
    with open(ruta, "wb") as o:
        o.write(g)
        for t1, t2, p, _ in frag:
            if t1 >= b or t2 <= a:
                continue
            with open(p, "rb", buffering=1 << 22) as f:
                f.read(24)
                if t1 >= a and t2 <= b:
                    shutil.copyfileobj(f, o, 1 << 24)
                    continue
                while True:
                    ph = f.read(16)
                    if len(ph) < 16:
                        break
                    s, fr, incl, _ = struct.unpack(fmt, ph)
                    t = s + fr / div
                    if a <= t < b:
                        o.write(ph + f.read(incl))
                    else:
                        f.seek(incl, 1)
    return os.path.getsize(ruta)


def tamano_maximo(frag, a, b):
    """Cota de lo que ocupara el trozo: lo que ocupan los ficheros que lo tocan."""
    return sum(os.path.getsize(p) for t1, t2, p, _ in frag if not (t1 >= b or t2 <= a))


def arbol(raiz):
    """pid raiz y todos sus descendientes (leyendo /proc)."""
    hijos = {}
    for st in glob.glob("/proc/[0-9]*/stat"):
        try:
            s = open(st).read()
            pid = int(s.split()[0])
            ppid = int(s[s.rfind(")") + 2:].split()[1])
            hijos.setdefault(ppid, []).append(pid)
        except (OSError, ValueError, IndexError):
            pass
    out, pend = [], [raiz]
    while pend:
        p = pend.pop()
        out.append(p)
        pend += hijos.get(p, [])
    return out


def mide(pids):
    """(memoria maxima VmHWM en kB, tics de CPU usados) sumando todos los procesos."""
    kb, tics = 0, 0
    for p in pids:
        try:
            s = open(f"/proc/{p}/stat").read()
            c = s[s.rfind(")") + 2:].split()
            tics += int(c[11]) + int(c[12])                   # utime + stime (todos los hilos)
            for l in open(f"/proc/{p}/status"):
                if l.startswith("VmHWM:"):
                    kb += int(l.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            pass
    return kb, tics


def corre_cfm(pcap, salida):
    """Pasa CICFlowMeter a un pcap. Devuelve dict con s (reloj), cpu_s, cpu_pico (% en 1 s), kb y estado."""
    env = dict(os.environ, JAVA_OPTS=f"-Xmx{JAVA_MEM} -Duser.timezone=UTC")
    logf = os.path.join(TMP, "cfm.log")
    t0 = time.perf_counter()
    muestras = [(0.0, 0)]
    temps, frecs = [], []
    with open(logf, "w") as lg:
        p = subprocess.Popen(["./cfm", os.path.abspath(pcap), os.path.abspath(salida)], cwd=CFM_BIN, env=env,
                             stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
        pico, cortado, tics = 0, False, 0
        try:
            while True:
                pid, st, ru = os.wait4(p.pid, os.WNOHANG)
                if pid != 0:
                    break
                kb, tc = mide(arbol(p.pid))
                pico, tics = max(pico, kb), max(tics, tc)
                muestras.append((time.perf_counter() - t0, tics))
                if len(muestras) % 10 == 2:                     # cada ~1 s: temperatura y frecuencia
                    x, f = temperatura(), mhz()
                    if x is not None:
                        temps.append(x)
                    if f is not None:
                        frecs.append(f)
                if time.perf_counter() - t0 > MAX_S:
                    os.killpg(p.pid, signal.SIGKILL)
                    pid, st, ru = os.wait4(p.pid, 0)
                    cortado = True
                    break
                time.sleep(0.1)
        except BaseException:                           # Ctrl-C o error: que no quede CICFlowMeter vivo
            try:
                os.killpg(p.pid, signal.SIGKILL)
                os.wait4(p.pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
            raise
    p.returncode = os.waitstatus_to_exitcode(st)
    seg = time.perf_counter() - t0
    cpu_s = ru.ru_utime + ru.ru_stime                       # Java y lo que haya lanzado, hasta el final
    muestras.append((seg, max(tics, cpu_s * TICK)))
    t = np.array([m[0] for m in muestras])
    c = np.array([m[1] for m in muestras], dtype=float) / TICK
    if seg <= 1:
        cpu_pico = 100 * cpu_s / max(seg, 1e-9)
    else:
        j = np.searchsorted(t, t + 1.0)                     # cada muestra contra la de ~1 s despues
        v = j < len(t)
        cpu_pico = float(np.max(100 * (c[j[v]] - c[v]) / (t[j[v]] - t[v]))) if v.any() else 100 * cpu_s / seg
    pico = max(pico, ru.ru_maxrss)                          # ru_maxrss: el proceso mas grande, en kB
    texto = open(logf, errors="ignore").read()
    if cortado:
        estado = "cortado"
    elif "OutOfMemoryError" in texto:
        estado = "sin memoria"
    elif p.returncode != 0 or not glob.glob(os.path.join(salida, "*_Flow.csv")):
        estado = "error"
        shutil.copy(logf, os.path.join(SALIDA, f"error_{os.path.basename(pcap)}.log"))
    else:
        estado = "ok"
    return {"s": seg, "cpu_s": cpu_s, "cpu_pico": cpu_pico, "kb": pico, "estado": estado,
            "temp_max": max(temps) if temps else np.nan, "mhz": float(np.mean(frecs)) if frecs else np.nan}


def temperatura():
    """Temperatura de la CPU en grados (la maxima de sus sensores) o None si no hay sensor."""
    vals = []
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            nom = open(os.path.join(h, "name")).read().strip()
        except OSError:
            continue
        if nom in ("coretemp", "k10temp", "zenpower", "cpu_thermal"):
            for f in glob.glob(os.path.join(h, "temp*_input")):
                try:
                    vals.append(int(open(f).read()) / 1000)
                except (OSError, ValueError):
                    pass
    if not vals:
        for z in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                if open(os.path.join(z, "type")).read().strip() in ("x86_pkg_temp", "cpu-thermal", "TCPU"):
                    vals.append(int(open(os.path.join(z, "temp")).read()) / 1000)
            except (OSError, ValueError):
                pass
    return max(vals) if vals else None


def mhz():
    """Frecuencia media de los nucleos en MHz (de /proc/cpuinfo) o None."""
    try:
        v = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
        return sum(v) / len(v) if v else None
    except (OSError, ValueError):
        return None


def enfria(umbral):
    """Espera a que la CPU baje de umbral grados (como mucho ESPERA_MAX_S). Devuelve (segundos, grados al salir)."""
    t0 = time.time()
    tc = temperatura()
    while tc is not None and tc > umbral and time.time() - t0 < ESPERA_MAX_S:
        time.sleep(5)
        tc = temperatura()
    return time.time() - t0, tc


def mata_huerfanos():
    """Mata los procesos que tengan la carpeta temporal en su linea de comandos (CICFlowMeter de antes)."""
    tmp = os.path.abspath(TMP)
    muertos = []
    for c in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            pid = int(c.split("/")[2])
            if pid == os.getpid():
                continue
            if tmp in open(c, "rb").read().replace(b"\0", b" ").decode(errors="ignore"):
                os.kill(pid, signal.SIGKILL)
                muertos.append(pid)
        except (OSError, ValueError):
            pass
    return muertos


def lee_flujos(salida, dia):
    """(flujos, paquetes, flujos del ataque, paquetes del ataque) de la salida de CICFlowMeter."""
    A, V = ATACANTE, VICTIMA[dia]
    nf = npk = na = npa = 0
    for f in glob.glob(os.path.join(salida, "*_Flow.csv")):
        for ch in pd.read_csv(f, usecols=lambda c: c.strip().lower() in
                              ("src ip", "dst ip", "total fwd packet", "total bwd packets"),
                              dtype=str, chunksize=2_000_000, low_memory=False):
            ch.columns = [c.strip().lower() for c in ch.columns]
            pk = (pd.to_numeric(ch["total fwd packet"], errors="coerce").fillna(0)
                  + pd.to_numeric(ch["total bwd packets"], errors="coerce").fillna(0))
            s, d = ch["src ip"].str.strip(), ch["dst ip"].str.strip()
            at = ((s == A) & (d == V)) | ((s == V) & (d == A))
            nf += len(ch)
            npk += int(pk.sum())
            na += int(at.sum())
            npa += int(pk[at].sum())
    return nf, npk, na, npa


def arranque(frag):
    """Coste de arrancar CICFlowMeter: mediana de 3 pasadas con un pcap de 1 paquete."""
    p1 = os.path.join(TMP, "arranque.pcap")
    g, end = frag[0][3][0], frag[0][3][1]
    with open(frag[0][2], "rb") as f, open(p1, "wb") as o:
        f.read(24)
        ph = f.read(16)
        o.write(g + ph + f.read(struct.unpack(end + "IIII", ph)[2]))
    sal = os.path.join(TMP, "cfm_salida")
    r = []
    for _ in range(3):
        shutil.rmtree(sal, ignore_errors=True)
        os.makedirs(sal)
        r.append(corre_cfm(p1, sal))
    shutil.rmtree(sal, ignore_errors=True)
    os.remove(p1)
    if any(x["estado"] != "ok" for x in r):
        raise SystemExit(f"ERROR: CICFlowMeter no arranca bien (mira {TMP}/cfm.log)")
    return {k: float(np.median([x[k] for x in r])) for k in ("s", "cpu_s", "kb")}


def resumen(r, arr):
    """Una fila por ataque. Tiempo, memoria y CPU se dan en sus trozos de ataque (si no tiene, en todos);
    ritmo_franja es el de la franja entera, con el trafico de fondo de antes y despues del ataque."""
    ok = r[r["estado"] == "ok"]
    filas = []
    for (dia, ata), x in r.groupby(["dia", "ataque"], sort=False):
        o = ok[(ok["dia"] == dia) & (ok["ataque"] == ata)]
        at = o[o["paq_ataque"] > 0.5 * o["paquetes"]]
        mal = x[x["estado"] != "ok"]
        tipo = ", ".join(f"{n} {e}" for e, n in mal["estado"].value_counts().items())
        if len(o) == 0 or (len(at) == 0 and len(mal)):        # sin trozos de ataque que hayan salido bien
            filas.append({"dia": dia, "ataque": ata, "franja_s": int(x["dur_s"].sum()), "trozos": len(x),
                          "fallos": len(mal), "tipo_fallos": tipo})
            continue
        q = at if len(at) else o
        big = q.loc[q["flujos"].idxmax()]
        llenos = q[q["dur_s"] >= TROZO_S / 2]                  # el ultimo trozo corto da ritmos con mucho ruido
        filas.append({
            "dia": dia, "ataque": ata, "franja_s": int(x["dur_s"].sum()), "trozos": len(x),
            "trozos_ataque": len(at), "s_ataque": int(q["dur_s"].sum()), "GB": round(q["MB"].sum() / 1e3, 2),
            "paquetes": int(q["paquetes"].sum()), "flujos": int(q["flujos"].sum()),
            "flujos_ataque": int(q["flujos_ataque"].sum()),
            "t_proceso_s": round(q["t_neto_s"].sum(), 1),
            "paq_s_captura": round(q["paquetes"].sum() / q["dur_s"].sum()),
            "paq_s_proceso": round(q["paquetes"].sum() / max(q["t_neto_s"].sum(), 1e-9)),
            "ritmo": round(q["t_neto_s"].sum() / q["dur_s"].sum(), 3),
            "ritmo_max_trozo": round((llenos if len(llenos) else q)["ritmo"].max(), 3),
            "ritmo_franja": round(o["t_neto_s"].sum() / o["dur_s"].sum(), 3),
            "RAM_max_GB": round(q["RAM_GB"].max(), 2),
            "flujos_max_trozo": int(big["flujos"]),
            "KB_por_flujo": round(max(big["RAM_GB"] * 1e6 - arr["kb"], 0) / big["flujos"], 1) if big["flujos"] else np.nan,
            "CPU_media_%": round(100 * q["cpu_s"].sum() / q["t_s"].sum()),
            "CPU_pico_%": round(q["CPU_pico_%"].max()),
            "CPU_maquina_%": round(100 * q["cpu_s"].sum() / q["t_s"].sum() / NCPU, 1),
            "fallos": len(mal), "tipo_fallos": tipo,
        })
    r = pd.DataFrame(filas)
    for c in ("franja_s", "trozos", "trozos_ataque", "s_ataque", "paquetes", "flujos", "flujos_ataque",
              "paq_s_captura", "paq_s_proceso",
              "flujos_max_trozo", "CPU_media_%", "CPU_pico_%", "fallos"):
        if c in r:
            r[c] = r[c].astype("Int64")
    return r


def main():
    global _LOG
    if not os.path.exists(os.path.join(CFM_BIN, "cfm")):
        raise SystemExit(f"ERROR: no encuentro cfm en {CFM_BIN}")
    if not os.path.exists(VENTANAS):
        raise SystemExit(f"ERROR: no encuentro {VENTANAS}: lanza antes describe_ataques.py")
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "consumo_cfm.txt"), "a", encoding="utf-8")
    log(f"\npaso5_consumo_cfm.py v1.3  ({time.strftime('%Y-%m-%d %H:%M')})")
    log(f"TROZO_S={TROZO_S}  JAVA_MEM={JAVA_MEM}  MAX_S={MAX_S}  nucleos={NCPU}  SOLO={SOLO}  REPETIR={REPETIR}")
    muertos = mata_huerfanos()
    if muertos:
        log(f"!! Habia {len(muertos)} procesos de una ejecucion anterior todavia vivos (pids {muertos}): matados")
        time.sleep(1)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)

    ven = pd.read_csv(VENTANAS, dtype={"dia": str})
    if SOLO:
        ven = ven[[(d, a) in SOLO for d, a in zip(ven["dia"], ven["ataque"])]]
        if ven.empty:
            raise SystemExit(f"ERROR: ningun ataque de SOLO={SOLO} esta en {VENTANAS}")
    hechos = set()
    if os.path.exists(TROZOS) and REPETIR:
        h = pd.read_csv(TROZOS, dtype={"dia": str})
        frio = h["espera_s"].notna() if "espera_s" in h else pd.Series(False, index=h.index)   # medido esperando a que se enfrie
        rep = [(d, a, k) in set(REPETIR) and not f
               for d, a, k, f in zip(h["dia"], h["ataque"], h["trozo"], frio)]
        if any(rep):
            fr = os.path.join(SALIDA, "trozos_repetidos.csv")
            h[rep].assign(quitado=time.strftime("%Y-%m-%d %H:%M")).to_csv(
                fr, mode="a", index=False, header=not os.path.exists(fr))
            h[[not x for x in rep]].to_csv(TROZOS, index=False)
            log(f"Se vuelven a medir {sum(rep)} trozos de REPETIR (los de antes, en trozos_repetidos.csv)")
    if os.path.exists(TROZOS):
        h = pd.read_csv(TROZOS, dtype={"dia": str})
        hechos = set(zip(h["dia"], h["ataque"], h["trozo"]))
        log(f"{len(hechos)} trozos ya medidos en una ejecucion anterior: se saltan")
    pend = []
    for v in ven.itertuples():
        n = int(np.ceil((v.t_fin_utc - v.t_ini_utc) / TROZO_S))
        for k in range(n):
            a = v.t_ini_utc + k * TROZO_S
            if (v.dia, v.ataque, k) not in hechos:
                pend.append((v.dia, v.ataque, k, a, min(a + TROZO_S, v.t_fin_utc)))
    log(f"{len(pend)} trozos de {TROZO_S} s por medir ({len(ven)} ataques)")

    frags, arr = {}, None
    sal = os.path.join(TMP, "cfm_salida")
    t0c = temperatura()
    umbral = ENFRIAR_C if ENFRIAR_C is not None else (t0c + 5 if t0c is not None else None)
    if t0c is None:
        log(f"!! No encuentro sensor de temperatura de la CPU: descanso de {PAUSA_SIN_SENSOR} s tras cada trozo pesado")
    else:
        log(f"Temperatura de la CPU al lanzar: {t0c:.0f} C; antes de cada trozo se espera a bajar de {umbral:.0f} C "
            f"(como mucho {ESPERA_MAX_S} s). Lanzalo con el portatil en reposo.")
    t_ini, ultimo_s = time.time(), 0.0
    for n, (dia, ata, k, a, b) in enumerate(pend, 1):
        if dia not in frags:
            frags[dia] = ficheros(dia)
        frag = frags[dia]
        if arr is None:
            arr = arranque(frag)
            log(f"Arranque de CICFlowMeter (1 paquete, mediana de 3): {arr['s']:.2f} s, "
                f"{arr['cpu_s']:.2f} s de CPU, {arr['kb'] / 1e6:.2f} GB  (se resta a cada trozo)\n")
        need = tamano_maximo(frag, a, b) + MARGEN_GB * 1e9
        libre = shutil.disk_usage(TMP).free
        if libre < need:
            raise SystemExit(f"ERROR: el trozo {k} de {ata} ({dia}) puede ocupar {need / 1e9 - MARGEN_GB:.0f} GB y "
                             f"solo hay {libre / 1e9:.0f} GB libres en {TMP} (dejando {MARGEN_GB} GB). Libera "
                             f"sitio o cambia TMP y relanza: sigue donde se quedo.")
        pcap = os.path.join(TMP, f"{dia}_{ata}_{k:04d}.pcap")
        t = time.time()
        by = escribe_trozo(frag, a, b, pcap)
        t_esc = time.time() - t
        shutil.rmtree(sal, ignore_errors=True)
        os.makedirs(sal)
        if umbral is not None:
            espera, t_antes = enfria(umbral)
        else:                                                 # sin sensor: descanso fijo tras un trozo pesado
            espera, t_antes = (PAUSA_SIN_SENSOR if ultimo_s > 30 else 0.0), None
            time.sleep(espera)
        m = corre_cfm(pcap, sal)
        ultimo_s = m["s"]
        nf, npk, na, npa = lee_flujos(sal, dia) if m["estado"] == "ok" else (-1, -1, -1, -1)
        os.remove(pcap)
        shutil.rmtree(sal, ignore_errors=True)
        dur = b - a
        neto = max(m["s"] - arr["s"], 0)
        fila = {"dia": dia, "ataque": ata, "trozo": k,
                "inicio_utc": pd.Timestamp(a, unit="s").strftime("%H:%M:%S"), "dur_s": dur,
                "MB": round(by / 1e6, 1), "paquetes": npk, "flujos": nf, "paq_ataque": npa, "flujos_ataque": na,
                "t_s": round(m["s"], 2), "t_neto_s": round(neto, 2), "ritmo": round(neto / dur, 3),
                "cpu_s": round(m["cpu_s"], 2), "CPU_media_%": round(100 * m["cpu_s"] / m["s"]),
                "CPU_pico_%": round(m["cpu_pico"]), "RAM_GB": round(m["kb"] / 1e6, 2),
                "estado": m["estado"], "t_escribir_s": round(t_esc, 1),
                "espera_s": round(espera), "temp_inicio_C": round(t_antes) if t_antes is not None else np.nan,
                "temp_max_C": round(m["temp_max"]) if m["temp_max"] == m["temp_max"] else np.nan,
                "MHz_media": round(m["mhz"]) if m["mhz"] == m["mhz"] else np.nan}
        nueva = pd.DataFrame([fila])
        if os.path.exists(TROZOS):                                # si faltan columnas (trozos sin espera_s), reescribe
            vieja = pd.read_csv(TROZOS, dtype={"dia": str})
            if list(vieja.columns) != list(nueva.columns):
                pd.concat([vieja, nueva], ignore_index=True).to_csv(TROZOS, index=False)
            else:
                nueva.to_csv(TROZOS, mode="a", index=False, header=False)
        else:
            nueva.to_csv(TROZOS, index=False)
        quedan = (time.time() - t_ini) / n * (len(pend) - n)
        calor = ""
        if t_antes is not None:
            calor = f"  [{espera:.0f} s enfriando; {t_antes:.0f} C al empezar, {m['temp_max']:.0f} C max"
            calor += f" (!! no bajo de {umbral:.0f} C)" if t_antes > umbral else ""
            calor += f", {m['mhz']:.0f} MHz]" if m["mhz"] == m["mhz"] else "]"
        log(f"  {n}/{len(pend)} {dia} {ata} trozo {k} ({fila['inicio_utc']} UTC): {by / 1e9:.2f} GB, "
            f"{nf:,} flujos ({na:,} de ataque), {m['s']:.1f} s, ritmo {fila['ritmo']:.2f}, "
            f"CPU {fila['CPU_media_%']}% (pico {fila['CPU_pico_%']}%), {fila['RAM_GB']:.1f} GB [{m['estado']}]"
            f"{calor}  quedan ~{quedan / 60:.0f} min")

    r = pd.read_csv(TROZOS, dtype={"dia": str})
    todas = pd.read_csv(VENTANAS, dtype={"dia": str})                 # los repetidos van al final del fichero:
    orden = {da: i for i, da in enumerate(zip(todas["dia"], todas["ataque"]))}   # se ordena como las franjas
    r["_o"] = [orden.get(da, len(orden)) for da in zip(r["dia"], r["ataque"])]
    r = r.sort_values(["_o", "trozo"], kind="stable").drop(columns="_o").reset_index(drop=True)
    r.to_csv(TROZOS, index=False)
    if SOLO:
        r = r[[(d, a) in SOLO for d, a in zip(r["dia"], r["ataque"])]]
    if arr is None:                                           # todo estaba hecho: hace falta el arranque
        dia0 = r["dia"].iloc[0]
        arr = arranque(ficheros(dia0))
    s = resumen(r, arr)
    s.to_csv(os.path.join(SALIDA, "consumo_cfm.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        log("\n---- Tiempo en los trozos de ataque (ritmo = tiempo de proceso / segundos de captura; "
            "> 1 = no da abasto) ----")
        log(s[["dia", "ataque", "franja_s", "trozos", "trozos_ataque", "s_ataque", "GB", "paquetes", "flujos",
               "flujos_ataque", "t_proceso_s", "paq_s_captura", "paq_s_proceso", "ritmo", "ritmo_max_trozo",
               "ritmo_franja",
               "fallos", "tipo_fallos"]].to_string(index=False))
        log(f"\n---- Memoria y CPU en los trozos de ataque (100 % = un nucleo entero; CPU_maquina_% = sobre "
            f"los {NCPU} nucleos) ----")
        log(s[["dia", "ataque", "RAM_max_GB", "flujos_max_trozo", "KB_por_flujo", "CPU_media_%", "CPU_pico_%",
               "CPU_maquina_%"]].to_string(index=False))
    log(f"\n(paq_s_captura = paquetes por segundo que trae la captura; paq_s_proceso = los que procesa CICFlowMeter; "
        f"ritmo = el primero / el segundo. Trozo de ataque = la mayoria de sus paquetes son del atacante; si tiene trozos que fallan, las "
        f"medidas son de los que salieron bien (mira trozos.csv). Tiempos y ritmos sin el arranque de "
        f"Java ({arr['s']:.2f} s); la CPU es tiempo de CPU / tiempo de reloj, con arranque. La memoria es lo que "
        f"coge Java con -Xmx{JAVA_MEM}: con menos puede apanarse con menos. KB_por_flujo = (memoria del trozo con "
        f"mas flujos - {arr['kb'] / 1e6:.2f} GB del arranque) / sus flujos.)")
    log(f"\n[+] Resultados en {SALIDA}/ (trozos.csv, consumo_cfm.csv, consumo_cfm.txt)")
    shutil.rmtree(TMP, ignore_errors=True)
    _LOG.close()


if __name__ == "__main__":
    main()