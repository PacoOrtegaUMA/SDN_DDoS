#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# paso2_crea_dataset.py
# v1.4  (2026-12-22)
#
# Paso 2: crea un conjunto de datos del baseline a partir de un dia de
# CIC-DDoS2019, el de entrenamiento con el dia 2 (01-12) o el de test con el
# dia 1 (03-11), segun DIA. Los ataques se etiquetan por franja (paso 1,
# describe_ataques.py) y no con las etiquetas oficiales, porque en el dia 2 las filas oficiales de NetBIOS,
# SNMP, UDP y UDP-lag caen en la rafaga del ataque anterior y los CSV solo
# cubren segundos de varios ataques. Ataques: cada flujo entre el atacante y
# la victima de ese dia (5-tupla en los dos sentidos, cerrado a los 120 s,
# como en CICFlowMeter) que empieza dentro de la franja de un ataque y es del
# protocolo principal de ese ataque (el que lleva mas paquetes del atacante en
# la franja: UDP en todos menos en Syn, que es TCP) lleva la etiqueta de ese
# ataque, menos los de SSH (TCP/22), que es la sesion de control del atacante
# todo el dia; asi se quita el trafico de fondo del atacante (SSH, ping y
# escaneos) que cae dentro de las franjas. Se elige al azar una parte de
# ellos para tener unos N*MARGEN por clase, repartidos por igual entre sus
# etiquetas (cada flujo
# nuevo entra con probabilidad cuota/flujos de la franja, con los flujos que
# conto describe_ataques.py). Las franjas sin trafico de ataque (SIN_ATAQUE)
# no se usan. Benignos: todas las filas BENIGN oficiales, menos las que son
# entre el atacante y la victima. En una sola pasada por los PCAP busca los
# benignos por su 5-tupla y su hora, elige los flujos de ataque y guarda los
# paquetes de cada flujo durante sus 120 s; pasa CICFlowMeter V4 a ese pcap y
# a cada flujo de V4 le pone la etiqueta del flujo elegido que empieza a la
# vez (por Flow ID y hora de inicio). Luego equilibra: en
# multiclase, el mismo numero de flujos en cada clase; en binario, todos los
# benignos (hasta N) y el mismo numero de ataques repartidos entre clases y
# etiquetas. En el train rellena los valores no finitos (+Inf -> maximo
# finito de la columna, -Inf -> minimo, NaN -> 0); el test se deja tal cual,
# porque la evaluacion lo rellena con los limites del train. Escribe los dos
# CSV y un resumen con todas las cifras, y borra los temporales. Como cada
# ejecucion vacia al empezar su carpeta temporal, no deja lanzar a la vez dos
# ejecuciones del mismo conjunto. El multiclase usa 4 clases segun el trafico
# real de las capturas (TAXONOMIA_MULTI): benigno, reflexion (todas las DrDoS,
# que son UDP aunque CIC ponga MSSQL y SSDP como TCP y DNS, LDAP, NetBIOS, SNMP
# y Portmap como TCP/UDP), exploit-tcp (Syn) y exploit-udp (UDP, UDP-lag). La
# eleccion de flujos y el binario usan las clases de CIC (TAXONOMIA); con
# GUARDA_MULTI_CIC se guarda ademas el multiclase con las clases de CIC en
# <conjunto>_multi_cic.csv.
#
# Lee:     descripcion_ataques/ventanas.csv y ataques.csv (paso 1), CSVs_<DIA>
#          (solo Flow ID, Timestamp y Label de los BENIGN), PCAP_<DIA>, CICFlowMeter V4
# Escribe: SALIDA/<conjunto>_bin.csv y <conjunto>_multi.csv (columnas de V4 +
#          Label, clase, label_bin), <conjunto>_multi_cic.csv (si GUARDA_MULTI_CIC)
#          y SALIDA/resumen_<conjunto>.txt,
#          con <conjunto> = train (DIA = "01_12") o test (DIA = "03_11")
# Uso:     python3 paso2_crea_dataset.py   (cada dia, unos 10-15 min; DIA arriba)
# =============================================================

import os
import re
import random
from bisect import bisect_right
import glob
import time
import shutil
import filecmp
import struct
import subprocess
from collections import Counter
import numpy as np
import pandas as pd

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
DIA         = "01_12"    # "01_12" = dia 2 -> train ;  "03_11" = dia 1 -> test
CSV_DIR     = f"{AQUI}/CSVs_{DIA}"     # CSV oficiales (solo para los BENIGN)
PCAP_DIR    = f"{AQUI}/PCAP_{DIA}"
CFM_BIN     = os.environ.get("CFM_BIN", os.path.join(AQUI, "..", "CICFlowMeter", "build", "distributions",
                                              "CICFlowMeter-4.0", "bin"))   # CICFlowMeter V4 compilado (o variable CFM_BIN)
DESCRIPCION = f"{AQUI}/descripcion_ataques"   # ventanas.csv y ataques.csv del paso 1
SALIDA      = f"{AQUI}/dataset_v4_franjas"
ATACANTE    = "172.16.0.5"
VICTIMA     = {"01_12": "192.168.50.1", "03_11": "192.168.50.4"}[DIA]
SIN_ATAQUE  = {"01_12": ["WebDDoS"], "03_11": ["Portmap", "UDPLag"]}[DIA]   # franjas sin trafico de ataque
N           = 25000      # flujos por clase en el train final (maximo)
MARGEN      = 1.05       # se buscan N*MARGEN por clase de ataque (los benignos, todos)
DESFASE_H   = {"01_12": -4, "03_11": -3}[DIA]   # hora oficial - UTC (el 3 nov aun era horario de verano)
CONJUNTO    = {"01_12": "train", "03_11": "test"}[DIA]
TOL_S       = 0.01       # el primer paquete de un benigno cae a menos de esto de su hora oficial
EDAD_MAX    = 120        # timeout de flujo de CICFlowMeter: duracion de un flujo y paquetes que se guardan
TOL_ETIQ_S  = 2          # emparejamiento flujo elegido <-> V4 por hora de inicio
JAVA_MEM    = "16g"
SEMILLA     = 42
CHUNK       = 1_000_000  # filas por bloque al leer los CSV oficiales
BORRAR_TEMPORALES = True
GUARDA_MULTI_CIC  = True # guarda tambien el multiclase con las clases de CIC en <conjunto>_multi_cic.csv

TAXONOMIA = {            # clases de CIC: con ellas se eligen los flujos y se equilibra el binario
                         # clase -> etiquetas (sin el prefijo DrDoS_; da igual mayusculas y guiones)
    "benigno":          ["BENIGN"],
    "reflexion-tcp":    ["MSSQL", "SSDP"],
    "reflexion-tcpudp": ["DNS", "LDAP", "NetBIOS", "SNMP", "Portmap"],
    "reflexion-udp":    ["NTP", "TFTP", "CharGen"],
    "exploit-tcp":      ["Syn"],
    "exploit-udp":      ["UDP", "UDP-lag"],
}
TAXONOMIA_MULTI = {      # clases del multiclase: por el trafico real de las capturas
    "benigno":     ["BENIGN"],
    "reflexion":   ["MSSQL", "SSDP", "DNS", "LDAP", "NetBIOS", "SNMP", "Portmap", "NTP", "TFTP", "CharGen"],
    "exploit-tcp": ["Syn"],
    "exploit-udp": ["UDP", "UDP-lag"],
}
# -----------------------------------------------------------------

TMP      = os.path.join(SALIDA, f"temporal_{CONJUNTO}")
CERROJO  = os.path.join(SALIDA, f"en_marcha_{CONJUNTO}.pid")   # que no corran dos a la vez con el mismo TMP
NO_FEAT  = {"Flow ID", "Src IP", "Dst IP", "Timestamp", "Label"}   # columnas V4 no numericas
_LOG     = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def norm(lab):
    t = re.sub(r"[^a-z0-9]", "", str(lab).lower())
    return t[5:] if t.startswith("drdos") else t


_CLASE = {norm(l): c for c, ls in TAXONOMIA.items() for l in ls}


_CLASE_M = {norm(l): c for c, ls in TAXONOMIA_MULTI.items() for l in ls}
_faltan = sorted(l for l in _CLASE if l not in _CLASE_M)
if _faltan:
    raise SystemExit(f"ERROR: etiquetas de TAXONOMIA sin clase en TAXONOMIA_MULTI: {_faltan}")
_ORDEN = {c: i for i, c in enumerate(list(TAXONOMIA) + [c for c in TAXONOMIA_MULTI if c not in TAXONOMIA])}


def clase_de(lab):
    """Clase de una etiqueta o None si no esta en la taxonomia."""
    return _CLASE.get(norm(lab))


def clase_multi(lab):
    """Clase del multiclase (TAXONOMIA_MULTI) de una etiqueta."""
    return _CLASE_M.get(norm(lab))


def ip_bytes(ip):
    return bytes(map(int, ip.split(".")))


def es_ssh(k):
    """TCP con el puerto 22 en un extremo (la clave lleva ip+puerto de cada extremo)."""
    return k[0] == 6 and (k[5:7] == b"\x00\x16" or k[11:13] == b"\x00\x16")


def es_ataque(k, A=ip_bytes(ATACANTE), V=ip_bytes(VICTIMA)):
    """La clave (proto + extremos ordenados) es entre el atacante y la victima."""
    e1, e2 = k[1:5], k[7:11]
    return (e1 == A and e2 == V) or (e1 == V and e2 == A)


def reparte(total, cap):
    """Reparte 'total' a partes iguales entre las claves de 'cap' sin pasar de cap[k].
    Las que no llegan dan todo lo que tienen y lo que falta va a las demas."""
    asig = {k: 0 for k in cap}
    libres = sorted(k for k in cap if cap[k] > 0)
    resto = int(total)
    while resto > 0 and libres:
        cuota, extra = divmod(resto, len(libres))
        llenas = [k for k in libres if cap[k] - asig[k] <= cuota]
        if llenas:
            for k in llenas:
                resto -= cap[k] - asig[k]
                asig[k] = cap[k]
            libres = [k for k in libres if k not in llenas]
            continue
        for i, k in enumerate(libres):
            asig[k] += cuota + (1 if i < extra else 0)
        resto = 0
    return asig


# ---------------- PCAP (copia de trunca_por_edad.py) ----------------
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


def clave(d, link):
    """Clave bidireccional del flujo (proto + extremos ordenados) o None si no es IPv4."""
    if link == 1:                                   # Ethernet
        off, et = 14, d[12:14]
        while et == b"\x81\x00" and len(d) >= off + 4:   # VLAN
            et, off = d[off + 2:off + 4], off + 4
        if et != b"\x08\x00":
            return None
    elif link == 113:                               # Linux cooked
        if d[14:16] != b"\x08\x00":
            return None
        off = 16
    elif link in (101, 228, 12):                    # IP en crudo
        off = 0
    else:
        raise SystemExit(f"ERROR: tipo de enlace {link} no soportado")
    if len(d) < off + 20 or (d[off] >> 4) != 4:
        return None
    ihl = (d[off] & 0x0F) * 4
    proto = d[off + 9]
    frag = ((d[off + 6] & 0x1F) << 8) | d[off + 7]
    if proto in (6, 17) and frag == 0 and len(d) >= off + ihl + 4:
        sp, dp = d[off + ihl:off + ihl + 2], d[off + ihl + 2:off + ihl + 4]
    else:
        sp = dp = b"\x00\x00"
    a, b = d[off + 12:off + 16] + sp, d[off + 16:off + 20] + dp
    return bytes([proto]) + (a + b if a <= b else b + a)
# ---------------------------------------------------------------------


def clave_flow_id(fid):
    """Flow ID 'srcIP-dstIP-sport-dport-proto' -> misma clave que clave()."""
    try:
        s, d, sp, dp, pr = str(fid).strip().split("-")
        a = bytes(map(int, s.split("."))) + int(sp).to_bytes(2, "big")
        b = bytes(map(int, d.split("."))) + int(dp).to_bytes(2, "big")
        if len(a) != 6 or len(b) != 6:
            return None
        return bytes([int(pr)]) + (a + b if a <= b else b + a)
    except Exception:
        return None


def epoch_s(serie_dt):
    """Segundos epoch de una serie datetime sin zona (vale para us o ns: pandas 3)."""
    return (serie_dt - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


def lee_csv_oficial(fichero, columnas):
    for ch in pd.read_csv(fichero, usecols=lambda c: c.strip() in columnas, dtype=str,
                          chunksize=CHUNK, low_memory=False):
        ch.columns = [c.strip() for c in ch.columns]
        ch["Label"] = ch["Label"].str.strip()
        yield ch


# =========================== 1. ELEGIR ===========================
def benignos():
    """Todas las filas BENIGN oficiales (Flow ID, Timestamp), menos las del atacante con la victima."""
    ficheros = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if not ficheros:
        raise SystemExit(f"ERROR: no hay CSV en {CSV_DIR}")
    log(f"[1] Leyendo los BENIGN de {len(ficheros)} CSV oficiales ...")
    t = time.time()
    trozos = []
    for f in ficheros:
        for ch in lee_csv_oficial(f, {"Flow ID", "Timestamp", "Label"}):
            ch = ch[ch["Label"].map(clase_de) == "benigno"]
            if len(ch):
                trozos.append(ch[["Flow ID", "Timestamp", "Label"]])
    obj = pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame(columns=["Flow ID", "Timestamp", "Label"])
    n0 = len(obj)
    k = obj["Flow ID"].map(clave_flow_id)
    del_atacante = k.map(lambda x: x is not None and es_ataque(x))
    obj = obj[~del_atacante].reset_index(drop=True)
    obj["clase"] = "benigno"
    log(f"    {n0:,} filas BENIGN en {time.time() - t:.0f} s; se quitan {int(del_atacante.sum()):,} que son "
        f"entre el atacante y la victima; quedan {len(obj):,}")
    return obj


def franjas():
    """Franjas de ataque del dia (paso 1) con la cuota de flujos de cada etiqueta y su probabilidad."""
    fv, fa = os.path.join(DESCRIPCION, "ventanas.csv"), os.path.join(DESCRIPCION, "ataques.csv")
    for f in (fv, fa):
        if not os.path.exists(f):
            raise SystemExit(f"ERROR: no encuentro {f}: lanza antes describe_ataques.py (paso 1)")
    ven = pd.read_csv(fv, dtype={"dia": str})
    ven = ven[ven["dia"] == DIA]
    ata = pd.read_csv(fa, dtype={"dia": str})
    ata = ata[ata["dia"] == DIA].set_index("ataque")
    if ven.empty:
        raise SystemExit(f"ERROR: {fv} no tiene franjas del dia {DIA}")
    filas = []
    for v in ven.itertuples():
        if v.ataque in SIN_ATAQUE:
            log(f"    {v.ataque}: franja sin trafico de ataque (SIN_ATAQUE): no se usa")
            continue
        c = clase_de(v.ataque)
        if c is None or c == "benigno":
            log(f"!!  {v.ataque}: no esta en la TAXONOMIA: su franja no se usa")
            continue
        if v.ataque not in ata.index or pd.isna(ata.loc[v.ataque, "flujos"]):
            raise SystemExit(f"ERROR: {fa} no tiene los flujos de {v.ataque} ({DIA}): relanza describe_ataques.py")
        filas.append({"Label": v.ataque, "clase": c, "a": float(v.t_ini_utc), "b": float(v.t_fin_utc),
                      "flujos": int(ata.loc[v.ataque, "flujos"])})
    if not filas:
        raise SystemExit(f"ERROR: ninguna franja de ataque utilizable el dia {DIA}")
    fr = pd.DataFrame(filas).sort_values("a").reset_index(drop=True)
    objetivo = int(round(N * MARGEN))
    cuota = {}
    for c, g in fr.groupby("clase"):
        cuota.update(reparte(objetivo, dict(zip(g["Label"], g["flujos"]))))
    fr["cuota"] = fr["Label"].map(cuota)
    fr["p"] = (fr["cuota"] / fr["flujos"].clip(lower=1)).clip(upper=1.0)
    hora = lambda t: (pd.Timestamp(t, unit="s") + pd.Timedelta(hours=DESFASE_H)).strftime("%H:%M:%S")
    log(f"\n    Franjas de ataque y flujos a coger ({objetivo:,} por clase, a partes iguales entre sus etiquetas):")
    log(f"    {'clase':18s} {'etiqueta':16s} {'franja (hora local)':>20s} {'flujos':>10s} {'a coger':>9s} {'prob.':>8s}")
    orden = {c: i for i, c in enumerate(TAXONOMIA)}
    for r in fr.sort_values(["clase", "a"], key=lambda x: x.map(orden) if x.name == "clase" else x).itertuples():
        log(f"    {r.clase:18s} {r.Label:16s} {hora(r.a) + '-' + hora(r.b - 1):>20s} {r.flujos:>10,} "
            f"{r.cuota:>9,} {r.p:>8.4f}")
    for c in TAXONOMIA:
        if c != "benigno" and c not in set(fr["clase"]):
            log(f"!!  La clase {c} no tiene ninguna franja este dia")
    return fr


# =========================== 2. BUSCAR ===========================
def buscar(obj, fr, pcap_out):
    ts_loc = pd.to_datetime(obj["Timestamp"], format="ISO8601", errors="coerce")
    obj["ts_utc"] = (ts_loc - pd.Timedelta(hours=DESFASE_H)).astype("datetime64[us]")
    obj["t_utc"] = epoch_s(obj["ts_utc"])
    obj["k"] = obj["Flow ID"].map(clave_flow_id)
    malos = obj["ts_utc"].isna() | obj["k"].isna()
    if malos.any():
        log(f"!!  {int(malos.sum()):,} benignos sin hora o Flow ID IPv4 validos: no se pueden buscar")
    obj["en_pcap"] = False

    busca = obj[~malos].sort_values("t_utc")
    pend = {}                                   # clave -> [(hora, indice)] ordenada por hora
    for k, t, i in zip(busca["k"], busca["t_utc"], busca.index):
        pend.setdefault(k, []).append((t, i))
    horas = busca["t_utc"].to_numpy()

    frag = []
    for p in glob.glob(os.path.join(PCAP_DIR, "**", "*"), recursive=True):
        if os.path.isfile(p):
            i = info_pcap(p)
            if i is not None:
                frag.append((i[4], p, i))
    if not frag:
        raise SystemExit(f"ERROR: no hay PCAP clasicos en {PCAP_DIR}")
    frag.sort(key=lambda x: x[0])
    g0, end0, nano0, link0, _ = frag[0][2]
    if len({x[2][3] for x in frag}) > 1:
        raise SystemExit("ERROR: los fragmentos tienen distinto tipo de enlace")
    ini = [x[0] for x in frag] + [float("inf")]
    gb = sum(os.path.getsize(x[1]) for x in frag) / 1e9
    log(f"\n[2] {len(frag)} fragmentos pcap ({gb:.0f} GB), ordenados por la hora del primer paquete")
    log(f"    {len(busca):,} benignos que buscar (desfase {DESFASE_H:+d} h, tolerancia {TOL_S * 1000:.0f} ms) "
        f"y flujos de ataque que elegir en {len(fr)} franjas")
    fa, fb = fr["a"].tolist(), fr["b"].tolist()
    flab, fp = fr["Label"].tolist(), fr["p"].tolist()
    f_min, f_max = (min(fa), max(fb)) if fa else (0.0, 0.0)
    rnd = random.Random(SEMILLA)
    vistos, cubos = {}, {}                      # flujos de ataque abiertos: clave -> inicio; segundo -> claves
    exp = int(f_min)
    seg_act = None
    contados, sel = Counter(), []               # flujos de ataque vistos por etiqueta; elegidos (clave, inicio, etiqueta)
    p_proto = [Counter() for _ in fa]           # por franja: paquetes del atacante por protocolo
    f_proto = [Counter() for _ in fa]           # por franja: flujos nuevos por (protocolo, es SSH)

    out_fmt = end0 + "IIII"
    out_div = 1e9 if nano0 else 1e6
    hallado = np.zeros(len(obj), dtype=bool)    # obj tiene indice 0..n-1
    activos = {}                                # clave -> hora hasta la que se guardan paquetes
    fin_max = -1.0
    npk = saltados = leidos = 0
    t0 = time.time()
    with open(pcap_out, "wb") as out:
        out.write(g0)
        for n, (tf, ruta, cab) in enumerate(frag):
            a = np.searchsorted(horas, ini[n] - TOL_S, "left")
            b = np.searchsorted(horas, ini[n + 1] + TOL_S, "right")
            toca_franja = any(x < ini[n + 1] and y > ini[n] for x, y in zip(fa, fb))
            if a == b and fin_max < ini[n] and not toca_franja:
                saltados += 1
                continue
            if activos:
                activos = {k: f for k, f in activos.items() if f >= ini[n]}
            leidos += 1
            _, end, nano, link, _ = cab
            fmt = end + "IIII"
            div = 1e9 if nano else 1e6
            mismo = (end == end0 and nano == nano0)
            with open(ruta, "rb", buffering=1 << 22) as f:
                f.read(24)
                while True:
                    ph = f.read(16)
                    if len(ph) < 16:
                        break
                    s, fs, incl, orig = struct.unpack(fmt, ph)
                    d = f.read(incl)
                    k = clave(d, link)
                    if k is None:
                        continue
                    ts = s + fs / div
                    en_franja = f_min <= ts < f_max
                    fin = activos.get(k)
                    lst = pend.get(k)
                    if fin is None and lst is None and not en_franja:
                        continue
                    guardar = fin is not None and ts <= fin
                    if fin is not None and not guardar:
                        del activos[k]
                    if lst is not None:
                        while lst and ts > lst[0][0] + TOL_S:          # su hora ya paso sin verlo
                            lst.pop(0)
                        if lst and abs(ts - lst[0][0]) <= TOL_S:
                            hallado[lst.pop(0)[1]] = True
                            nuevo = ts + EDAD_MAX
                            activos[k] = max(nuevo, activos.get(k, nuevo))
                            fin_max = max(fin_max, nuevo)
                            guardar = True
                        if not lst:
                            del pend[k]
                    # --- ataque: flujo atacante <-> victima que empieza dentro de una franja ---
                    if en_franja:
                        if s != seg_act:                # caducar los flujos de ataque de hace mas de EDAD_MAX
                            seg_act = s
                            while exp < s - EDAD_MAX:
                                for kk in cubos.pop(exp, ()):
                                    t_ini = vistos.get(kk)
                                    if t_ini is not None and int(t_ini) == exp:
                                        del vistos[kk]
                                exp += 1
                        j = bisect_right(fa, ts) - 1
                        if j >= 0 and ts < fb[j] and es_ataque(k):
                            p_proto[j][k[0]] += 1
                            t_ini = vistos.get(k)
                            if t_ini is None or ts - t_ini > EDAD_MAX:      # empieza un flujo nuevo
                                vistos[k] = ts
                                cubos.setdefault(s, []).append(k)
                                contados[flab[j]] += 1
                                f_proto[j][(k[0], es_ssh(k))] += 1
                                if rnd.random() < fp[j]:
                                    sel.append((k, ts, flab[j]))
                                    nuevo = ts + EDAD_MAX
                                    activos[k] = max(nuevo, activos.get(k, nuevo))
                                    fin_max = max(fin_max, nuevo)
                                    guardar = True
                    if guardar:
                        if not mismo:
                            ph = struct.pack(out_fmt, s, int(round(fs / div * out_div)), incl, orig)
                        out.write(ph)
                        out.write(d)
                        npk += 1
            if leidos % 50 == 0:
                log(f"    {n + 1}/{len(frag)} fragmentos, {int(hallado.sum()):,} benignos encontrados, "
                    f"{len(sel):,} flujos de ataque elegidos ({time.time() - t0:.0f} s)")
    obj["en_pcap"] = hallado
    nh = int(hallado.sum())
    log(f"    Benignos encontrados: {nh:,} de {len(busca):,} ({nh / max(len(busca), 1):.1%}); {npk:,} paquetes "
        f"guardados; {leidos} fragmentos leidos y {saltados} saltados; {time.time() - t0:.0f} s")
    if nh < 0.9 * len(busca):
        log("!!  Menos del 90 % de los benignos: revisa DESFASE_H (prueba -3 o -5)")
    elegidos = Counter(l for _, _, l in sel)
    log("    Flujos de ataque por franja (contados aqui y por describe_ataques.py, que deberian parecerse):")
    for r in fr.itertuples():
        log(f"      {r.Label:16s} {contados[r.Label]:>10,} (paso 1: {r.flujos:>10,})  elegidos {elegidos[r.Label]:>7,} "
            f"(cuota {r.cuota:,})")

    # solo el protocolo principal de cada ataque y sin SSH: fuera el trafico de fondo del atacante
    nombre_p = {6: "TCP", 17: "UDP", 1: "ICMP"}
    principal, disponibles = {}, {}
    log("    Protocolo principal de cada ataque (el de mas paquetes del atacante en la franja); se quedan sus "
        "flujos menos los de SSH:")
    for j, lab in enumerate(flab):
        tot = sum(p_proto[j].values())
        pr, npr = p_proto[j].most_common(1)[0] if tot else (17, 0)
        principal[lab] = pr
        disponibles[lab] = f_proto[j][(pr, False)]
        fuera_f = contados[lab] - disponibles[lab]
        resto = ", ".join(f"{nombre_p.get(q, q)} {100 * n / tot:.2f} %" for q, n in p_proto[j].most_common()[1:4])
        log(f"      {lab:16s} {nombre_p.get(pr, pr)} ({100 * npr / max(tot, 1):.2f} % de los paquetes"
            f"{'; ' + resto if resto else ''}); flujos de fondo que se quitan: {fuera_f:,} "
            f"({100 * fuera_f / max(contados[lab], 1):.2f} %)")
    antes = len(sel)
    sel = [(k, t, l) for k, t, l in sel if k[0] == principal[l] and not es_ssh(k)]
    quedan = Counter(l for _, _, l in sel)
    log(f"    Elegidos que se quitan por ser de fondo: {antes - len(sel):,} de {antes:,} "
        f"({', '.join(f'{l} {elegidos[l] - quedan[l]}' for l in flab if elegidos[l] - quedan[l]) or 'ninguno'})")
    att = pd.DataFrame(sel, columns=["k", "t_utc", "Label"])
    att["clase"] = att["Label"].map(clase_de)
    att["ts_utc"] = pd.to_datetime(att["t_utc"], unit="s").astype("datetime64[us]")
    att["en_pcap"] = True
    total = Counter({l: int(n) for l, n in obj["Label"].value_counts().items()})
    total.update({l: disponibles[l] for l in fr["Label"]})
    obj = pd.concat([obj, att], ignore_index=True)
    return obj, total


# ======================== 3. CICFLOWMETER ========================
def cicflowmeter(pcap):
    log(f"\n[3] CICFlowMeter V4 sobre {os.path.getsize(pcap) / 1e9:.2f} GB ...")
    t = time.time()
    env = dict(os.environ, JAVA_OPTS=f"-Xmx{JAVA_MEM} -Duser.timezone=UTC")
    with open(pcap + ".log", "w") as lg:
        r = subprocess.run(["./cfm", pcap, TMP], cwd=CFM_BIN, env=env,
                           stdout=lg, stderr=subprocess.STDOUT)
    csv = pcap + "_Flow.csv"
    sin_mem = "OutOfMemoryError" in open(pcap + ".log", errors="ignore").read()
    if r.returncode != 0 or not os.path.exists(csv) or sin_mem:
        motivo = "sin memoria: sube JAVA_MEM" if sin_mem else f"codigo {r.returncode}"
        raise SystemExit(f"ERROR: CICFlowMeter fallo ({motivo}). Mira {pcap}.log "
                         f"(los temporales no se borran)")
    log(f"    Hecho en {time.time() - t:.0f} s")
    return csv


# ===================== 3-4. ETIQUETAR Y VALIDAR =====================
def etiquetar(obj, csv_v4):
    v4 = pd.read_csv(csv_v4, low_memory=False)
    v4.columns = [c.strip() for c in v4.columns]
    cols_v4 = [c for c in v4.columns if c != "Label"]
    v4 = v4[cols_v4]
    tipos = v4.dtypes
    n_v4 = len(v4)
    v4["_ts"] = pd.to_datetime(v4["Timestamp"], format="%d/%m/%Y %I:%M:%S %p",
                               errors="coerce").astype("datetime64[us]")
    v4["_k"] = v4["Flow ID"].map(clave_flow_id)
    v4 = v4.dropna(subset=["_ts", "_k"])
    v4["_k"] = v4["_k"].map(bytes.hex).astype("string")
    v4["_v4"] = np.arange(len(v4))
    v4["_ts_v4"] = v4["_ts"]
    log(f"    CICFlowMeter: {n_v4:,} flujos ({n_v4 - len(v4):,} sin hora o Flow ID legibles)")

    e = obj.loc[obj["k"].notna() & obj["ts_utc"].notna(), ["Label", "clase", "ts_utc", "k"]].copy()
    e = e.rename(columns={"Label": "_label", "clase": "_clase", "ts_utc": "_ts"})
    e["_k"] = e.pop("k").map(bytes.hex).astype("string")
    e["_idx"] = e.index
    par = pd.merge_asof(e.sort_values("_ts"), v4.sort_values("_ts"), on="_ts", by="_k",
                        direction="nearest", tolerance=pd.Timedelta(seconds=TOL_ETIQ_S))
    par = par[par["_v4"].notna()].copy()
    obj["emparejado"] = obj.index.isin(par["_idx"])

    # cada flujo de V4 con un solo flujo oficial (el de hora mas cercana)
    par["_dif"] = (par["_ts_v4"] - par["_ts"]).abs()
    par = par.sort_values(["_dif", "_idx"])
    repetidos = par["_v4"].duplicated(keep="first")
    obj["repetido"] = obj.index.isin(par.loc[repetidos, "_idx"])
    par = par[~repetidos]
    sin_etiqueta = n_v4 - len(par)              # flujos de V4 que no son de ningun flujo oficial

    # NaN / Inf en las features
    num = [c for c in cols_v4 if c not in NO_FEAT]
    for c in num:
        if not pd.api.types.is_numeric_dtype(par[c]):
            par[c] = pd.to_numeric(par[c], errors="coerce")
    X = par[num].to_numpy(dtype="float64")
    malas = ~np.isfinite(X)
    fila_mala = malas.any(axis=1)
    obj["nan_inf"] = obj.index.isin(par.loc[fila_mala, "_idx"])   # se rellenan despues, no se quitan
    por_col = pd.Series(malas.sum(axis=0), index=num)
    por_col = por_col[por_col > 0].sort_values(ascending=False)
    obj["valido"] = obj.index.isin(par["_idx"])

    val = par[cols_v4].copy()
    for c in cols_v4:                            # el cruce pasa los enteros a float: se devuelven a entero
        if pd.api.types.is_integer_dtype(tipos[c]):
            val[c] = val[c].astype("int64")
    val["Label"] = par["_label"].to_numpy()
    val["clase"] = par["_clase"].to_numpy()
    val["label_bin"] = (val["clase"] != "benigno").astype(int)
    val = val.reset_index(drop=True)
    return val, por_col, n_v4, sin_etiqueta


def informe(total, obj, por_col, n_v4, sin_etiqueta):
    log("\n[4] Flujos por etiqueta (disponibles = filas BENIGN oficiales o flujos de ataque en la franja; "
        "encontrado = su primer paquete esta en el PCAP; emparejado = esta en V4; valido = emparejado y sin "
        "repetir flujo V4; NaN/Inf = flujos validos con valores no finitos, que se rellenan)")
    tab = obj.groupby(["clase", "Label"]).agg(
        elegidos=("Label", "size"), encontrados=("en_pcap", "sum"),
        emparejados=("emparejado", "sum"), repetidos=("repetido", "sum"),
        nan_inf=("nan_inf", "sum"), validos=("valido", "sum")).astype(int)
    tab.insert(0, "disponibles", [total[l] for _, l in tab.index])
    tab = tab.rename(columns={"nan_inf": "NaN/Inf"})
    orden = [(c, l) for c in TAXONOMIA for l in sorted(tab.index.get_level_values(1))
             if (c, l) in tab.index]
    tab = tab.loc[orden]
    tab["% validos"] = (100 * tab["validos"] / tab["elegidos"]).round(1)
    log(tab.to_string())
    pc = tab.groupby(level=0, sort=False).sum(numeric_only=True)
    pc["% validos"] = (100 * pc["validos"] / pc["elegidos"]).round(1)
    log("\n    Por clase:")
    log(pc.to_string())
    log(f"\n    Total: {int(tab['validos'].sum()):,} validos de {int(tab['elegidos'].sum()):,} elegidos")
    if "benigno" in pc.index:
        b = pc.loc["benigno"]
        log(f"    BENIGNOS REALES: {int(b['validos']):,} de {int(b['elegidos']):,} "
            f"({b['validos'] / max(b['elegidos'], 1):.1%}); "
            f"no encontrados en el PCAP: {int(b['elegidos'] - b['encontrados']):,}; "
            f"encontrados pero sin flujo V4: {int(b['encontrados'] - b['emparejados']):,}")
    if len(por_col):
        log("    Columnas con NaN/Inf (en flujos emparejados, se rellenan): "
            + ", ".join(f"{c}={n:,}" for c, n in por_col.items()))
    log(f"    Flujos de V4 sin flujo elegido (trozos de flujos largos, etc.): {sin_etiqueta:,} de {n_v4:,}")


def tabla(df, cols):
    """Recuento por cols en el orden de TAXONOMIA."""
    t = df.groupby(cols).size().rename("flujos").reset_index()
    t["_o"] = t["clase"].map(_ORDEN)
    return t.sort_values(["_o"] + cols).drop(columns="_o").set_index(cols)["flujos"].to_string()


# ===================== 6. RELLENAR NaN / Inf =====================
def rellena(df, nombre):
    """Como evalua_cortes.py: +Inf -> maximo finito de la columna, -Inf -> minimo finito, NaN -> 0.
    Los limites salen del propio CSV, asi que evalua_cortes.py (que los calcula con este CSV)
    rellena el test con los mismos valores."""
    num = [c for c in df.columns if c not in NO_FEAT and c not in ("clase", "label_bin")
           and pd.api.types.is_numeric_dtype(df[c])]
    X = df[num].to_numpy(dtype="float64")
    malas = ~np.isfinite(X)
    filas = int(malas.any(axis=1).sum())
    for j in np.where(malas.any(axis=0))[0]:
        x = X[:, j]
        fin = x[np.isfinite(x)]
        vmax, vmin = (fin.max(), fin.min()) if len(fin) else (0.0, 0.0)
        x = np.where(np.isposinf(x), vmax, np.where(np.isneginf(x), vmin, x))
        df[num[j]] = np.nan_to_num(x, nan=0.0)
        log(f"    {nombre}: {num[j]}: {int(malas[:, j].sum()):,} valores rellenados "
            f"(+Inf -> {vmax:.6g}, NaN -> 0)")
    log(f"    {nombre}: {filas:,} de {len(df):,} flujos tenian algun NaN/Inf")
    return df


# ========================== 5. EQUILIBRAR ==========================
def toma(df, cuantos, rng):
    """cuantos: {Label: n}. Muestra al azar n filas de cada etiqueta."""
    partes = [df[df["Label"] == l].sample(n=n, random_state=rng) for l, n in cuantos.items() if n > 0]
    return pd.concat(partes) if partes else df.iloc[:0]


def equilibrar(val, rng):
    cap = {c: val[val["clase"] == c].groupby("Label").size().to_dict() for c in TAXONOMIA}
    n_cl = {c: sum(v.values()) for c, v in cap.items()}

    # multiclase
    presentes = {c: n for c, n in n_cl.items() if n > 0}
    if not presentes:
        raise SystemExit("ERROR: no hay ningun flujo valido")
    m = min(N, min(presentes.values()))
    menor = min(presentes, key=presentes.get)
    for c, n in n_cl.items():
        if n == 0:
            log(f"!!  La clase {c} no tiene flujos validos: queda fuera del multiclase")
    multi = pd.concat([toma(val[val["clase"] == c], reparte(m, cap[c]), rng) for c in presentes])

    # binario
    B = min(N, n_cl.get("benigno", 0))
    ata = {c: n for c, n in n_cl.items() if c != "benigno" and n > 0}
    por_clase = reparte(B, ata)
    binario = pd.concat([toma(val[val["clase"] == "benigno"], reparte(B, cap["benigno"]), rng)]
                        + [toma(val[val["clase"] == c], reparte(por_clase[c], cap[c]), rng) for c in ata])
    if por_clase and sum(por_clase.values()) < B:
        log(f"!!  Solo hay {sum(por_clase.values()):,} ataques validos para {B:,} benignos")

    multi = multi.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    binario = binario.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    multi_cic = multi
    log(f"\n[5] Multiclase con las clases de CIC: {m:,} por clase (la menor es {menor}, con "
        f"{presentes.get(menor, 0):,} validos; maximo N={N:,})")
    log(tabla(multi_cic, ["clase", "Label"]))
    log(f"    Total: {len(multi_cic):,}")
    log(f"\n[5] Binario: {B:,} benignos (maximo N={N:,}) y {len(binario) - B:,} ataques")
    log(tabla(binario, ["clase", "Label"]))
    log(f"    Total binario: {len(binario):,}")

    # multiclase: los mismos flujos validos con las clases de TAXONOMIA_MULTI, equilibrado igual
    # (mismo numero por clase, a partes iguales entre sus etiquetas) y con su propio sorteo, para no
    # cambiar los de arriba
    rng_m = np.random.default_rng(SEMILLA)
    val_m = val.assign(clase=val["Label"].map(clase_multi))
    cap_m = {c: val_m[val_m["clase"] == c].groupby("Label").size().to_dict() for c in TAXONOMIA_MULTI}
    pres_m = {c: sum(v.values()) for c, v in cap_m.items() if sum(v.values()) > 0}
    for c in TAXONOMIA_MULTI:
        if c not in pres_m:
            log(f"!!  La clase {c} (TAXONOMIA_MULTI) no tiene flujos validos: queda fuera del multiclase")
    m2 = min(N, min(pres_m.values()))
    menor2 = min(pres_m, key=pres_m.get)
    multi = pd.concat([toma(val_m[val_m["clase"] == c], reparte(m2, cap_m[c]), rng_m) for c in pres_m])
    multi = multi.sample(frac=1.0, random_state=rng_m).reset_index(drop=True)
    log(f"\n[5] Multiclase (TAXONOMIA_MULTI, el que se usa): {m2:,} por clase (la menor es {menor2}, con "
        f"{pres_m[menor2]:,} validos; maximo N={N:,})")
    log(tabla(multi, ["clase", "Label"]))
    log(f"    Total multiclase: {len(multi):,}")
    return binario, multi, multi_cic


def coge_cerrojo():
    """Apunta el pid de esta ejecucion; si ya hay otra viva del mismo conjunto, para."""
    if os.path.exists(CERROJO):
        try:
            pid = int(open(CERROJO).read().strip())
            os.kill(pid, 0)                              # no mata: solo mira si el proceso existe
            vivo = pid != os.getpid()
        except (ValueError, ProcessLookupError):
            vivo = False
        except PermissionError:
            vivo = True
        if vivo:
            raise SystemExit(f"ERROR: ya hay otra ejecucion creando el {CONJUNTO} (pid {pid}). Espera a que acabe "
                             f"o parala (kill {pid}); si no hay ninguna, borra {CERROJO}")
    with open(CERROJO, "w") as f:
        f.write(str(os.getpid()))


def main():
    if not os.path.exists(os.path.join(CFM_BIN, "cfm")):
        raise SystemExit(f"ERROR: no encuentro cfm en {CFM_BIN}")
    os.makedirs(SALIDA, exist_ok=True)
    coge_cerrojo()
    try:
        crea()
    finally:
        if os.path.exists(CERROJO) and open(CERROJO).read().strip() == str(os.getpid()):
            os.remove(CERROJO)


def crea():
    global _LOG
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    _LOG = open(os.path.join(SALIDA, f"resumen_{CONJUNTO}.txt"), "w", encoding="utf-8")
    t0 = time.time()
    log(f"paso2_crea_dataset.py v1.4  ({time.strftime('%Y-%m-%d %H:%M')})  dia {DIA} -> {CONJUNTO}  "
        f"(etiquetas por franja)")
    log(f"N={N:,}  MARGEN={MARGEN}  DESFASE_H={DESFASE_H}  TOL_S={TOL_S}  EDAD_MAX={EDAD_MAX}  "
        f"TOL_ETIQ_S={TOL_ETIQ_S}  SEMILLA={SEMILLA}  atacante {ATACANTE}  victima {VICTIMA}  "
        f"SIN_ATAQUE={SIN_ATAQUE}\n")
    rng = np.random.default_rng(SEMILLA)

    obj = benignos()
    fr = franjas()
    pcap = os.path.join(TMP, "seleccion.pcap")
    obj, total = buscar(obj, fr, pcap)
    if not os.path.exists(pcap):
        raise SystemExit(f"ERROR: ha desaparecido {pcap} mientras se escribia: otra ejecucion ha vaciado {TMP}")
    csv_v4 = cicflowmeter(pcap)
    val, por_col, n_v4, sin_etiqueta = etiquetar(obj, csv_v4)
    informe(total, obj, por_col, n_v4, sin_etiqueta)
    binario, multi, multi_cic = equilibrar(val, rng)
    if CONJUNTO == "train":
        log("\n[6] Relleno de NaN/Inf (el test se rellenara igual, con estos limites):")
        binario = rellena(binario, "train_bin")
        multi = rellena(multi, "train_multi")
        if GUARDA_MULTI_CIC:
            multi_cic = rellena(multi_cic, "train_multi_cic")
    else:
        log("\n[6] NaN/Inf: el test se deja tal cual; la evaluacion los rellena con los limites del train")

    # binario: se escribe aparte y se compara con el que hubiera (deberia salir identico)
    f_bin = os.path.join(SALIDA, f"{CONJUNTO}_bin.csv")
    binario.to_csv(f_bin + ".nuevo", index=False)
    if os.path.exists(f_bin):
        igual = filecmp.cmp(f_bin, f_bin + ".nuevo", shallow=False)
        log(f"\n[7] {CONJUNTO}_bin.csv: {'IDENTICO al anterior: los modelos binarios siguen valiendo' if igual else '!! DISTINTO del anterior: hay que reentrenar tambien el binario'}")
        if not igual:
            shutil.copy2(f_bin, f_bin + ".anterior")
            log(f"    El anterior queda en {CONJUNTO}_bin.csv.anterior")
    os.replace(f_bin + ".nuevo", f_bin)
    multi.to_csv(os.path.join(SALIDA, f"{CONJUNTO}_multi.csv"), index=False)
    escritos = f"{CONJUNTO}_bin.csv y {CONJUNTO}_multi.csv"
    if GUARDA_MULTI_CIC:
        multi_cic.to_csv(os.path.join(SALIDA, f"{CONJUNTO}_multi_cic.csv"), index=False)
        escritos += f" (y {CONJUNTO}_multi_cic.csv, con las clases de CIC)"
    log(f"\n[7] Escritos {escritos} en {SALIDA} "
        f"({len(binario.columns)} columnas: V4 + Label, clase, label_bin)")
    if BORRAR_TEMPORALES:
        shutil.rmtree(TMP, ignore_errors=True)
        log("    Temporales borrados")
    log(f"    Tiempo total: {(time.time() - t0) / 60:.1f} min")
    _LOG.close()


if __name__ == "__main__":
    main()