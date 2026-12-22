#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# paso1_describe_ataques.py
# v1.3  (2026-12-22)
#
# Describe cada ataque de los dos dias de CIC-DDoS2019 leyendo directamente
# los PCAP, sin CICFlowMeter. La franja de cada ataque (FRANJAS, en hora local
# de la captura) es la rafaga de trafico del atacante que se ve en la captura:
# los segundos con mas de 1000 paquetes/s del atacante, juntando huecos de
# hasta 60 s (NTP y DNS, que salen pegados por 20 min de trafico intermedio,
# separados con 10.000 paquetes/s). Los ataques sin rafaga se quedan con el
# horario de CIC: Portmap y UDPLag del dia 1 y WebDDoS del dia 2, que casi no
# tienen trafico, y UDP-lag del dia 2, que es de baja tasa (unos 100
# paquetes/s; su franja va con mas de 40 paquetes/s). El script vuelve a
# detectar las rafagas en cada ejecucion y las lista con la franja en la que
# caen, para que se vea de donde salen las franjas. (El horario de CIC no
# cuadra con la captura: en el dia 2, DNS va de 11:06 a 11:16 y no de 10:52 a
# 11:05, y Syn del dia 1 y TFTP duran minutos y no horas.) Trafico de ataque son los
# paquetes entre el atacante y la victima de ese dia. Un flujo es una 5-tupla
# en los dos sentidos que se cierra a los 120 s de empezar, como en
# CICFlowMeter (los fragmentos IP sin cabecera UDP/TCP se juntan por par de
# IPs). Para cada ataque saca: paquetes, MB, Mbit/s y paquetes/s (medios y
# pico); flujos de ataque, cuantos aparecen por segundo y cuantos hay abiertos
# a la vez como maximo (lo que llena la memoria de CICFlowMeter); el tamano de
# un flujo (duracion, paquetes, bytes); y cuantos paquetes son duplicados (el
# mismo paquete capturado dos veces: mismo sentido, longitud, IP ID y cabecera
# de transporte, a menos de DUP_S del anterior del flujo), en el ataque y en
# el trafico de fondo. Para comprobar las franjas saca tambien: el ritmo del
# atacante el minuto antes y despues de cada una, que % del trafico del
# atacante queda fuera, donde caen las filas oficiales de cada etiqueta (en
# su franja, en la de otro ataque o fuera) y dos figuras por dia (el dia
# entero y un zoom de la parte densa) con los paquetes/s del atacante, las
# franjas y las filas oficiales de cada etiqueta.
#
# Lee:     PCAP_01_12, PCAP_03_11 y, de los CSV oficiales, solo Timestamp y Label
# Escribe (SALIDA): ataques.csv (una fila por dia y ataque), ventanas.csv (las
#          franjas, para consumo_cfm.py), perfil_<dia>.csv (un segundo por fila),
#          perfil_<dia>.png y perfil_<dia>_zoom.png, y describe_ataques.txt
# Uso:     python3 describe_ataques.py   (unos 10 min los dos dias; unos pocos GB de RAM)
# =============================================================

import os
import glob
import time
import struct
from array import array
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE      = AQUI                                      # carpeta de este script
DIAS      = ["03_11", "01_12"]
DESFASE_H = {"01_12": -4, "03_11": -3}                   # hora local de la captura - UTC
ATACANTE  = "172.16.0.5"
VICTIMA   = {"01_12": "192.168.50.1", "03_11": "192.168.50.4"}
# Franjas de cada ataque (hora local, "hasta" incluido), con los nombres de las etiquetas oficiales
FRANJAS   = {
    "03_11": {"Portmap": ("09:43:00", "09:51:59"),     # sin rafaga: horario de CIC
              "NetBIOS": ("10:01:25", "10:09:25"), "LDAP": ("10:21:54", "10:29:54"),
              "MSSQL": ("10:34:02", "10:42:58"), "UDP": ("10:52:40", "11:02:36"),
              "UDPLag": ("11:14:00", "11:24:59"),      # sin rafaga: horario de CIC
              "Syn": ("11:29:17", "11:37:17")},
    "01_12": {"DrDoS_NTP": ("10:36:05", "10:45:36"), "DrDoS_DNS": ("11:06:04", "11:16:04"),
              "DrDoS_LDAP": ("11:22:39", "11:32:40"), "DrDoS_MSSQL": ("11:37:15", "11:47:58"),
              "DrDoS_NetBIOS": ("11:50:44", "12:00:45"), "DrDoS_SNMP": ("12:13:16", "12:23:19"),
              "DrDoS_SSDP": ("12:26:51", "12:37:19"), "DrDoS_UDP": ("12:54:46", "13:05:00"),
              "UDP-lag": ("13:10:26", "13:15:30"),     # baja tasa: mas de 40 paq/s
              "WebDDoS": ("13:18:00", "13:28:59"),     # sin rafaga: horario de CIC
              "Syn": ("13:29:42", "13:34:43"), "TFTP": ("13:39:15", "14:03:57")},
}
# Horario de https://www.unb.ca/cic/datasets/ddos-2019.html (hora local), solo para compararlo
HORARIO_CIC = {
    "03_11": {"Portmap": ("09:43", "09:51"), "NetBIOS": ("10:00", "10:09"), "LDAP": ("10:21", "10:30"),
              "MSSQL": ("10:33", "10:42"), "UDP": ("10:53", "11:03"), "UDPLag": ("11:14", "11:24"),
              "Syn": ("11:28", "17:35")},
    "01_12": {"DrDoS_NTP": ("10:35", "10:45"), "DrDoS_DNS": ("10:52", "11:05"), "DrDoS_LDAP": ("11:22", "11:32"),
              "DrDoS_MSSQL": ("11:36", "11:45"), "DrDoS_NetBIOS": ("11:50", "12:00"),
              "DrDoS_SNMP": ("12:12", "12:23"), "DrDoS_SSDP": ("12:27", "12:37"), "DrDoS_UDP": ("12:45", "13:09"),
              "UDP-lag": ("13:11", "13:15"), "WebDDoS": ("13:18", "13:29"), "Syn": ("13:29", "13:34"),
              "TFTP": ("13:35", "17:15")},
}
UMBRAL_RAFAGA = 1000                                     # paq/s del atacante para la lista de rafagas
HUECO_RAFAGA  = 60                                       # huecos (s) que se juntan dentro de una rafaga
NO_MEDIR  = ["WebDDoS"]                                  # se describen pero no van a ventanas.csv
TIMEOUT_S = 120                                          # cierre de flujo, como CICFlowMeter
DUP_S     = 0.001                                        # duplicado: igual que el anterior del flujo y a menos de esto
SALIDA    = f"{BASE}/descripcion_ataques"
CHUNK     = 2_000_000
# -----------------------------------------------------------------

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
    frag = []
    for p in glob.glob(os.path.join(BASE, f"PCAP_{dia}", "**", "*"), recursive=True):
        if os.path.isfile(p):
            i = info_pcap(p)
            if i is not None:
                frag.append((i[4], p, i))
    frag.sort(key=lambda x: x[0])
    return frag


def filas_oficiales(dia):
    """Tabla segundo UTC x etiqueta con cuantas filas oficiales empiezan en cada segundo."""
    partes = []
    for f in sorted(glob.glob(os.path.join(BASE, f"CSVs_{dia}", "*.csv"))):
        for ch in pd.read_csv(f, usecols=lambda c: c.strip() in ("Timestamp", "Label"), dtype=str,
                              chunksize=CHUNK, low_memory=False):
            ch.columns = [c.strip() for c in ch.columns]
            ts = pd.to_datetime(ch["Timestamp"].str.strip(), format="ISO8601", errors="coerce")
            seg = (ts - pd.Timedelta(hours=DESFASE_H[dia]) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
            d = pd.DataFrame({"seg": np.floor(seg), "Label": ch["Label"].str.strip()}).dropna()
            partes.append(d.groupby(["seg", "Label"]).size())
    if not partes:
        raise SystemExit(f"ERROR: no hay CSV en {BASE}/CSVs_{dia}")
    c = pd.concat(partes).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    c.index = c.index.astype("int64")
    return c


def recorre(dia, frag):
    """Una pasada por todos los paquetes del dia: flujos (cerrados a los TIMEOUT_S) y contadores por segundo."""
    A = bytes(map(int, ATACANTE.split(".")))
    V = bytes(map(int, VICTIMA[dia].split(".")))
    seg0 = int(frag[0][0])
    nseg = 400000                                     # hasta ~4,6 dias de captura
    att_pk, att_by, tot_pk = [0] * nseg, [0] * nseg, [0] * nseg
    f_t0, f_dur, f_pk, f_by, f_att, f_dup = array("d"), array("d"), array("I"), array("d"), array("b"), array("I")
    flows, cubos = {}, {}
    exp = seg0
    seg_act = seg0
    n = 0
    t = time.time()

    def cierra(f):
        f_t0.append(f[0]); f_dur.append(f[1] - f[0]); f_pk.append(f[2]); f_by.append(f[3]); f_att.append(f[4])
        f_dup.append(f[7])

    for k_fr, (_, ruta, (_, end, nano, link, _)) in enumerate(frag, 1):
        fmt, div = end + "IIII", (1e9 if nano else 1e6)
        if link not in (1, 113, 101, 228, 12):
            raise SystemExit(f"ERROR: tipo de enlace {link} no soportado en {ruta}")
        with open(ruta, "rb", buffering=1 << 22) as fh:
            fh.read(24)
            while True:
                ph = fh.read(16)
                if len(ph) < 16:
                    break
                s, fs, incl, orig = struct.unpack(fmt, ph)
                d = fh.read(incl)
                n += 1
                ts = s + fs / div
                i = s - seg0
                if 0 <= i < nseg:
                    tot_pk[i] += 1
                # --- IPv4 ---
                if link == 1:
                    off, et = 14, d[12:14]
                    while et == b"\x81\x00" and len(d) >= off + 4:
                        et, off = d[off + 2:off + 4], off + 4
                    if et != b"\x08\x00":
                        continue
                elif link == 113:
                    if d[14:16] != b"\x08\x00":
                        continue
                    off = 16
                else:
                    off = 0
                if len(d) < off + 20 or (d[off] >> 4) != 4:
                    continue
                ihl = (d[off] & 0x0F) * 4
                pr = d[off + 9]
                src, dst = d[off + 12:off + 16], d[off + 16:off + 20]
                if pr in (6, 17) and (((d[off + 6] & 0x1F) << 8) | d[off + 7]) == 0 and len(d) >= off + ihl + 4:
                    sp, dp = d[off + ihl:off + ihl + 2], d[off + ihl + 2:off + ihl + 4]
                else:
                    sp = dp = b"\x00\x00"
                a, b = src + sp, dst + dp
                k = bytes([pr]) + (a + b if a <= b else b + a)
                att = 1 if ((src == A and dst == V) or (src == V and dst == A)) else 0
                if att and 0 <= i < nseg:
                    att_pk[i] += 1
                    att_by[i] += orig
                # huella del paquete: longitud IP + IP ID + cabecera de transporte y comienzo de los datos
                sig = d[off + 2:off + 6] + d[off + ihl:off + ihl + 40]
                # --- caducar flujos de hace mas de TIMEOUT_S (para no llenar la memoria) ---
                if s != seg_act:
                    seg_act = s
                    while exp < s - TIMEOUT_S:
                        for kk in cubos.pop(exp, ()):
                            f = flows.get(kk)
                            if f is not None and int(f[0]) == exp:
                                cierra(f)
                                del flows[kk]
                        exp += 1
                # --- flujo: [inicio, ultimo, paquetes, bytes, ataque, huella, origen, duplicados] ---
                f = flows.get(k)
                if f is None or ts - f[0] > TIMEOUT_S:
                    if f is not None:
                        cierra(f)
                    f = [ts, ts, 0, 0, att, sig, src, 0]
                    flows[k] = f
                    cubos.setdefault(s, []).append(k)
                else:
                    if f[5] == sig and f[6] == src and ts - f[1] <= DUP_S:
                        f[7] += 1
                    f[5], f[6] = sig, src
                f[1] = ts
                f[2] += 1
                f[3] += orig
        if k_fr % 50 == 0 or k_fr == len(frag):
            print(f"    {k_fr}/{len(frag)} ficheros, {n:,} paquetes, {len(f_t0) + len(flows):,} flujos "
                  f"({time.time() - t:.0f} s)", flush=True)
    for f in flows.values():
        cierra(f)
    log(f"    {n:,} paquetes leidos en {time.time() - t:.0f} s")
    flujos = pd.DataFrame({"t0": np.frombuffer(f_t0, dtype="f8"), "dur": np.frombuffer(f_dur, dtype="f8"),
                           "pk": np.frombuffer(f_pk, dtype="u4"), "by": np.frombuffer(f_by, dtype="f8"),
                           "att": np.frombuffer(f_att, dtype="i1"), "dup": np.frombuffer(f_dup, dtype="u4")})
    seg = pd.DataFrame({"att_pk": att_pk, "att_by": att_by, "tot_pk": tot_pk})
    return flujos, seg, seg0


def local(t, dia):
    return pd.Timestamp(t, unit="s") + pd.Timedelta(hours=DESFASE_H[dia])


def hora(t, dia):
    return local(t, dia).strftime("%H:%M:%S")


def a_utc(dia, seg0, hms):
    fecha = local(seg0, dia).strftime("%Y-%m-%d")
    return int((pd.Timestamp(f"{fecha} {hms}") - pd.Timedelta(hours=DESFASE_H[dia])
                - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1))


def franjas(dia, seg0):
    """[(etiqueta, t_ini_utc, t_fin_utc)] de FRANJAS, con t_fin exclusivo y sin pisar a la siguiente."""
    v = sorted([(lab, a_utc(dia, seg0, a), a_utc(dia, seg0, b) + 1) for lab, (a, b) in FRANJAS[dia].items()],
               key=lambda x: x[1])
    return [(lab, a, min(b, v[j + 1][1]) if j + 1 < len(v) else b) for j, (lab, a, b) in enumerate(v)]


def tramos(mask, hueco=10):
    """Tramos [i, j) de posiciones True, juntando huecos de hasta 'hueco' posiciones."""
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return []
    cortes = np.nonzero(np.diff(idx) > hueco + 1)[0]
    ini = np.r_[idx[0], idx[cortes + 1]]
    fin = np.r_[idx[cortes], idx[-1]] + 1
    return list(zip(ini, fin))


def figura(dia, perfil, ven, ofi, ruta, desde=None, hasta=None):
    p = perfil.set_index("t_local")
    if desde is not None:
        p = p[(p.index >= desde) & (p.index < hasta)]
    pps = p["att_pk"].resample("10s").sum() / 10
    ofi_l = ofi.copy()
    ofi_l.index = pd.to_datetime(ofi_l.index, unit="s") + pd.Timedelta(hours=DESFASE_H[dia])
    if desde is not None:
        ofi_l = ofi_l[(ofi_l.index >= desde) & (ofi_l.index < hasta)]
    labs = [c for c in ofi.columns if c != "BENIGN"]
    tinta, tinta2, serie = "#0b0b0b", "#52514e", "#2a78d6"
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    fig.patch.set_facecolor("#fcfcfb")
    for ax in (a1, a2):
        ax.set_facecolor("#fcfcfb")
        for k, (lab, a, b) in enumerate(ven):
            x0, x1 = local(a, dia), local(b, dia)
            if desde is not None and (x1 <= desde or x0 >= hasta):
                continue
            ax.axvspan(x0, x1, color="#e4e2dc" if k % 2 == 0 else "#efede8", lw=0, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=tinta2, labelsize=9)
    a1.plot(pps.index, pps.to_numpy(), color=serie, lw=1.2, drawstyle="steps-post")
    a1.set_yscale("symlog", linthresh=10)
    a1.set_ylabel("paquetes/s del atacante (media en 10 s)", color=tinta2, fontsize=10)
    a1.grid(axis="y", color="#e4e2dc", lw=0.6)
    ymax = max(float(pps.max()) if len(pps) else 10, 10)
    for lab, a, b in ven:
        x0, x1 = local(a, dia), local(b, dia)
        if desde is not None and (x1 <= desde or x0 >= hasta):
            continue
        if desde is not None:
            x0, x1 = max(x0, desde), min(x1, hasta)
        a1.text(x0 + (x1 - x0) / 2, ymax * 3, lab, ha="center", va="bottom", rotation=90, fontsize=8, color=tinta)
    a1.set_ylim(0, ymax * 60)
    for y, lab in enumerate(labs):
        x = ofi_l[lab]
        x = x[x > 0]
        if len(x):
            a2.scatter(x.index, np.full(len(x), y), s=4, marker="|", color=serie, lw=0.8)
    a2.set_yticks(range(len(labs)), labs, fontsize=8, color=tinta2)
    a2.set_ylim(-0.7, len(labs) - 0.3)
    a2.set_ylabel("filas oficiales", color=tinta2, fontsize=10)
    a2.set_xlabel("hora local de la captura (bandas grises: franjas de cada ataque)", color=tinta2, fontsize=10)
    if desde is not None:
        a2.set_xlim(desde, hasta)
    a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    fig.suptitle(f"Dia {dia}: trafico del atacante ({ATACANTE} <-> {VICTIMA[dia]}) y franjas de ataque",
                 color=tinta, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def describe(dia):
    log(f"\n================ DIA {dia} (atacante {ATACANTE}, victima {VICTIMA[dia]}) ================")
    frag = ficheros(dia)
    if not frag:
        log(f"  !! no hay PCAP en {BASE}/PCAP_{dia}")
        return [], []
    t = time.time()
    ofi = filas_oficiales(dia)
    log(f"  CSV oficiales leidos en {time.time() - t:.0f} s: {', '.join(c for c in ofi.columns if c != 'BENIGN')}")
    fl, sg, seg0 = recorre(dia, frag)
    ult = seg0 + int(np.nonzero(sg["tot_pk"].to_numpy())[0].max()) + 1
    sg = sg.iloc[:ult - seg0]
    att = sg["att_pk"].to_numpy()
    ven = franjas(dia, seg0)
    falta = [lab for lab in FRANJAS[dia] if lab not in ofi.columns]
    if falta:
        log(f"  !! etiquetas de FRANJAS que no estan en los CSV oficiales: {falta}")
    sobra = [c for c in ofi.columns if c not in FRANJAS[dia] and c != "BENIGN"]
    if sobra:
        log(f"  !! etiquetas de los CSV oficiales que no estan en FRANJAS: {sobra}")

    # rafagas del atacante (de aqui salen las FRANJAS) y en que franja caen
    log(f"  Rafagas del atacante (mas de {UMBRAL_RAFAGA} paq/s, huecos de hasta {HUECO_RAFAGA} s juntados, "
        f"de 20 s o mas):")
    for i, j in tramos(att > UMBRAL_RAFAGA, HUECO_RAFAGA):
        if j - i < 20:
            continue
        cae = [lab for lab, a, b in ven if a - seg0 < j and b - seg0 > i]
        log(f"    {hora(seg0 + i, dia)}-{hora(seg0 + j - 1, dia)} ({j - i:5d} s, {att[i:j].sum():>12,} paquetes, "
            f"mediana {np.median(att[i:j]):>8,.0f} paq/s) -> franja: {', '.join(cae) or 'NINGUNA'}")

    dentro = np.zeros(len(att), dtype=bool)                  # segundos dentro de alguna franja
    for lab, a, b in ven:
        dentro[max(a - seg0, 0):max(min(b, ult) - seg0, 0)] = True

    def fuera(x0, x1):
        """paq/s medio del atacante en los segundos de [x0, x1) que no son de ninguna franja (NaN si hay < 10)."""
        x0, x1 = max(x0, 0), max(min(x1, len(att)), 0)
        m = ~dentro[x0:x1]
        return round(float(att[x0:x1][m].mean()), 1) if m.sum() >= 10 else np.nan

    filas = []
    for lab, a, b in ven:
        i, j = max(a - seg0, 0), max(min(b, ult) - seg0, 0)
        pk = att[i:j]
        by = sg["att_by"].to_numpy()[i:j]
        act = np.nonzero(pk)[0]
        n_ofi = int(ofi[lab].sum()) if lab in ofi.columns else 0
        n_dentro = int(ofi.loc[(ofi.index >= a) & (ofi.index < b), lab].sum()) if n_ofi else 0
        primera = hora(int(ofi.index[ofi[lab].to_numpy() > 0][0]), dia) if n_ofi else ""
        cic = HORARIO_CIC.get(dia, {}).get(lab, ("", ""))
        fila = {"dia": dia, "ataque": lab, "desde": hora(a, dia), "hasta": hora(b - 1, dia), "franja_s": b - a,
                "cic": f"{cic[0]}-{cic[1]}" if cic[0] else "",
                "primera_fila_oficial": primera, "filas_oficiales": n_ofi,
                "pct_filas_oficiales_dentro": round(100 * n_dentro / n_ofi, 1) if n_ofi else np.nan,
                "paq_s_min_antes": fuera(a - seg0 - 60, a - seg0),
                "paq_s_min_despues": fuera(b - seg0, b - seg0 + 60),
                "seg_con_trafico": len(act), "paquetes": int(pk.sum()), "MB": round(by.sum() / 1e6, 1)}
        if len(act) == 0:
            log(f"  !! {lab}: ningun paquete del atacante en su franja")
            filas.append(fila)
            continue
        x = fl[(fl["t0"] >= a) & (fl["t0"] < b)]
        fa = x[x["att"] == 1]
        nuevos_att = np.bincount((fa["t0"].to_numpy() - a).astype(int), minlength=b - a)
        nuevos_tot = np.bincount((x["t0"].to_numpy() - a).astype(int), minlength=b - a)
        abiertos_att = np.convolve(nuevos_att, np.ones(TIMEOUT_S, dtype=int))[:b - a]
        abiertos_tot = np.convolve(nuevos_tot, np.ones(TIMEOUT_S, dtype=int))[:b - a]
        nseg = len(act)
        dur = fa["dur"].to_numpy(dtype=float)
        reales = fa["pk"].to_numpy(dtype=np.int64) - fa["dup"].to_numpy(dtype=np.int64)
        fila.update({
            "Mbit_s_medio": round(by.sum() * 8 / 1e6 / nseg, 2), "Mbit_s_pico": round(by.max() * 8 / 1e6, 2),
            "paq_s_medio": round(pk.sum() / nseg), "paq_s_pico": int(pk.max()),
            "flujos": len(fa),
            "flujos_nuevos_s_medio": round(len(fa) / nseg, 2), "flujos_nuevos_s_pico": int(nuevos_att.max()),
            "abiertos_max_ataque": int(abiertos_att.max()), "abiertos_max_total": int(abiertos_tot.max()),
            "dur_media_s": round(float(dur.mean()), 6) if len(dur) else np.nan,
            "dur_mediana_s": round(float(np.median(dur)), 6) if len(dur) else np.nan,
            "dur_p90_s": round(float(np.percentile(dur, 90)), 6) if len(dur) else np.nan,
            "pct_menos_1ms": round(100 * float((dur < 0.001).mean()), 1) if len(dur) else np.nan,
            "pct_menos_1s": round(100 * float((dur < 1).mean()), 1) if len(dur) else np.nan,
            "paq_flujo_media": round(float(fa["pk"].mean()), 2) if len(fa) else np.nan,
            "paq_flujo_mediana": float(fa["pk"].median()) if len(fa) else np.nan,
            "bytes_flujo_media": round(float(fa["by"].mean())) if len(fa) else np.nan,
            "bytes_flujo_mediana": float(fa["by"].median()) if len(fa) else np.nan,
            "pct_paq_duplicados": round(100 * float(fa["dup"].sum()) / max(float(fa["pk"].sum()), 1), 1),
            "pct_paq_duplicados_fondo": round(100 * float(x.loc[x["att"] == 0, "dup"].sum())
                                              / max(float(x.loc[x["att"] == 0, "pk"].sum()), 1), 1),
            "pct_flujos_1_paquete_real": round(100 * float((reales == 1).mean()), 1) if len(fa) else np.nan,
            "flujos_fondo": int(len(x) - len(fa)),
        })
        filas.append(fila)

    # donde caen las filas oficiales de cada etiqueta
    log("  Donde caen las filas oficiales de cada etiqueta:")
    for c in [c for c in ofi.columns if c != "BENIGN"]:
        n = int(ofi[c].sum())
        rep = sorted([(int(ofi.loc[(ofi.index >= a) & (ofi.index < b), c].sum()), lab) for lab, a, b in ven],
                     reverse=True)
        fuera_n = n - sum(v for v, _ in rep)
        txt = ", ".join(f"{100 * v / n:.1f} % en la franja de {lab}" for v, lab in rep[:2] if v > 0)
        aviso = "" if rep[0][0] > 0 and rep[0][1] == c else "   <-- !!"
        log(f"    {c:14s} {n:>11,} filas: {txt or 'ninguna en franjas'}, {100 * fuera_n / max(n, 1):.1f} % fuera{aviso}")

    # trafico del atacante fuera de todas las franjas
    tot = att.sum()
    log(f"  Trafico del atacante: {tot:,} paquetes; fuera de las franjas: {att[~dentro].sum():,} "
        f"({100 * att[~dentro].sum() / max(tot, 1):.2f} %)")
    tr = [(i, j) for i, j in tramos((~dentro) & (att > UMBRAL_RAFAGA)) if j - i >= 5]
    if tr:
        log(f"  Tramos fuera de franja con mas de {UMBRAL_RAFAGA} paq/s del atacante (huecos de <10 s juntados):")
        for i, j in tr[:30]:
            o = ofi.reindex(range(seg0 + i, seg0 + j), fill_value=0).drop(columns="BENIGN", errors="ignore").sum()
            o = o[o > 0].sort_values(ascending=False)
            log(f"    {hora(seg0 + i, dia)}-{hora(seg0 + j, dia)} ({j - i} s): {att[i:j].sum():,} paquetes, "
                f"{att[i:j].mean():,.0f} paq/s; filas oficiales: "
                f"{', '.join(f'{k} {int(v):,}' for k, v in o.head(3).items()) or 'ninguna'}")
        if len(tr) > 30:
            log(f"    ... y {len(tr) - 30} tramos mas")
    else:
        log(f"  Ningun tramo fuera de franja con mas de {UMBRAL_RAFAGA} paq/s del atacante")

    # perfil por segundo y figuras
    perfil = pd.DataFrame({"seg_utc": np.arange(seg0, ult), "att_pk": att,
                           "att_Mbit": sg["att_by"].to_numpy() * 8 / 1e6, "tot_pk": sg["tot_pk"].to_numpy()})
    perfil.insert(1, "t_local", pd.to_datetime(perfil["seg_utc"], unit="s") + pd.Timedelta(hours=DESFASE_H[dia]))
    o = ofi.reindex(perfil["seg_utc"], fill_value=0)
    o.columns = [f"filas_{c}" for c in o.columns]
    perfil = pd.concat([perfil, o.reset_index(drop=True)], axis=1)
    perfil.drop(columns="t_local").assign(hora_local=perfil["t_local"].dt.strftime("%H:%M:%S")).to_csv(
        os.path.join(SALIDA, f"perfil_{dia}.csv"), index=False)
    ofi_fig = ofi.drop(columns="BENIGN", errors="ignore")
    figura(dia, perfil, ven, ofi_fig, os.path.join(SALIDA, f"perfil_{dia}.png"))
    z0 = local(ven[0][1], dia) - pd.Timedelta(minutes=10)
    z1 = local(ven[-1][1], dia) + pd.Timedelta(minutes=10)
    figura(dia, perfil, ven, ofi_fig, os.path.join(SALIDA, f"perfil_{dia}_zoom.png"), z0, z1)
    vent = [{"dia": dia, "ataque": lab, "t_ini_utc": a, "t_fin_utc": b} for lab, a, b in ven if lab not in NO_MEDIR]
    return filas, vent


def main():
    global _LOG
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "describe_ataques.txt"), "w", encoding="utf-8")
    log(f"paso1_describe_ataques.py v1.3  ({time.strftime('%Y-%m-%d %H:%M')})")
    filas, vent = [], []
    for dia in DIAS:
        f, v = describe(dia)
        filas += f
        vent += v
    r = pd.DataFrame(filas)
    for c in ("filas_oficiales", "seg_con_trafico", "paquetes", "paq_s_medio", "paq_s_pico", "flujos",
              "flujos_nuevos_s_pico", "abiertos_max_ataque", "abiertos_max_total", "flujos_fondo"):
        if c in r:
            r[c] = r[c].astype("Int64")
    r.to_csv(os.path.join(SALIDA, "ataques.csv"), index=False)
    pd.DataFrame(vent).to_csv(os.path.join(SALIDA, "ventanas.csv"), index=False)
    bloques = [("Franjas y comprobacion", ["desde", "hasta", "franja_s", "cic", "primera_fila_oficial",
                                           "pct_filas_oficiales_dentro", "paq_s_min_antes", "paq_s_medio",
                                           "paq_s_min_despues"]),
               ("Cuando y cuanto", ["desde", "hasta", "seg_con_trafico", "paquetes", "MB",
                                    "Mbit_s_medio", "Mbit_s_pico", "paq_s_medio", "paq_s_pico"]),
               ("Flujos de ataque", ["flujos", "flujos_nuevos_s_medio", "flujos_nuevos_s_pico",
                                     "abiertos_max_ataque", "abiertos_max_total"]),
               ("Tamano de un flujo de ataque", ["dur_media_s", "dur_mediana_s", "dur_p90_s", "pct_menos_1ms",
                                                 "pct_menos_1s", "paq_flujo_media", "paq_flujo_mediana",
                                                 "bytes_flujo_media", "bytes_flujo_mediana"]),
               ("Duplicados", ["paquetes", "pct_paq_duplicados", "pct_flujos_1_paquete_real",
                               "pct_paq_duplicados_fondo"])]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for titulo, cols in bloques:
            log(f"\n---- {titulo} ----")
            log(r[["dia", "ataque"] + [c for c in cols if c in r.columns]].to_string(index=False))
    log("\n(paq_s_min_antes/despues = paquetes/s del atacante el minuto antes y despues de la franja, sin contar "
        "segundos de otras franjas (vacio si la de al lado esta pegada); si se parecen a paq_s_medio, el ataque se "
        "sale de la franja. abiertos_max = flujos que empiezan en la franja y "
        f"estan abiertos a la vez como maximo, contando cada flujo desde su inicio hasta {TIMEOUT_S} s despues; "
        "'_total' incluye el trafico de fondo. pct_flujos_1_paquete_real = flujos que, quitando duplicados, son "
        "un solo paquete; _fondo = lo mismo en el trafico que no es del atacante. Duraciones en s.)")
    log(f"\n[+] Resultados en {SALIDA}/ (ataques.csv, ventanas.csv, perfil_<dia>.csv/.png/_zoom.png, "
        "describe_ataques.txt)")
    _LOG.close()


if __name__ == "__main__":
    main()
