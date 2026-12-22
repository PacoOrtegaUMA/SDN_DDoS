#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# pasoB1_dataset_openflow.py
# v1.13  (2026-12-22)
#
# Paso B1 (primer paso del metodo propuesto): crea su dataset (las 12 variables de contador de
# OpenFlow 1.3, tabla de features del paper) emulando offline, a partir de los
# PCAP de CIC-DDoS2019, lo que veria el controlador con cada tiempo de muestreo
# X de XS, todos en una sola pasada por los PCAP (una tabla de switch por X), y
# pensado para que el modelo aprenda a reconocer un ataque en los K primeros
# sondeos, que es cuando hay que mitigarlo. Cada paquete IPv4 (sin los
# duplicados de la captura: mismo paquete a menos de DUP_S, sin mirar MAC ni
# TTL) cae en la regla (in_port, ipv4_dst, ip_proto); no se usan IP ni puertos
# de origen ni puertos de destino, porque en CIC los puertos son aleatorios. El
# in_port sale de la MAC de origen (cada MAC es una boca del switch: todo lo que
# viene de fuera, atacante incluido, llega con la MAC del cortafuegos); si la
# captura no tiene cabecera Ethernet, de la IP (cada IP de RED_INTERNA es una
# boca y el resto, "fuera"). La regla la instala el primer paquete que no tiene
# regla (ese paquete va al controlador y no cuenta, salvo CUENTA_PRIMERO) y
# caduca cuando pasa IDLE_X*X segundos sin paquetes de ida (idle_timeout; con
# TIMEOUT_ENTERO se redondea hacia arriba a segundos enteros, como exige
# OpenFlow; HARD_X*X de hard_timeout si HARD_X > 0); al caducar, el siguiente
# paquete instala otra con los contadores a cero. El contador "backward" de la
# regla son los paquetes de ipv4_dst con ese protocolo que salen por ese
# in_port (segun la MAC de destino) mientras la regla vive. Bytes = trama
# entera, como cuenta OpenFlow. Cada X segundos se leen todas las reglas vivas
# y se calculan las 12 variables, acumuladas desde que se instalo la regla,
# tal cual la tabla del paper: una fila por regla y sondeo. Como un ataque es
# casi siempre una sola regla que vive todo el ataque, ademas de las reglas
# reales se simulan "arranques": dentro de cada franja, cada ARRANQUE_CADA*X
# segundos el siguiente paquete del atacante instala una copia de su regla
# (que cuenta todo lo que casa con ella, fondo incluido) y se sondea solo K
# veces; en el switch no cambia nada, es una forma de tener muchas muestras de
# "principio de ataque". Etiqueta de cada fila: el ataque Y si el sondeo cae en
# la franja de Y (descripcion_ataques/ventanas.csv, sin las de SIN_ATAQUE), la
# regla es del protocolo de Y (PROTO_ATAQUE; UDP si no se dice), ha visto
# paquetes del atacante desde el sondeo anterior y al menos FRAC_ATAQUE de sus
# paquetes de ida son del atacante; BENIGN si contando ida y vuelta menos de
# FRAC_BENIGNO de sus paquetes son del atacante y la regla no va hacia el
# atacante; y "AMBIGUO" el resto (el SSH y los escaneos del atacante, las
# franjas sin ataque, lo que queda al acabar el ataque y todas las reglas con
# destino el atacante, que son lo que la victima le contesta: respuestas, RST
# o ICMP de puerto inalcanzable a sus paquetes UDP). Cada fila
# lleva su regla (regla_id), si es real o simulada (arranque), cuantas veces se
# ha sondeado la regla (sondeo_n) y, si es de ataque, cuantos sondeos lleva ese
# ataque en esa regla (sondeo_ataque, que vuelve a 1 si la regla pasa de un
# ataque a otro sin caducar). Por cada X escribe todas las filas de
# cada dia y los conjuntos para entrenar y evaluar (train = dia 2, test = dia 1): de
# ataque solo las filas con sondeo_ataque <= K (reglas reales y simuladas) y de
# benigno las reglas reales de cualquier edad (un falso positivo en el minuto
# 10 de una regla buena tambien bloquea); multiclase con hasta N filas por
# clase de TAXONOMIA y binario con hasta N de ataque, y en los dos hasta
# N_BENIGNO benignas al azar en todo el dia (muchas, para que salgan los tipos
# de trafico bueno poco frecuentes). Ataques mas lentos: en cada dia de
# DILUIR, cada arranque simulado se repite ademas con cada fraccion f de ese
# dia: esa copia solo cuenta cada paquete del atacante (y cada respuesta hacia
# el atacante) con probabilidad f, el resto del trafico entero, como si el
# ataque fuera f veces mas lento; sus K sondeos van a X<x>/diluidos_<dia>.csv
# con la etiqueta del ataque y la fraccion. Los del dia de test los usa pasoB4
# para ver hasta que tasa se mitiga; los del dia de train (con otras
# fracciones, para no entrenar justo con las del test) van a train_dil_bin.csv
# y train_dil_multi.csv, que son exactamente las filas del train normal mas
# hasta N_DIL sondeos diluidos (por clase en multiclase, en total en binario),
# solo los que tienen al menos MIN_PAQ_DIL paquetes del atacante y FRAC_ATAQUE
# de su ida (con menos, no hay ataque que ver y se le ensenaria al modelo a
# marcar reglas vacias), mas, con BENIGNO_DIL, filas buenas que no estaban en
# el train normal, las justas para que la proporcion buenas/ataque sea la
# misma. Con SOLO_CONJUNTOS no lee los PCAP: rehace los conjuntos con los
# contadores_<dia>.csv y diluidos_<dia>.csv que ya estan escritos.
# El multiclase tiene 4 clases segun el trafico real de las capturas
# (TAXONOMIA_MULTI, igual que paso2_crea_dataset.py): benigno, reflexion (todas
# las DrDoS, que son UDP), exploit-tcp (Syn) y exploit-udp (UDP, UDP-lag); con
# GUARDA_MULTI_CIC se guarda ademas el multiclase con las clases de CIC
# (TAXONOMIA) en *_multi_cic.csv. Con VENTANA = True las 12 variables se
# calculan con lo que ha pasado en la regla desde el sondeo anterior
# (incrementos de los contadores de ida y de vuelta; Flow Duration = tiempo
# desde el sondeo anterior, o desde que se instalo si es el primero) en lugar de
# acumuladas desde la instalacion, como controlador_ddos.py con VENTANA = 1, y
# las fracciones del atacante que deciden la etiqueta tambien son las del
# periodo; escribe en dataset_openflow_ventana y necesita una pasada por los
# PCAP (SOLO_CONJUNTOS = False). El metodo del paper es VENTANA = False.
#
# Lee:     PCAP_<dia>, descripcion_ataques/ventanas.csv
# Escribe: SALIDA/X<x>/contadores_<dia>.csv (todas las filas), X<x>/diluidos_<dia>.csv,
#          SALIDA/X<x>/train_bin.csv, train_dil_bin.csv, train_dil_multi.csv,
#          train_multi.csv, test_bin.csv, test_multi.csv; SALIDA/puertos_<dia>.csv (MAC
#          de cada in_port y sus IP de origen) y SALIDA/pasoB1.txt
# Uso:     python3 pasoB1_dataset_openflow.py   (una pasada por los PCAP de cada dia; con
#          SOLO_CONJUNTOS = True, solo los conjuntos, en unos minutos)
# =============================================================

import os
import re
import csv
import glob
import math
import random
import time
import struct
import socket
import filecmp
import numpy as np
import pandas as pd

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE        = AQUI                                    # carpeta de este script
VENTANAS    = f"{BASE}/descripcion_ataques/ventanas.csv"       # franjas del paso 1
VENTANA     = False                  # variables del ultimo periodo (True) o acumuladas desde la instalacion (False, el metodo del paper)
SALIDA      = f"{BASE}/dataset_openflow" + ("_ventana" if VENTANA else "")
DIAS        = {"01_12": "train", "03_11": "test"}
DESFASE_H   = {"01_12": -4, "03_11": -3}                       # hora local de la captura - UTC
ATACANTE    = "172.16.0.5"
SIN_ATAQUE  = {"01_12": ["WebDDoS"], "03_11": ["Portmap", "UDPLag"]}   # franjas sin trafico de ataque
PROTO_ATAQUE = {"Syn": 6}            # protocolo IP de cada ataque; los que no estan, UDP (17)
XS          = [0.1, 0.5, 1, 1.5, 2, 3, 5]  # tiempos de muestreo X a probar (s); cada uno, su tabla y sus CSV
K           = 5                      # sondeos que tiene el controlador para decidir
IDLE_X      = 3                      # idle_timeout = IDLE_X * X segundos; 0 = sin
HARD_X      = 0                      # hard_timeout = HARD_X * X segundos; 0 = sin
TIMEOUT_ENTERO = True                # OpenFlow solo admite timeouts en segundos enteros: se redondea hacia arriba
ARRANQUE_CADA = 5                    # un arranque simulado cada ARRANQUE_CADA * X segundos dentro de cada franja
CUENTA_PRIMERO = False               # el paquete que instala la regla va al controlador: no cuenta
DUR_MIN_S   = 0.001                  # las tasas se dividen por max(Flow Duration, esto)
FRAC_ATAQUE = 0.5                    # fraccion de paquetes de ida del atacante para ser ataque
FRAC_BENIGNO = 0.05                  # benigno: menos de esto del atacante contando ida y vuelta
PUERTO_POR  = "mac"                  # "mac" (MAC de origen) o "ip" (IP de RED_INTERNA o "fuera")
RED_INTERNA = "192.168.50."
DUP_S       = 0.001                  # duplicado de captura: mismo paquete a menos de esto
N           = 25000                  # filas de ataque por clase (maximo) en train/test
N_BENIGNO   = 25000                  # filas benignas (maximo) en train/test, en binario y en multiclase
DILUIR      = {"01_12": [0.3, 0.03, 0.003],     # fracciones de paquetes del atacante en los arranques
               "03_11": [1, 0.1, 0.01, 0.001]}   # diluidos de cada dia ({} = no se hacen)
MIN_PAQ_DIL = 3                      # paquetes del atacante para que un sondeo diluido entre en train_dil
N_DIL       = 25000                  # sondeos diluidos (maximo) en train_dil: por clase en multi, en total en bin
BENIGNO_DIL = True                   # train_dil lleva ademas buenas nuevas para mantener la proporcion buenas/ataque
SOLO_CONJUNTOS = False               # True: no lee los PCAP; rehace los conjuntos con los contadores_ y diluidos_ ya escritos
                                     # (la primera vez con VENTANA tiene que ser False)
GUARDA_MULTI_CIC = True              # guarda tambien el multiclase con las clases de CIC en *_multi_cic.csv
SEMILLA     = 42
TAXONOMIA   = {                      # clases de CIC, igual que paso2_crea_dataset.py (solo para *_multi_cic.csv)
    "benigno":          ["BENIGN"],
    "reflexion-tcp":    ["MSSQL", "SSDP"],
    "reflexion-tcpudp": ["DNS", "LDAP", "NetBIOS", "SNMP", "Portmap"],
    "reflexion-udp":    ["NTP", "TFTP", "CharGen"],
    "exploit-tcp":      ["Syn"],
    "exploit-udp":      ["UDP", "UDP-lag"],
}
TAXONOMIA_MULTI = {                  # clases del multiclase, igual que paso2_crea_dataset.py
    "benigno":     ["BENIGN"],
    "reflexion":   ["MSSQL", "SSDP", "DNS", "LDAP", "NetBIOS", "SNMP", "Portmap", "NTP", "TFTP", "CharGen"],
    "exploit-tcp": ["Syn"],
    "exploit-udp": ["UDP", "UDP-lag"],
}
# -----------------------------------------------------------------

FEATS = ["ip_proto", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
         "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytes/s", "Flow Packets/s",
         "Fwd Packets/s", "Bwd Packets/s", "Average Packet Size", "Down/Up Ratio"]
INFO = ["dia", "t_utc", "Timestamp", "in_port", "Dst IP", "t_instalada_utc", "arranque", "regla_id", "sondeo_n",
        "sondeo_ataque", "paq_atacante", "frac_atacante", "frac_atacante_par"]
AMBIGUO = "AMBIGUO"
# campos de cada regla
T_INS, T_ULT, PK, BY, ATT, ATT_ANT, BPK, BBY, BATT, NPOLL, PATA, RID, LAB = range(13)
FRAC, FI = 13, 14                     # solo en los arranques diluidos: fraccion y franja
_LOG = None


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


def nombre_x(x):
    return f"X{x:g}"


def info_pcap(path):
    """(endian, nano, linktype, t_primer_paquete) o None si no es pcap clasico."""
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
    return end, nano, link, s + fr / (1e9 if nano else 1e6)


def ficheros(dia):
    frag = []
    for p in glob.glob(os.path.join(BASE, f"PCAP_{dia}", "**", "*"), recursive=True):
        if os.path.isfile(p):
            i = info_pcap(p)
            if i is not None:
                frag.append((i[3], p, i))
    if not frag:
        raise SystemExit(f"ERROR: no hay PCAP en {BASE}/PCAP_{dia}")
    frag.sort(key=lambda x: x[0])
    return frag


def franjas(dia):
    """[(etiqueta, a, b)] en UTC (b exclusivo) de los ataques del dia, sin los de SIN_ATAQUE."""
    v = pd.read_csv(VENTANAS, dtype={"dia": str})
    v = v[(v["dia"] == dia) & ~v["ataque"].isin(SIN_ATAQUE.get(dia, []))]
    fr = [(r.ataque, float(r.t_ini_utc), float(r.t_fin_utc)) for r in v.itertuples()]
    sin = [x[0] for x in fr if _CLASE.get(norm(x[0])) is None]
    if sin:
        raise SystemExit(f"ERROR: ataques sin clase en TAXONOMIA: {sin}")
    return fr

def mac_txt(m):
    return ":".join(f"{b:02x}" for b in m)


def segundos(f, x):
    if not f:
        return 0
    v = f * x
    return math.ceil(v - 1e-9) if TIMEOUT_ENTERO else v


class Tabla:
    """Tabla del switch para un tiempo de muestreo x: sondeo cada x, reglas reales y arranques simulados."""

    def __init__(self, x, dia, ruta, fr, ip_txt, ruta_dil=None):
        self.x, self.dia, self.ip_txt = x, dia, ip_txt
        self.A = socket.inet_aton(ATACANTE)
        self.idle, self.hard = segundos(IDLE_X, x), segundos(HARD_X, x)
        self.E = {}             # reglas reales: (in_port, ipv4_dst, proto) -> regla
        self.S = {}             # arranques simulados: (in_port, ipv4_dst, proto) -> [regla, ...]
        self.k = None           # numero del proximo sondeo: t = k * x
        self.t_prox = None
        self.fr = [(lab, a, b + x, pr) for lab, a, b, pr in fr]   # sondeos que ven la franja
        self.t_arr = [a for _, a, _, _ in fr]                      # proximo arranque simulado de cada franja
        self.paso_arr = ARRANQUE_CADA * x
        self.nid = 0
        self.ant = {}           # VENTANA: regla_id -> (t, PK, BY, BPK, BBY, ATT, BATT) en su sondeo anterior
        self.fh = open(ruta, "w", newline="")
        self.w = csv.writer(self.fh)
        self.w.writerow(INFO + FEATS + ["Label"])
        self.filas = self.vivas_max = self.instaladas = self.simuladas = 0
        self.cuenta = {}
        self.D = {}             # arranques diluidos: (in_port, ipv4_dst, proto) -> [regla + [fraccion, franja], ...]
        self.fracs = list(DILUIR.get(dia, [])) if ruta_dil else []
        self.fd = self.wd = None
        self.diluidos = self.filas_dil = 0
        if ruta_dil:
            self.fd = open(ruta_dil, "w", newline="")
            self.wd = csv.writer(self.fd)
            self.wd.writerow(INFO + ["fraccion"] + FEATS + ["Label"])

    def valores(self, tp, e):
        """(fp, fb, bp, bb, att, batt, dur) de la fila: acumulados desde la instalacion o, con VENTANA,
        desde el sondeo anterior de la regla."""
        if not VENTANA:
            return e[PK], e[BY], e[BPK], e[BBY], e[ATT], e[BATT], tp - e[T_INS]
        a = self.ant.get(e[RID])
        if a is None:
            a = (e[T_INS], 0, 0, 0, 0, 0, 0)
        self.ant[e[RID]] = (tp, e[PK], e[BY], e[BPK], e[BBY], e[ATT], e[BATT])
        return (e[PK] - a[1], e[BY] - a[2], e[BPK] - a[3], e[BBY] - a[4], e[ATT] - a[5], e[BATT] - a[6],
                tp - a[0])

    def olvida(self, e):
        self.ant.pop(e[RID], None)

    def caducada(self, e, t):
        return (self.idle and t - e[T_ULT] >= self.idle) or (self.hard and t - e[T_INS] >= self.hard)

    def nueva(self, ts, c1, orig, att):
        self.nid += 1
        return [ts, ts, c1, c1 * orig, c1 * att, 0, 0, 0, 0, 0, 0, self.nid, None]

    def arranca(self, fi, ts, k, c1, orig, att, recien):
        """Arranque simulado en la franja fi (toca: ts >= t_arr[fi]); si este mismo paquete acaba de instalar
        la regla real, el arranque simulado seria identico y no se crea."""
        if not recien:
            self.S.setdefault(k, []).append(self.nueva(ts, c1, orig, att))
            self.simuladas += 1
        for f in self.fracs:                                         # sus copias diluidas (tambien en el arranque real)
            self.D.setdefault(k, []).append(self.nueva(ts, c1, orig, att) + [f, fi])
            self.diluidos += 1
        while self.t_arr[fi] <= ts:
            self.t_arr[fi] += self.paso_arr

    def avanza(self, ts):
        if self.k is None:
            self.k = int(ts // self.x) + 1
            self.t_prox = self.k * self.x
        while ts >= self.t_prox:
            self.sondea(self.t_prox)
            self.k += 1
            self.t_prox = self.k * self.x

    def fila(self, tp, hora, k, e, origen):
        fp, fb, bp, bb, att, batt, dur = self.valores(tp, e)
        dd = max(dur, DUR_MIN_S)
        att_int = e[ATT] - e[ATT_ANT]
        e[ATT_ANT] = e[ATT]
        tot = fp + bp
        frac = att / fp if fp else 0.0
        frac_par = (att + batt) / tot if tot else 0.0
        lab = None
        for nom, a, b, pr in self.fr:
            if a < tp < b and k[2] == pr and att_int > 0:
                lab = nom if frac >= FRAC_ATAQUE else AMBIGUO
                break
        if lab is None:
            lab = AMBIGUO if frac_par >= FRAC_BENIGNO or k[1] == self.A else "BENIGN"
        e[NPOLL] += 1
        s_at = 0
        if lab not in ("BENIGN", AMBIGUO):
            if e[LAB] != lab:                                        # empieza otro ataque en esta regla
                e[LAB], e[PATA] = lab, 0
            e[PATA] += 1
            s_at = e[PATA]
        c = (origen, lab)
        self.cuenta[c] = self.cuenta.get(c, 0) + 1
        self.w.writerow([self.dia, f"{tp:.3f}", hora, k[0], self.ip_txt(k[1]), f"{e[T_INS]:.6f}", origen, e[RID],
                         e[NPOLL], s_at, att, f"{frac:.4f}", f"{frac_par:.4f}",
                         k[2], f"{dur:.6f}", fp, bp, fb, bb, f"{(fb + bb) / dd:.6g}", f"{tot / dd:.6g}",
                         f"{fp / dd:.6g}", f"{bp / dd:.6g}", f"{(fb + bb) / tot if tot else 0:.6g}",
                         f"{bp / max(1, fp):.6g}", lab])
        self.filas += 1

    def fila_diluida(self, tp, hora, k, e):
        """Fila de un arranque diluido: etiqueta del ataque de su franja y sondeo_ataque = sondeos de la regla."""
        fp, fb, bp, bb, att, batt, dur = self.valores(tp, e)
        dd = max(dur, DUR_MIN_S)
        tot = fp + bp
        frac = att / fp if fp else 0.0
        frac_par = (att + batt) / tot if tot else 0.0
        e[NPOLL] += 1
        self.wd.writerow([self.dia, f"{tp:.3f}", hora, k[0], self.ip_txt(k[1]), f"{e[T_INS]:.6f}", "diluido", e[RID],
                          e[NPOLL], e[NPOLL], att, f"{frac:.4f}", f"{frac_par:.4f}", e[FRAC],
                          k[2], f"{dur:.6f}", fp, bp, fb, bb, f"{(fb + bb) / dd:.6g}", f"{tot / dd:.6g}",
                          f"{fp / dd:.6g}", f"{bp / dd:.6g}", f"{(fb + bb) / tot if tot else 0:.6g}",
                          f"{bp / max(1, fp):.6g}", self.fr[e[FI]][0]])
        self.filas_dil += 1

    def sondea(self, tp):
        E = self.E
        for k in [k for k, e in E.items() if self.caducada(e, tp)]:
            self.olvida(E[k])
            del E[k]
        self.vivas_max = max(self.vivas_max, len(E))
        hora = (pd.Timestamp(tp, unit="s") + pd.Timedelta(hours=DESFASE_H[self.dia])).strftime(
            "%Y-%m-%d %H:%M:%S.%f")[:-3]
        for k, e in E.items():
            self.fila(tp, hora, k, e, "real")
        for k in list(self.S):
            quedan = []
            for e in self.S[k]:
                if self.caducada(e, tp):
                    self.olvida(e)
                    continue
                self.fila(tp, hora, k, e, "simulado")
                if e[NPOLL] < K:
                    quedan.append(e)
                else:
                    self.olvida(e)
            if quedan:
                self.S[k] = quedan
            else:
                del self.S[k]
        for k in list(self.D):
            quedan = []
            for e in self.D[k]:
                _, a, b, _ = self.fr[e[FI]]
                if self.caducada(e, tp) or not (a < tp < b):         # caducada o ya acabo el ataque
                    self.olvida(e)
                    continue
                self.fila_diluida(tp, hora, k, e)
                if e[NPOLL] < K:
                    quedan.append(e)
                else:
                    self.olvida(e)
            if quedan:
                self.D[k] = quedan
            else:
                del self.D[k]

    def cierra(self):
        if self.t_prox is not None:
            self.sondea(self.t_prox)                                 # ultimo sondeo
        self.fh.close()
        if self.fd:
            self.fd.close()


def recorre(dia, frag, fr):
    """Una pasada por los paquetes del dia; cada tabla (una por X) escribe una fila por regla y sondeo."""
    A = socket.inet_aton(ATACANTE)
    RI = RED_INTERNA.encode()
    links = {i[2] for _, _, i in frag}
    modo = PUERTO_POR
    if modo == "mac" and links != {1}:
        log(f"!!  La captura no es Ethernet (linktype {sorted(links)}): el in_port sale de la IP (PUERTO_POR='ip')")
        modo = "ip"
    puertos, info_p, ips_txt = {}, {}, {}         # clave (MAC o IP) -> boca; boca -> [clave, paquetes, IPs]

    def ip_txt(b):
        s = ips_txt.get(b)
        if s is None:
            s = ips_txt[b] = socket.inet_ntoa(b)
        return s

    frp = [(lab, a, b, PROTO_ATAQUE.get(lab, 17)) for lab, a, b in fr]
    tablas = []
    for x in XS:
        os.makedirs(os.path.join(SALIDA, nombre_x(x)), exist_ok=True)
        dil = os.path.join(SALIDA, nombre_x(x), f"diluidos_{dia}.csv") if DILUIR.get(dia) else None
        tablas.append(Tabla(x, dia, os.path.join(SALIDA, nombre_x(x), f"contadores_{dia}.csv"), frp, ip_txt, dil))
    rnd = random.Random(SEMILLA)                              # que paquetes del atacante quedan en los diluidos
    c1 = 1 if CUENTA_PRIMERO else 0
    n = ndup = nno = 0
    sig_act, sig_ant, seg_sig = {}, {}, None
    fr_a, fr_b, fr_i = 0.0, -1.0, -1                          # franja del ultimo paquete del atacante
    t = time.time()
    for k_fr, (_, ruta, (end, nano, link, _)) in enumerate(frag, 1):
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
                for tb in tablas:                                    # sondeos pendientes antes de este paquete
                    if tb.t_prox is None or ts >= tb.t_prox:
                        tb.avanza(ts)
                dmac = None
                if link == 1:
                    off, et = 14, d[12:14]
                    while et == b"\x81\x00" and len(d) >= off + 4:
                        et, off = d[off + 2:off + 4], off + 4
                    if et != b"\x08\x00":
                        nno += 1
                        continue
                    dmac, smac = d[0:6], d[6:12]
                elif link == 113:
                    if d[14:16] != b"\x08\x00":
                        nno += 1
                        continue
                    off = 16
                else:
                    off = 0
                if len(d) < off + 20 or (d[off] >> 4) != 4:
                    nno += 1
                    continue
                ihl = (d[off] & 0x0F) * 4
                pr = d[off + 9]
                src, dst = d[off + 12:off + 16], d[off + 16:off + 20]
                # --- duplicados de la captura: longitud IP, IP ID, IPs y cabecera de transporte (sin MAC ni TTL) ---
                if s != seg_sig:
                    sig_ant = sig_act if seg_sig is not None and s == seg_sig + 1 else {}
                    sig_act, seg_sig = {}, s
                sig = d[off + 2:off + 6] + d[off + 12:off + 20] + d[off + ihl:off + ihl + 40]
                t0 = sig_act.get(sig)
                if t0 is None:
                    t0 = sig_ant.get(sig)
                if t0 is not None and ts - t0 <= DUP_S:
                    ndup += 1
                    continue
                sig_act[sig] = ts
                # --- bocas de entrada y salida ---
                clave = smac if modo == "mac" else (src if src.startswith(RI) else b"fuera")
                pin = puertos.get(clave)
                if pin is None:
                    pin = puertos[clave] = len(puertos) + 1
                    info_p[pin] = [clave, 0, set()]
                ip_ = info_p[pin]
                ip_[1] += 1
                if len(ip_[2]) < 5000:
                    ip_[2].add(src)
                if modo == "mac":
                    pout = puertos.get(dmac) if not (dmac[0] & 1) else None
                else:
                    pout = puertos.get(dst if dst.startswith(RI) else b"fuera")
                k = (pin, dst, pr)
                kb = (pout, src, pr) if pout is not None else None   # regla de la que este paquete es la vuelta
                att = 1 if src == A else 0
                u = None                                              # sorteo de este paquete para los diluidos
                fi = -1                                               # franja de ataque de este paquete del atacante
                if att:
                    if not (fr_a <= ts < fr_b):
                        fr_a, fr_b, fr_i = 0.0, -1.0, -1
                        for i, (_, a, b, _) in enumerate(frp):
                            if a <= ts < b:
                                fr_a, fr_b, fr_i = a, b, i
                                break
                    if fr_i >= 0 and frp[fr_i][3] == pr:
                        fi = fr_i
                # --- reglas (in_port, ipv4_dst, ip_proto) de cada tabla ---
                for tb in tablas:
                    E, idle, hard = tb.E, tb.idle, tb.hard
                    e = E.get(k)
                    recien = e is None or (idle and ts - e[T_ULT] >= idle) or (hard and ts - e[T_INS] >= hard)
                    if recien:
                        if e is not None:
                            tb.olvida(e)
                        E[k] = tb.nueva(ts, c1, orig, att)
                        tb.instaladas += 1
                    else:
                        e[T_ULT] = ts
                        e[PK] += 1
                        e[BY] += orig
                        e[ATT] += att
                    if kb is not None:
                        eb = E.get(kb)
                        if eb is not None and not ((idle and ts - eb[T_ULT] >= idle) or (hard and ts - eb[T_INS] >= hard)):
                            eb[BPK] += 1
                            eb[BBY] += orig
                            eb[BATT] += att
                    S = tb.S
                    if S:                                             # arranques simulados vivos
                        for e in S.get(k, ()):
                            if not ((idle and ts - e[T_ULT] >= idle) or (hard and ts - e[T_INS] >= hard)):
                                e[T_ULT] = ts
                                e[PK] += 1
                                e[BY] += orig
                                e[ATT] += att
                        if kb is not None:
                            for e in S.get(kb, ()):
                                if not ((idle and ts - e[T_ULT] >= idle) or (hard and ts - e[T_INS] >= hard)):
                                    e[BPK] += 1
                                    e[BBY] += orig
                                    e[BATT] += att
                    D = tb.D
                    if D:                                             # arranques diluidos vivos
                        lst = D.get(k)
                        if lst:
                            if att and u is None:
                                u = rnd.random()
                            for e in lst:
                                if (not att or u < e[FRAC]) and not (
                                        (idle and ts - e[T_ULT] >= idle) or (hard and ts - e[T_INS] >= hard)):
                                    e[T_ULT] = ts
                                    e[PK] += 1
                                    e[BY] += orig
                                    e[ATT] += att
                        if kb is not None:
                            lst = D.get(kb)
                            if lst:
                                al_atacante = dst == A
                                if al_atacante and u is None:
                                    u = rnd.random()
                                for e in lst:
                                    if (not al_atacante or u < e[FRAC]) and not (
                                            (idle and ts - e[T_ULT] >= idle) or (hard and ts - e[T_INS] >= hard)):
                                        e[BPK] += 1
                                        e[BBY] += orig
                                        e[BATT] += att
                    if fi >= 0 and ts >= tb.t_arr[fi]:
                        tb.arranca(fi, ts, k, c1, orig, att, recien)
        if k_fr % 50 == 0 or k_fr == len(frag):
            print(f"    {k_fr}/{len(frag)} ficheros, {n:,} paquetes, filas "
                  + ", ".join(f"{nombre_x(tb.x)} {tb.filas:,}" for tb in tablas) + f" ({time.time() - t:.0f} s)",
                  flush=True)
    for tb in tablas:
        tb.cierra()
    log(f"    {n:,} paquetes leidos en {time.time() - t:.0f} s: {ndup:,} duplicados de captura quitados "
        f"({100 * ndup / max(n, 1):.1f} %), {nno:,} no IPv4; in_port por {modo}")
    for tb in tablas:
        if tb.fracs:
            log(f"    {nombre_x(tb.x)}: {tb.diluidos:,} arranques diluidos ({len(tb.fracs)} fracciones {tb.fracs}), "
                f"{tb.filas_dil:,} filas en diluidos_{dia}.csv")
    for tb in tablas:
        r = sum(v for (o, _), v in tb.cuenta.items() if o == "real")
        log(f"    {nombre_x(tb.x)} (idle {tb.idle:g} s, hard {tb.hard:g} s): {tb.instaladas:,} reglas reales "
            f"(hasta {tb.vivas_max:,} vivas a la vez), {tb.simuladas:,} arranques simulados; {tb.filas:,} filas, "
            f"{r:,} de reglas reales: "
            + ", ".join(f"{lab} {v:,}" for (o, lab), v in sorted(tb.cuenta.items(), key=lambda z: -z[1]) if o == "real"))
    p = []
    for num, (clave, pk, ips) in info_p.items():
        ej = sorted(socket.inet_ntoa(z) for z in ips)
        p.append({"in_port": num,
                  "clave": mac_txt(clave) if modo == "mac" else ("fuera" if clave == b"fuera" else socket.inet_ntoa(clave)),
                  "paquetes": pk, "ips_origen": len(ips) if len(ips) < 5000 else ">=5000",
                  "atacante": ATACANTE in ej, "internas": sum(z.startswith(RED_INTERNA) for z in ej),
                  "ejemplos": " ".join(([ATACANTE] if ATACANTE in ej else []) + [z for z in ej if z != ATACANTE][:6])})
    return pd.DataFrame(p).sort_values("paquetes", ascending=False)


COLS_LEER = ["t_instalada_utc", "arranque", "regla_id", "sondeo_ataque", "Timestamp", "Dst IP"] + FEATS + ["Label"]


def resumen(ruta, fr):
    c = pd.read_csv(ruta, usecols=COLS_LEER, dtype={"Label": str, "arranque": str}, low_memory=False)
    c["Label"] = c["Label"].fillna("")
    ini = {lab: a for lab, a, _ in fr}
    lin = [f"      {'ataque':14s} {'reales':>6s} {'simul.':>6s} {'filas<=K':>8s} {'Fwd Pkts':>9s} {'Flow Pkt/s':>11s} "
           f"{'Avg Pkt Size':>12s} {'Down/Up':>8s} {'heredada':>8s} {'antes_s':>8s}"]
    ata = c[~c["Label"].isin(["BENIGN", AMBIGUO]) & c["sondeo_ataque"].between(1, K)]
    for lab, g in ata.groupby("Label", sort=False):
        g1 = g[g["sondeo_ataque"] == 1]
        re1 = g1[g1["arranque"] == "real"]
        her = 100 * (re1["t_instalada_utc"] < ini.get(lab, np.inf)).mean() if len(re1) else np.nan
        antes = (ini.get(lab, np.nan) - re1["t_instalada_utc"]).clip(lower=0).median() if len(re1) else np.nan
        lin.append(f"      {lab:14s} {len(re1):6,} {(g1['arranque'] == 'simulado').sum():6,} {len(g):8,} "
                   f"{g1['Total Fwd Packets'].median():9,.0f} {g1['Flow Packets/s'].median():11,.0f} "
                   f"{g1['Average Packet Size'].median():12.1f} {g1['Down/Up Ratio'].median():8.3f} {her:7.0f}% "
                   f"{antes:8.1f}")
    falta = [lab for lab, _, _ in fr if lab not in set(ata["Label"])]
    if falta:
        lin.append(f"      !! franjas sin ninguna fila de ataque: {falta}")
    b = c[(c["Label"] == "BENIGN") & (c["arranque"] == "real")]
    if len(b):
        q = b["Flow Packets/s"].quantile([0.5, 0.99, 0.999]).to_numpy()
        lin.append(f"      BENIGN {len(b):,} filas: Flow Packets/s mediana {q[0]:,.1f}, p99 {q[1]:,.1f}, "
                   f"p99.9 {q[2]:,.1f}, maximo {b['Flow Packets/s'].max():,.1f}")
    log("\n".join(lin))
    return c


def escribe(z, ruta, txt, compara=False):
    """Escribe el CSV; con compara, avisa si cambia respecto al que hubiera (y guarda el anterior)."""
    if compara and os.path.exists(ruta):
        z.to_csv(ruta + ".nuevo", index=False)
        igual = filecmp.cmp(ruta, ruta + ".nuevo", shallow=False)
        if not igual:
            os.replace(ruta, ruta + ".anterior")
        os.replace(ruta + ".nuevo", ruta)
        txt.append(f"{os.path.basename(ruta)}: " + ("IDENTICO al anterior" if igual else
                   f"!! DISTINTO del anterior (queda en {os.path.basename(ruta)}.anterior): hay que reentrenar el binario"))
    else:
        z.to_csv(ruta, index=False)


def conjuntos(c, carpeta, conjunto, rng, dil=None):
    ata = c[~c["Label"].isin(["BENIGN", AMBIGUO]) & c["sondeo_ataque"].between(1, K)].copy()
    ben = c[(c["Label"] == "BENIGN") & (c["arranque"] == "real")].copy()
    ata["clase"] = [_CLASE.get(norm(l)) for l in ata["Label"]]
    ben["clase"] = "benigno"
    ata["label_bin"], ben["label_bin"] = 1, 0
    cols = ["Timestamp", "Dst IP"] + FEATS + ["Label", "clase", "label_bin"]
    # 1) multiclase con las clases de CIC y binario
    partes = [g.sample(min(len(g), N), random_state=rng) for _, g in ata.groupby("clase")]
    b_multi = ben.sample(min(len(ben), N_BENIGNO), random_state=rng)
    multi_cic = pd.concat(partes + [b_multi])
    a_bin = ata.sample(min(len(ata), N), random_state=rng)
    b_bin = ben.sample(min(len(ben), N_BENIGNO), random_state=rng)
    binario = pd.concat([a_bin, b_bin])
    z_cic = multi_cic.sample(frac=1.0, random_state=rng)[cols]
    z_bin = binario.sample(frac=1.0, random_state=rng)[cols]
    # 2) multiclase: clases de TAXONOMIA_MULTI, las mismas benignas, sorteo aparte
    rng_m = np.random.RandomState(SEMILLA + 2)
    ata_m = ata.assign(clase=[_CLASE_M.get(norm(l)) for l in ata["Label"]])
    multi = pd.concat([g.sample(min(len(g), N), random_state=rng_m) for _, g in ata_m.groupby("clase")]
                      + [b_multi])
    z_multi = multi.sample(frac=1.0, random_state=rng_m)[cols]
    txt = []
    escribe(z_bin, os.path.join(carpeta, f"{conjunto}_bin.csv"), txt, compara=True)
    escribe(z_multi, os.path.join(carpeta, f"{conjunto}_multi.csv"), txt)
    salidas = [("multi", z_multi), ("bin", z_bin)]
    if GUARDA_MULTI_CIC:
        escribe(z_cic, os.path.join(carpeta, f"{conjunto}_multi_cic.csv"), txt)
        salidas.append(("multi_cic", z_cic))
    for nom, z in salidas:
        t = z.groupby("clase").size()
        txt.append(f"{conjunto}_{nom}.csv {len(z):,} filas (" + ", ".join(f"{k} {v:,}" for k, v in t.items()) + ")")
    if dil is not None and len(dil):                         # train_dil = exactamente el train de arriba + diluidos + buenas
        d = dil[(dil["paq_atacante"] >= MIN_PAQ_DIL) & (dil["frac_atacante"] >= FRAC_ATAQUE)].copy()
        txt.append(f"diluidos: {len(d):,} de {len(dil):,} sondeos con >= {MIN_PAQ_DIL} paquetes del atacante "
                   f"(por fraccion: " + ", ".join(f"{f:g} {n:,}" for f, n in d.groupby("fraccion").size().items()) + ")")
        d["clase"] = [_CLASE.get(norm(l)) for l in d["Label"]]
        d["label_bin"] = 1
        d_m = d.assign(clase=[_CLASE_M.get(norm(l)) for l in d["Label"]])

        def con_diluidos(nom, z, z_ben, dd_de, r):
            """z + hasta N_DIL diluidos + buenas nuevas en la misma proporcion."""
            if nom.startswith("multi"):
                dd = pd.concat([g.sample(min(len(g), N_DIL), random_state=r) for _, g in dd_de.groupby("clase")])
            else:
                dd = dd_de.sample(min(len(dd_de), N_DIL), random_state=r)
            n_ata = len(z) - len(z_ben)
            extra = ben.iloc[:0]
            if BENIGNO_DIL and n_ata:                        # misma proporcion buenas/ataque que el train normal
                resto = ben.drop(index=z_ben.index)
                extra = resto.sample(min(len(resto), int(round(len(dd) * len(z_ben) / n_ata))), random_state=r)
            zd = pd.concat([z[cols], dd[cols], extra[cols]], ignore_index=True).sample(frac=1.0, random_state=r)
            t = zd.groupby("clase").size()
            txt.append(f"{conjunto}_dil_{nom}.csv {len(zd):,} filas = las {len(z):,} de {conjunto}_{nom}.csv + "
                       f"{len(dd):,} diluidos + {len(extra):,} buenas mas (" +
                       ", ".join(f"{k} {v:,}" for k, v in t.items()) + ")")
            return zd

        if not len(d):
            txt.append(f"!! ningun sondeo diluido pasa el filtro: no se escriben los {conjunto}_dil_*.csv")
        else:
            r2 = np.random.RandomState(SEMILLA + 1)          # primero el multi de CIC (mismo orden de sorteos)
            zd_cic = con_diluidos("multi_cic", multi_cic, b_multi, d, r2)
            zd_bin = con_diluidos("bin", binario, b_bin, d, r2)
            escribe(zd_bin, os.path.join(carpeta, f"{conjunto}_dil_bin.csv"), txt, compara=True)
            if GUARDA_MULTI_CIC:
                escribe(zd_cic, os.path.join(carpeta, f"{conjunto}_dil_multi_cic.csv"), txt)
            zd_m = con_diluidos("multi", multi, b_multi, d_m, np.random.RandomState(SEMILLA + 3))
            escribe(zd_m, os.path.join(carpeta, f"{conjunto}_dil_multi.csv"), txt)
    log("      " + "\n      ".join(txt))


def main():
    global _LOG
    if not os.path.exists(VENTANAS):
        raise SystemExit(f"ERROR: no encuentro {VENTANAS}: lanza antes describe_ataques.py")
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "pasoB1.txt"), "a", encoding="utf-8")
    log(f"\npasoB1_dataset_openflow.py v1.13  ({time.strftime('%Y-%m-%d %H:%M')})  SOLO_CONJUNTOS={SOLO_CONJUNTOS}  "
        f"N_DIL={N_DIL}  BENIGNO_DIL={BENIGNO_DIL}")
    log(f"Regla = (in_port, ipv4_dst, ip_proto)  XS={XS}  K={K}  idle={IDLE_X}*X  hard={HARD_X}*X  "
        f"TIMEOUT_ENTERO={TIMEOUT_ENTERO}  ARRANQUE_CADA={ARRANQUE_CADA}*X  CUENTA_PRIMERO={CUENTA_PRIMERO}  "
        f"DUR_MIN_S={DUR_MIN_S}  FRAC_ATAQUE={FRAC_ATAQUE}  FRAC_BENIGNO={FRAC_BENIGNO}  N_BENIGNO={N_BENIGNO}  PUERTO_POR={PUERTO_POR}  "
        f"DUP_S={DUP_S}  N={N}  DILUIR={DILUIR}  MIN_PAQ_DIL={MIN_PAQ_DIL}")
    for dia, conjunto in DIAS.items():
        fr = franjas(dia)
        if SOLO_CONJUNTOS:
            log(f"\n================ {dia} ({conjunto}): SOLO_CONJUNTOS, sin pasar por los PCAP: conjuntos con los "
                f"contadores_{dia}.csv y diluidos_{dia}.csv ya escritos ================")
        else:
            frag = ficheros(dia)
            log(f"\n================ {dia} ({conjunto}): {len(frag)} ficheros pcap, {len(fr)} franjas de ataque "
                f"(sin {SIN_ATAQUE.get(dia, [])}) ================")
            p = recorre(dia, frag, fr)
            p.to_csv(os.path.join(SALIDA, f"puertos_{dia}.csv"), index=False)
            log("\n    Bocas del switch (in_port) con mas paquetes; la del atacante deberia ser la de todo lo de fuera:")
            log("\n".join("      " + l for l in p.head(12).to_string(index=False).splitlines()))
        for x in XS:
            carpeta = os.path.join(SALIDA, nombre_x(x))
            f_c = os.path.join(carpeta, f"contadores_{dia}.csv")
            if not os.path.exists(f_c):
                log(f"\n    !! {nombre_x(x)}: no esta {f_c} (lanza sin SOLO_CONJUNTOS); se salta")
                continue
            log(f"\n    -- {nombre_x(x)}: sondeo cada {x:g} s, idle {segundos(IDLE_X, x):g} s, "
                f"hard {segundos(HARD_X, x):g} s. Arranques de ataque (reales y simulados) y medianas en su primer "
                f"sondeo; heredada = arranques reales cuya regla ya existia antes de la franja, antes_s = cuanto antes")
            c = resumen(f_c, fr)
            f_dil = os.path.join(carpeta, f"diluidos_{dia}.csv")
            dil = pd.read_csv(f_dil, low_memory=False) if conjunto == "train" and DILUIR.get(dia) and \
                os.path.exists(f_dil) else None
            conjuntos(c, carpeta, conjunto, np.random.RandomState(SEMILLA), dil)
    log(f"\n[+] Resultados en {SALIDA}/ (una carpeta por X)")
    _LOG.close()


if __name__ == "__main__":
    main()
