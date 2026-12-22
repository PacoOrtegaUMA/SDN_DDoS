#!/usr/bin/env python3
# prepara_pcaps.py v1.2 (2026-12-22)
#
# Saca de los PCAP del dia de test de CIC-DDoS2019 (03-11) un fragmento de DUR s
# del arranque de cada ataque, para reproducirlo en Mininet con tcpreplay
# (lanza_ataques.py --modo pcap). Se ejecuta una vez.
#
# Para cada franja de ventanas.csv (sin las de SIN_ATAQUE, como pasoB1):
#   - victima = destino mas frecuente de los paquetes del atacante en la franja
#   - inicio = primer paquete atacante -> victima desde el inicio de la franja
#   - ida    = paquetes atacante -> victima en [inicio, inicio + DUR)
#   - vuelta = paquetes victima -> atacante en el mismo intervalo (lo que contesto
#              la victima de CIC; en Mininet lo reproduce la victima, y su kernel no
#              contesta porque lanza_ataques le pone un iptables)
# Reescribe MAC e IP: atacante -> h1, victima -> VICTIMA_IP/VICTIMA_MAC (la
# victima de Mininet tiene siempre esa direccion, sea cual sea la profundidad,
# asi que los mismos ficheros valen para tree 2, 4 y 6). Quita VLAN, rellena con
# ceros los paquetes recortados en la captura (para que midan lo mismo que en el
# cable, que es lo que cuentan los contadores) y recalcula los checksums (IP y
# TCP; UDP a 0, valido en IPv4).
#
# Escribe en SALIDA/: ida_<ataque>.pcap, vuelta_<ataque>.pcap y pcaps.json
# (por ataque: protocolo, victima de CIC, paquetes, pps, Mbit/s y el desfase con
# que debe arrancar la vuelta respecto a la ida).
#
# Uso: python3 prepara_pcaps.py

import os
import json
import glob
from collections import deque
import struct
import socket
from collections import Counter

import pandas as pd

def _busca(*rel):
    """Primera ruta que exista entre ../Analysis/<rel> (repositorio) y ../CICDDoS2019_CSV/<rel> (portatil)."""
    for raiz in ("Analysis", "CICDDoS2019_CSV"):
        p = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", raiz, *rel))
        if os.path.exists(p):
            return p
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Analysis", *rel))


# ============================== CONFIGURACION ==============================
BASE        = _busca()                      # ../Analysis (repositorio) o ../CICDDoS2019_CSV (portatil)
DIA         = "03_11"
PCAPS       = f"{BASE}/PCAP_{DIA}"
VENTANAS    = f"{BASE}/descripcion_ataques/ventanas.csv"
SALIDA      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pcaps")
SIN_ATAQUE  = ["Portmap", "UDPLag"]          # franjas sin trafico de ataque (como pasoB1)
ATAQUES     = None                           # None = todos; o p. ej. ["Syn", "LDAP"]
DUR         = 15.0                           # s de cada fragmento (= duracion del ataque en Mininet)
ATACANTE    = "172.16.0.5"                   # atacante en CIC
H1_IP, H1_MAC = "10.0.0.1", "00:00:00:00:00:01"
VICTIMA_IP, VICTIMA_MAC = "10.0.0.200", "00:00:00:00:00:c8"
QUITA_DUPLICADOS = True                     # quita los duplicados de captura (como pasoB1)
VENTANA_DUP = 0.001                         # s: dos copias iguales a menos de esto son un duplicado
# ==========================================================================


def mac_b(m):
    return bytes(int(x, 16) for x in m.split(":"))


def info_pcap(path):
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


def ficheros():
    fr = []
    for p in glob.glob(os.path.join(PCAPS, "**", "*"), recursive=True):
        if os.path.isfile(p):
            i = info_pcap(p)
            if i is not None:
                fr.append((i[3], p, i))
    if not fr:
        raise SystemExit(f"ERROR: no hay PCAP en {PCAPS}")
    fr.sort(key=lambda x: x[0])
    return fr


def paquetes(frag, a, b):
    """(ts, ip_bytes, orig_len_ip) de los paquetes IPv4 con ts en [a, b), leyendo solo los ficheros que tocan."""
    for k, (t_ini, ruta, (end, nano, link, _)) in enumerate(frag):
        t_fin = frag[k + 1][0] if k + 1 < len(frag) else float("inf")
        if t_fin <= a or t_ini >= b:
            continue
        fmt, div = end + "IIII", (1e9 if nano else 1e6)
        with open(ruta, "rb", buffering=1 << 22) as fh:
            fh.read(24)
            while True:
                ph = fh.read(16)
                if len(ph) < 16:
                    break
                s, fs, incl, orig = struct.unpack(fmt, ph)
                d = fh.read(incl)
                ts = s + fs / div
                if ts < a:
                    continue
                if ts >= b:
                    break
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
                yield ts, d[off:], orig - off


class Duplicados:
    """Detecta los duplicados de captura: misma longitud IP, identificador IP,
    direcciones y 40 primeros bytes de transporte, a menos de VENTANA_DUP s."""

    def __init__(self, ventana=VENTANA_DUP):
        self.ventana, self.vistos, self.cola, self.quitados = ventana, {}, deque(), 0

    def es_duplicado(self, ts, ip):
        while self.cola and ts - self.cola[0][0] > self.ventana:
            t_, k_ = self.cola.popleft()
            if self.vistos.get(k_) == t_:
                del self.vistos[k_]
        ihl = (ip[0] & 0x0F) * 4
        k = ip[2:6] + ip[12:20] + ip[ihl:ihl + 40]
        if k in self.vistos:
            self.quitados += 1
            return True
        self.vistos[k] = ts
        self.cola.append((ts, k))
        return False


def suma16(b):
    if len(b) % 2:
        b += b"\x00"
    s = sum(struct.unpack(f"!{len(b) // 2}H", b))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return s


def reescribe(ip, largo, src, dst):
    """Paquete IP con IPs nuevas, relleno hasta su largo original y checksums recalculados."""
    p = bytearray(ip[:largo]) + bytearray(max(0, largo - len(ip)))
    ihl = (p[0] & 0x0F) * 4
    p[12:16], p[16:20] = src, dst
    p[10:12] = b"\x00\x00"
    p[10:12] = struct.pack("!H", ~suma16(bytes(p[:ihl])) & 0xFFFF)
    pr, tl = p[9], struct.unpack("!H", p[2:4])[0]
    seg_fin = min(len(p), tl if tl >= ihl else len(p))
    frag = struct.unpack("!H", p[6:8])[0] & 0x1FFF
    if frag == 0 and pr == 17 and seg_fin >= ihl + 8:
        p[ihl + 6:ihl + 8] = b"\x00\x00"
    elif frag == 0 and pr == 6 and seg_fin >= ihl + 20:
        seg = p[ihl:seg_fin]
        seg[16:18] = b"\x00\x00"
        pseudo = src + dst + struct.pack("!BBH", 0, 6, len(seg))
        seg[16:18] = struct.pack("!H", ~suma16(pseudo + bytes(seg)) & 0xFFFF)
        p[ihl:seg_fin] = seg
    return bytes(p)


def escribe(ruta, filas, smac, dmac):
    with open(ruta, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, ip in filas:
            fr = dmac + smac + b"\x08\x00" + ip
            s = int(ts)
            f.write(struct.pack("<IIII", s, int(round((ts - s) * 1e6)) % 1000000, len(fr), len(fr)))
            f.write(fr)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    A = socket.inet_aton(ATACANTE)
    h1, vi = socket.inet_aton(H1_IP), socket.inet_aton(VICTIMA_IP)
    m_h1, m_vi = mac_b(H1_MAC), mac_b(VICTIMA_MAC)
    v = pd.read_csv(VENTANAS, dtype={"dia": str})
    v = v[(v["dia"] == DIA) & ~v["ataque"].isin(SIN_ATAQUE)]
    if ATAQUES:
        v = v[v["ataque"].isin(ATAQUES)]
    frag = ficheros()
    print(f"{len(frag)} ficheros PCAP en {PCAPS}; {len(v)} ataques: {', '.join(v['ataque'])}")
    meta = {}
    for r in v.itertuples():
        a = float(r.t_ini_utc)
        # victima: destino mas frecuente del atacante en los primeros 60 s de la franja
        cuenta = Counter(ip[16:20] for ts, ip, _ in paquetes(frag, a, min(a + 60, float(r.t_fin_utc)))
                         if ip[12:16] == A)
        if not cuenta:
            print(f"  {r.ataque}: sin paquetes del atacante en la franja")
            continue
        V = cuenta.most_common(1)[0][0]
        ida, vuelta, t0 = [], [], None
        dup_ida, dup_vuelta = Duplicados(), Duplicados()
        for ts, ip, largo in paquetes(frag, a, float(r.t_fin_utc)):
            if t0 is None:
                if ip[12:16] == A and ip[16:20] == V:
                    t0 = ts
                else:
                    continue
            if ts >= t0 + DUR:
                break
            if ip[12:16] == A and ip[16:20] == V:
                if not (QUITA_DUPLICADOS and dup_ida.es_duplicado(ts, ip)):
                    ida.append((ts, reescribe(ip, largo, h1, vi)))
            elif ip[12:16] == V and ip[16:20] == A:
                if not (QUITA_DUPLICADOS and dup_vuelta.es_duplicado(ts, ip)):
                    vuelta.append((ts, reescribe(ip, largo, vi, h1)))
        nombre = "".join(c for c in str(r.ataque) if c.isalnum() or c in "-_")
        escribe(os.path.join(SALIDA, f"ida_{nombre}.pcap"), ida, m_h1, m_vi)
        escribe(os.path.join(SALIDA, f"vuelta_{nombre}.pcap"), vuelta, m_vi, m_h1)
        protos = Counter(ip[9] for _, ip in ida)
        bytes_ida = sum(len(ip) + 14 for _, ip in ida)
        meta[nombre] = {"ataque_cic": str(r.ataque), "proto": protos.most_common(1)[0][0],
                        "victima_cic": socket.inet_ntoa(V), "t0_cic": t0,
                        "paquetes_ida": len(ida), "paquetes_vuelta": len(vuelta),
                        "pps_ida": round(len(ida) / DUR, 1), "mbps_ida": round(8 * bytes_ida / DUR / 1e6, 2),
                        "down_up": round(len(vuelta) / max(1, len(ida)), 4),
                        "desfase_vuelta_s": round(vuelta[0][0] - ida[0][0], 6) if vuelta else None,
                        "duplicados_quitados_ida": dup_ida.quitados,
                        "duplicados_quitados_vuelta": dup_vuelta.quitados}
        m = meta[nombre]
        print(f"  {nombre}: victima CIC {m['victima_cic']}, proto {m['proto']}, ida {m['paquetes_ida']:,} paq "
              f"({m['pps_ida']:,.0f} pps, {m['mbps_ida']} Mbit/s), vuelta {m['paquetes_vuelta']:,} "
              f"(Down/Up {m['down_up']}); duplicados quitados: ida {dup_ida.quitados:,}, vuelta {dup_vuelta.quitados:,}")
    meta["_direcciones"] = {"h1_ip": H1_IP, "h1_mac": H1_MAC, "victima_ip": VICTIMA_IP, "victima_mac": VICTIMA_MAC}
    json.dump(meta, open(os.path.join(SALIDA, "pcaps.json"), "w"), indent=1)
    print(f"escrito en {SALIDA}/ (ida_*.pcap, vuelta_*.pcap, pcaps.json)")


if __name__ == "__main__":
    main()
