#!/usr/bin/env python3
# medidor.py v1.5 (2026-12-22)
#
# App de medida que se carga junto al controlador, en el mismo proceso. La
# arranca el propio controlador ("python controlador_ddos.py" con CON_MEDIDOR).
# Usa el X y la carpeta de salida del controlador.
# Todo se mide con el reloj del portatil del controlador.
#
# Ataque (episodio): el atacante (ATACANTE, h1) solo genera ataques. Un episodio
# empieza con el primer packet-in de un paquete IPv4 con origen ATACANTE (su
# regla es nueva porque h1 lleva callado el descanso entero) y dura LIMITE s.
#   t0       llegada al controlador del primer packet-in del ataque
#   t_dec    el controlador clasifica la regla como ataque (lo avisa controlador_ddos)
#   t_drop   llega la BarrierReply que el controlador manda tras el drop: el switch
#            ya ha aplicado la regla
#   deteccion = t_dec - t0, instalacion = t_drop - t_dec, mitigacion = t_drop - t0
#   mitigado si t_drop - t0 <= LIMITE (si no, "no lo consigue bloquear")
# Drops: "ataque" (hacia la victima y de cualquier protocolo que haya mandado el
# atacante en ese ataque: el PCAP de CIC puede llevar, p. ej., ICMP y UDP), "hacia_atacante"
# (reglas cuyo destino es el atacante: llevan la vuelta de la victima y su
# backward es el propio ataque; en CIC el atacante estaba fuera de la red y
# pasoB1 descarta esas reglas) y "falso" (el resto: falsos positivos).
#
# Recursos: cada PERIODO s, % de CPU del proceso del controlador (100 = un nucleo
# entero), CPU del sistema, memoria RSS, packet-ins, respuestas de estadisticas
# y drops en ese segundo, y si se esta dentro de un ataque.
#
# Configuracion: bloque CONFIGURACION de abajo.
# Ficheros en SALIDA/: ataques_X<x>_<fecha>.csv, drops_X<x>_<fecha>.csv,
# recursos_X<x>_<fecha>.csv.
#
# Necesita psutil (pip install psutil).

import os
import sys
import csv
import time
import socket

import psutil

try:
    from ryu.base import app_manager
    from ryu.controller import ofp_event
    from ryu.controller.handler import MAIN_DISPATCHER, set_ev_cls
    from ryu.ofproto import ofproto_v1_3
    from ryu.lib import hub
except Exception:
    from os_ken.base import app_manager
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import MAIN_DISPATCHER, set_ev_cls
    from os_ken.ofproto import ofproto_v1_3
    from os_ken.lib import hub
BaseApp = getattr(app_manager, "RyuApp", None) or getattr(app_manager, "OSKenApp")

# ============================== CONFIGURACION ==============================
ATACANTE = "10.0.0.1"     # h1
LIMITE   = 15             # s: si no se bloquea en este tiempo, no lo consigue (= duracion del ataque)
PERIODO  = 1              # s entre muestras de CPU y memoria
# ==========================================================================
ENTRE_MIN = LIMITE + 5          # s minimos entre el inicio de dos ataques
IP_ATACANTE = socket.inet_aton(ATACANTE)


class MedidorDDoS(BaseApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ctl = app_manager.lookup_service_brick("ControladorDDoS")
        mod = sys.modules.get(type(self.ctl).__module__) if self.ctl is not None else None
        self.salida = mod.SALIDA if mod is not None else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                      "log_ctrl")
        self.etiqueta, self.f_atq = None, None
        self.abre_csv()

        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        self.cnt = {"packetin": 0, "flowstats": 0, "drops": 0}
        self.muestras = []            # (t, cpu, rss_mb)
        self.ep = None                # ataque en curso
        self.n_ep = 0
        self.t0_ult = -1e9
        self.barrera = {}             # (dpid, xid) -> registro del drop
        self.logger.info("medidor v1.5: atacante %s, limite %g s, salida %s", ATACANTE, LIMITE, self.salida)
        self.hilo = hub.spawn(self._muestrea)

    def etiqueta_ctl(self):
        return getattr(self.ctl, "etiqueta", None) or "X"

    def abre_csv(self):
        """CSV con la misma etiqueta que el controlador (X y topologia); cierra los anteriores."""
        for f in ("f_atq", "f_drp", "f_rec"):
            if getattr(self, f, None) is not None:
                getattr(self, f).close()
        self.etiqueta = self.etiqueta_ctl()
        os.makedirs(self.salida, exist_ok=True)
        base = f"{self.etiqueta}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

        def abre(nombre, cab):
            f = open(os.path.join(self.salida, f"{nombre}_{base}"), "w", newline="")
            w = csv.writer(f)
            w.writerow(cab)
            f.flush()
            return f, w

        self.f_atq, self.w_atq = abre("ataques", [
            "n", "t0_epoch", "ip_dst", "ip_proto", "dpid_primer_packetin", "mitigado", "deteccion_s",
            "instalacion_s", "mitigacion_s", "sondeo_regla", "clase", "duracion_regla_s", "cpu_media",
            "cpu_max", "rss_mb_max", "packetin_ataque", "drops_falsos_ataque"])
        self.f_drp, self.w_drp = abre("drops", [
            "t_dec_epoch", "t_drop_epoch", "instalacion_s", "dpid", "in_port", "ip_dst", "ip_proto",
            "sondeo_regla", "clase", "tipo", "n_ataque"])
        self.f_rec, self.w_rec = abre("recursos", [
            "t_epoch", "cpu_proceso", "cpu_sistema", "rss_mb", "packetin", "flowstats", "drops", "en_ataque"])

    # ------------------------------ eventos ------------------------------
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in(self, ev):
        t = time.time()
        self.cnt["packetin"] += 1
        d = ev.msg.data
        if self.ep is not None:
            if len(d) >= 34 and d[12:14] == b"\x08\x00" and d[26:30] == IP_ATACANTE:
                self.ep["packetin"] += 1
                self.ep["protos"].add(d[23])
            return
        # IPv4 sin VLAN: ethertype 0x0800, origen en los bytes 26-29
        if len(d) >= 34 and d[12:14] == b"\x08\x00" and d[26:30] == IP_ATACANTE and t - self.t0_ult > ENTRE_MIN:
            self.n_ep += 1
            self.t0_ult = t
            self.ep = {"n": self.n_ep, "t0": t, "dst": socket.inet_ntoa(d[30:34]), "proto": d[23],
                       "dpid": ev.msg.datapath.id, "drop": None, "packetin": 1, "falsos": 0, "protos": {d[23]}}
            self.logger.info("ATAQUE %d: %s -> %s proto %d (packet-in del switch %s)", self.n_ep, ATACANTE,
                             self.ep["dst"], self.ep["proto"], self.ep["dpid"])

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _stats(self, ev):
        self.cnt["flowstats"] += 1

    def registra_drop(self, t_dec, dpid, k, sondeo, clase, xid, dur_regla):
        """Lo llama controlador_ddos justo despues de mandar el drop y la BarrierRequest."""
        self.cnt["drops"] += 1
        ep = self.ep
        de_ataque = (ep is not None and k[1] == ep["dst"] and k[2] in ep["protos"] and t_dec >= ep["t0"])
        tipo = "ataque" if de_ataque else ("hacia_atacante" if k[1] == ATACANTE else "falso")
        r = {"t_dec": t_dec, "dpid": dpid, "k": k, "sondeo": sondeo, "clase": clase, "dur": dur_regla,
             "ataque": ep["n"] if (de_ataque and ep) else "", "tipo": tipo, "t_drop": None}
        if de_ataque and ep["drop"] is None:
            ep["drop"] = r
        elif ep is not None and tipo == "falso":
            ep["falsos"] += 1
        self.barrera[(dpid, xid)] = r

    @set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
    def _barrier(self, ev):
        t = time.time()
        r = self.barrera.pop((ev.msg.datapath.id, ev.msg.xid), None)
        if r is None:
            return
        r["t_drop"] = t
        k = r["k"]
        self.w_drp.writerow([f"{r['t_dec']:.6f}", f"{t:.6f}", f"{t - r['t_dec']:.6f}", r["dpid"], k[0], k[1], k[2],
                             r["sondeo"], r["clase"], r["tipo"], r["ataque"]])
        self.f_drp.flush()

    # --------------------------- muestreo y cierre ---------------------------
    def _muestrea(self):
        t_sig = time.monotonic()
        while True:
            t_sig += PERIODO
            hub.sleep(max(0.0, t_sig - time.monotonic()))
            t = time.time()
            cpu = self.proc.cpu_percent(None)
            rss = self.proc.memory_info().rss / 2 ** 20
            self.muestras.append((t, cpu, rss))
            self.muestras = self.muestras[-3600:]
            self.w_rec.writerow([f"{t:.3f}", f"{cpu:.1f}", f"{psutil.cpu_percent(None):.1f}", f"{rss:.1f}",
                                 self.cnt["packetin"], self.cnt["flowstats"], self.cnt["drops"],
                                 int(self.ep is not None)])
            self.f_rec.flush()
            for c in self.cnt:
                self.cnt[c] = 0
            if self.ep is not None and t > self.ep["t0"] + LIMITE + 1:
                self._cierra(self.ep)
                self.ep = None
            if self.ep is None and self.etiqueta_ctl() != self.etiqueta:   # otra topologia: CSV nuevos
                self.abre_csv()
                self.n_ep = 0

    def _cierra(self, ep):
        t0, d = ep["t0"], ep["drop"]
        ven = [m for m in self.muestras if t0 < m[0] <= t0 + LIMITE + PERIODO]
        cpu_media = sum(m[1] for m in ven) / len(ven) if ven else 0.0
        cpu_max = max((m[1] for m in ven), default=0.0)
        rss_max = max((m[2] for m in ven), default=0.0)
        fila = [ep["n"], f"{t0:.6f}", ep["dst"], "+".join(str(p) for p in sorted(ep["protos"])), ep["dpid"]]
        if d is not None:
            t_drop = d["t_drop"] if d["t_drop"] is not None else d["t_dec"]
            mit = t_drop - t0
            fila += [int(mit <= LIMITE), f"{d['t_dec'] - t0:.4f}", f"{t_drop - d['t_dec']:.4f}", f"{mit:.4f}",
                     d["sondeo"], d["clase"], f"{d['dur']:.3f}"]
            txt = f"mitigado en {mit:.3f} s (deteccion {d['t_dec'] - t0:.3f} s, sondeo {d['sondeo']}, {d['clase']})"
        else:
            fila += [0, "", "", "", "", "", ""]
            txt = f"NO bloqueado en {LIMITE:g} s"
        fila += [f"{cpu_media:.1f}", f"{cpu_max:.1f}", f"{rss_max:.1f}", ep["packetin"], ep["falsos"]]
        self.w_atq.writerow(fila)
        self.f_atq.flush()
        self.logger.info("ATAQUE %d: %s; CPU media %.1f %% (max %.1f), RSS %.0f MB", ep["n"], txt, cpu_media,
                         cpu_max, rss_max)
