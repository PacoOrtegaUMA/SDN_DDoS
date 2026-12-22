#!/usr/bin/env python3
# controlador_ddos.py v2.15 (2026-12-22)
#
# Controlador Ryu / os-ken del metodo propuesto: switch L2 que instala una regla
# (in_port, ipv4_dst, ip_proto) por cada trafico nuevo, con idle_timeout de
# ceil(3X) s; cada X s pide las estadisticas de las reglas, calcula las 12
# variables exactamente como pasoB1 (acumuladas desde que se instalo la regla)
# y las clasifica con el modelo binario de ese X (pasoB2). Si es ataque instala
# una regla de drop con la misma match y mas prioridad y, si hay modelo
# multiclase, apunta el tipo de ataque.
#
# Variable "backward": los paquetes que salen DEL destino de la regla por su
# in_port (definicion de pasoB1). Con reglas sin ipv4_src solo se puede medir en
# el switch al que esta conectado el destino, porque solo alli hay un puerto por
# el que entra unicamente su trafico: backward de (p, D, proto) = lo que cuentan
# las reglas (puerto_de_D, *, proto) cuya salida es p. Por eso solo se
# clasifican las reglas hacia un host conectado a ese switch (como en la
# captura de CIC: cada host interno es una boca y lo de fuera llega por otra) y
# solo se sondean esos switches. Los hosts y su (dpid, puerto) salen de
# HOSTS (json que escribe lanza_ataques.py al montar la red; el controlador lo
# vuelve a leer cada vez que cambia). Sin ese fichero se usa el
# puerto aprendido de cada IP en cada switch y se clasifica en todos, pero
# entonces el backward es aproximado (aviso al arrancar).
#
# El primer paquete de cada regla va al controlador y no lo cuenta el switch;
# si es de vuelta (sale de un host por su puerto), el controlador lo suma al
# backward en el siguiente sondeo, como pasoB1. Diferencia que queda: en el
# primer sondeo de una regla, si su regla de vuelta ya existia, no se sabe que
# parte de la vuelta del periodo llego despues de instalarla y se reparte en
# proporcion al tiempo (si la de vuelta es posterior, como la respuesta de la
# victima a un ataque, cuenta entera y el calculo es exacto).
#
# Configuracion: en el bloque CONFIGURACION de abajo.
#
# Uso (entorno con os-ken 3.1.1, numpy, scikit-learn, xgboost y psutil):
#   python controlador_ddos.py
# arranca os-ken con este controlador y, si CON_MEDIDOR, con medidor.py (que
# tiene que estar en la misma carpeta), escuchando en PUERTO_OF.
# Tambien vale: osken-manager --ofp-tcp-listen-port 6653 controlador_ddos.py medidor.py
#
# Escribe en SALIDA/: bloqueos_X<x>_<fecha>.csv (una fila por regla bloqueada:
#   hora, dpid, regla, sondeo de la regla, clase, contadores) y
#   sondeos_X<x>_<fecha>.csv (una fila por respuesta de estadisticas: reglas,
#   reglas clasificadas, ms de calculo y de modelo, sondeos saltados).
#
# Necesita numpy, scikit-learn y xgboost con LAS MISMAS VERSIONES con las que
# se entrenaron los .pkl. Las redes (.keras) no se cargan (TensorFlow no hace
# falta). Los modelos predicen en un hilo (n_jobs=1), como en la Tabla de coste.
#
# Si se carga junto a medidor.py, tras cada drop manda un BarrierRequest y le pasa al medidor la decision y el
# xid de la Barrier; el medidor apunta cuando el switch confirma el drop.
#

if __name__ == "__main__":          # arranque directo: eventlet se parchea antes de importar nada mas
    from os_ken.lib import hub as _hub
    _hub.patch(thread=False)

import os
import csv
import json
import math
import time
import pickle
import warnings

import numpy as np

try:
    from ryu.base import app_manager
    from ryu.controller import ofp_event
    from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
    from ryu.ofproto import ofproto_v1_3
    from ryu.lib.packet import packet, ethernet, ipv4, arp, ether_types
    from ryu.lib import hub
except Exception:
    from os_ken.base import app_manager
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
    from os_ken.ofproto import ofproto_v1_3
    from os_ken.lib.packet import packet, ethernet, ipv4, arp, ether_types
    from os_ken.lib import hub
BaseApp = getattr(app_manager, "RyuApp", None) or getattr(app_manager, "OSKenApp")

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------- configuracion -----------------------------
def _busca(*rel):
    """Primera ruta que exista entre ../Analysis/<rel> (repositorio) y ../CICDDoS2019_CSV/<rel> (portatil)."""
    for raiz in ("Analysis", "CICDDoS2019_CSV"):
        p = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", raiz, *rel))
        if os.path.exists(p):
            return p
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Analysis", *rel))


# ============================== CONFIGURACION ==============================
DIR = os.path.dirname(os.path.abspath(__file__))
X            = 1                     # periodo de sondeo (s); idle_timeout = ceil(3X)  (o --X al arrancar)
MODELOS      = os.environ.get("MODELOS_OPENFLOW") or _busca("modelos_openflow")   # carpeta de pasoB2 (con X1/, X0.5/...)
MODELO_BIN   = "svm"                 # decide el bloqueo: rf, xgb, svm, knn
MODELO_MULTI = "xgb"                 # nombra el ataque; "" = ninguno
HOSTS        = os.path.join(DIR, "hosts.json")   # lo escribe lanza_ataques.py
SOLO_ACCESO  = False                # False = sondear y clasificar en todos los switches (el bloqueo avanza
                                    # hasta el switch del atacante); True = solo en los de acceso
DROP_HARD    = 20                    # hard_timeout de los drops (s); 0 = hasta ceil(3X) s sin trafico
HARD_FWD     = 0                     # hard_timeout de las reglas de ida (s); 0 = sin (como el entrenamiento)
VENTANA      = 0                     # sondeos de la ventana de las variables; 0 = desde la instalacion de la regla
SALIDA       = os.path.join(DIR, "log_ctrl")
VERBOSO      = False                 # True = una linea de log por bloqueo
GUARDA_VARIABLES = True              # CSV con lo que ve el modelo en cada sondeo (diagnostico)
CON_MEDIDOR  = True                  # al arrancar con "python controlador_ddos.py", cargar medidor.py
PUERTO_OF    = 6653
# ==========================================================================

X = float(os.environ.get("_DDOS_X_ARRANQUE", X))   # --X de la linea de ordenes (lo pasa __main__)
X = int(X) if X == int(X) else X
SALIDA = os.environ.get("_DDOS_SALIDA") or SALIDA          # --salida de la linea de ordenes
IDLE_X     = 3                     # idle_timeout = ceil(IDLE_X * X), como pasoB1 con TIMEOUT_ENTERO
PRIO_FWD   = 10
PRIO_DROP  = 20
DUR_MIN_S  = 0.001                 # como pasoB1: las tasas se dividen por max(duracion, esto)
ESPERA_MAX = 5                     # sondeos sin respuesta antes de volver a pedir
REPITE_FLOWMOD = 0.5               # s: no se repite el FlowMod de una regla mandada hace menos
CTRL_IP, CTRL_MAC = "10.0.0.254", "aa:bb:cc:dd:ee:ff"   # IP/MAC virtual del barrido ARP
RED_ARP    = "10.0.0.0/24"

FEATS = ["ip_proto", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
         "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytes/s", "Flow Packets/s",
         "Fwd Packets/s", "Bwd Packets/s", "Average Packet Size", "Down/Up Ratio"]


def nombre_x(x):
    return f"X{x:g}"


# --------------------- variables de cada regla (sin Ryu) ---------------------
PK, BY, DUR, BP, BB, NP, HIST = range(7)
PRORRATEO = True                   # primer sondeo de una regla con regla de vuelta anterior: ver cabecera


def caracteristicas(proto, e):
    """Las 12 variables de pasoB1 (Tabla.fila) a partir del estado de la regla."""
    fp, fb, bp, bb, dur = e[PK], e[BY], e[BP], e[BB], e[DUR]
    dd = max(dur, DUR_MIN_S)
    tot = fp + bp
    return {"ip_proto": proto, "Flow Duration": dur, "Total Fwd Packets": fp, "Total Backward Packets": bp,
            "Total Length of Fwd Packets": fb, "Total Length of Bwd Packets": bb,
            "Flow Bytes/s": (fb + bb) / dd, "Flow Packets/s": tot / dd, "Fwd Packets/s": fp / dd,
            "Bwd Packets/s": bp / dd, "Average Packet Size": (fb + bb) / tot if tot else 0.0,
            "Down/Up Ratio": bp / max(1, fp)}


class EstadoSwitch:
    """Contadores de las reglas de ida de un switch entre sondeos y su backward acumulado."""

    def __init__(self):
        self.E = {}     # (in_port, ipv4_dst, proto) -> [pk, by, dur, bp, bb, sondeos]
        self.t_prev = None

    def actualiza(self, reglas, host_port, extra=None, t_ahora=0.0):
        """reglas: [(in_port, ipv4_dst, proto, out_port, packet_count, byte_count, duracion)] de un sondeo.
        host_port: {ip: puerto} de los hosts conectados a este switch.
        extra: {(ip_host, proto, out_port): [(t, bytes), ...]} paquetes que salieron de un host por
        packet-in (el primer paquete de cada regla no lo cuenta el switch; pasoB1 lo suma al backward
        de la regla de ida si esta ya existia): cuentan si t >= t_ahora - duracion de la regla.
        Devuelve [(clave, variables, n_sondeo)] de las reglas hacia esos hosts."""
        nuevo, delta = {}, []
        for in_p, dst, pr, out, pk, by, dur in reglas:
            k = (in_p, dst, pr)
            e = self.E.get(k)
            if e is None or pk < e[PK] or dur + 1e-6 < e[DUR]:     # nueva, o caduco y se reinstalo
                e = [0, 0, 0.0, 0, 0, 0, []]
            delta.append((in_p, pr, out, pk - e[PK], by - e[BY], dur))
            e.append((pk - e[PK], by - e[BY], dur - e[DUR]))      # incremento de ida de este sondeo (temporal)
            e[PK], e[BY], e[DUR] = pk, by, dur
            nuevo[k] = e
        # trafico que sale de cada host local (entra por su puerto) hacia cada puerto de salida
        host_de_puerto = {p: ip for ip, p in host_port.items()}
        vuelta = {}
        for in_p, pr, out, dpk, dby, dur in delta:
            h = host_de_puerto.get(in_p)
            if h is not None and out is not None and dpk:
                vuelta.setdefault((h, pr, out), []).append((dpk, dby, dur))
        intervalo = t_ahora - self.t_prev if self.t_prev is not None else None
        self.t_prev = t_ahora
        filas = []
        for k, e in nuevo.items():
            inc = e.pop()                                         # (paquetes, bytes, segundos) de ida
            in_p, dst, pr = k
            if host_port.get(dst) in (None, in_p):
                continue
            bp0, bb0 = e[BP], e[BB]
            for dpk, dby, dur_v in vuelta.get((dst, pr, in_p), ()):
                f = 1.0
                if PRORRATEO and e[NP] == 0 and dur_v > e[DUR] + 1e-9:
                    # primer sondeo de la regla y la de vuelta es anterior: solo la parte del periodo
                    # desde que se instalo esta (repartida por igual en el tiempo)
                    ventana = dur_v if intervalo is None else min(dur_v, intervalo)
                    f = min(1.0, e[DUR] / ventana) if ventana > 0 else 1.0
                e[BP] += dpk * f
                e[BB] += dby * f
            if extra:
                t_ins = t_ahora - e[DUR]
                for t, nb in extra.get((dst, pr, in_p), ()):
                    if t >= t_ins:
                        e[BP] += 1
                        e[BB] += nb
            e[NP] += 1
            if VENTANA <= 0:
                filas.append((k, caracteristicas(pr, e), e[NP]))
                continue
            h = e[HIST]
            h.append((inc[0], inc[1], inc[2], e[BP] - bp0, e[BB] - bb0))
            del h[:-VENTANA]
            w = [sum(z[i] for z in h) for i in range(5)]           # pk, by, seg, bp, bb de la ventana
            filas.append((k, caracteristicas(pr, [w[0], w[1], w[2], w[3], w[4], e[NP]]), e[NP]))
        self.E = nuevo
        return filas


class Modelo:
    """Un modelo de pasoB2 con su escalado y su orden de variables (como pasoB3.prepara)."""

    def __init__(self, mdir, tarea, nombre):
        indice = json.load(open(os.path.join(mdir, "indice_modelos.json")))
        m = next((z for z in indice if z["tarea"] == tarea and z["modelo"] == nombre), None)
        if m is None:
            raise SystemExit(f"ERROR: no hay {nombre} {tarea} en {mdir}/indice_modelos.json")
        if m["fichero"].endswith((".keras", ".h5")):
            raise SystemExit(f"ERROR: {m['fichero']} es una red; el controlador carga rf, xgb, svm o knn")
        self.nombre, self.tarea, self.clases = nombre, tarea, m["clases"]
        self.obj = pickle.load(open(os.path.join(mdir, m["fichero"]), "rb"))
        try:                                # un hilo, como la Tabla de coste (rf y xgb se guardan con n_jobs=-1)
            if "n_jobs" in self.obj.get_params():
                self.obj.set_params(n_jobs=1)
        except AttributeError:
            pass
        self.feats = json.load(open(os.path.join(mdir, m["features"])))
        faltan = [f for f in self.feats if f not in FEATS]
        if faltan:
            raise SystemExit(f"ERROR: el modelo usa variables que el controlador no calcula: {faltan}")
        self.sc = pickle.load(open(os.path.join(mdir, m["scaler"]), "rb")) if m["escalado"] else None
        self.kb = os.path.getsize(os.path.join(mdir, m["fichero"])) / 1024

    def puntua(self, variables):
        """Puntuacion de la clase de indice 1 (ataque en binario): decision_function o probabilidad."""
        Xm = np.nan_to_num(np.array([[v[f] for f in self.feats] for v in variables], dtype=np.float64), nan=0.0)
        if self.sc is not None:
            Xm = self.sc.transform(Xm)
        Xm = np.asarray(Xm, dtype=np.float32)
        if hasattr(self.obj, "decision_function"):
            return np.asarray(self.obj.decision_function(Xm)).ravel()
        return np.asarray(self.obj.predict_proba(Xm))[:, 1]

    def predice(self, variables):
        Xm = np.array([[v[f] for f in self.feats] for v in variables], dtype=np.float64)
        Xm = np.nan_to_num(Xm, nan=0.0)
        if self.sc is not None:
            Xm = self.sc.transform(Xm)
        return np.asarray(self.obj.predict(np.asarray(Xm, dtype=np.float32))).astype(int).ravel()


# --------------------------------- controlador ---------------------------------
class ControladorDDoS(BaseApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.idle = math.ceil(IDLE_X * X - 1e-9)
        mdir = os.path.join(MODELOS, nombre_x(X))
        self.bin = Modelo(mdir, "bin", MODELO_BIN)
        self.multi = Modelo(mdir, "multi", MODELO_MULTI) if MODELO_MULTI else None
        self.ataque = self.bin.clases.index("ataque") if "ataque" in self.bin.clases else 1
        prueba = [caracteristicas(17, [1, 100, 1.0, 0, 0, 1])]
        for m in (self.bin, self.multi):           # primera prediccion fuera del primer sondeo
            if m is not None:
                m.predice(prueba)

        self.mac_to_port, self.ip_to_mac = {}, {}
        self.datapaths, self.estado, self.drop_t = {}, {}, {}
        self.partes, self.pendiente, self.extra = {}, {}, {}
        self._medidor = None
        self.mandadas, self.flowmod_evitados = {}, 0     # (dpid, in_port, dst, proto) -> ultimo FlowMod
        self.n_sondeo = self.saltados = 0
        self.host_port = {}            # dpid -> {ip: puerto}
        self.solo_borde, self.hosts_mtime = False, None
        self.topologia, self.barridos = False, set()
        self.etiqueta, self.f_bloq = nombre_x(X), None
        self.lee_hosts()
        if self.f_bloq is None:
            self.abre_csv()


        self.logger.info("controlador_ddos v2.15: X=%g s, idle=%d s, hard ida=%d s, ventana=%s, bin=%s (%.1f KB), "
                         "multi=%s, drop hard=%d s, switches=%s", X, self.idle, HARD_FWD,
                         VENTANA or "desde la instalacion", MODELO_BIN, self.bin.kb, MODELO_MULTI or "-", DROP_HARD,
                         "solo los de acceso" if SOLO_ACCESO else "todos")
        self.logger.info("variables bin: %s", self.bin.feats)
        if self.hosts_mtime is None:
            self.logger.warning("aun no hay %s (lo escribe lanza_ataques.py al montar la red)", HOSTS)
        self.monitor_thread = hub.spawn(self._monitor)

    def abre_csv(self):
        """CSV de bloqueos, sondeos y variables con X y topologia en el nombre (cierra los anteriores)."""
        for f in ("f_bloq", "f_son", "f_var"):
            if getattr(self, f, None) is not None:
                getattr(self, f).close()
        os.makedirs(SALIDA, exist_ok=True)
        base = f"{self.etiqueta}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.f_bloq = open(os.path.join(SALIDA, f"bloqueos_{base}"), "w", newline="")
        self.w_bloq = csv.writer(self.f_bloq)
        self.w_bloq.writerow(["t_epoch", "dpid", "in_port", "ipv4_dst", "ip_proto", "sondeo_regla", "clase",
                              "duracion_s", "fwd_pkts", "bwd_pkts", "fwd_pps"])
        self.f_var = None
        if GUARDA_VARIABLES:
            self.f_var = open(os.path.join(SALIDA, f"variables_{base}"), "w", newline="")
            self.w_var = csv.writer(self.f_var)
            self.w_var.writerow(["t_epoch", "dpid", "in_port", "ipv4_dst", "proto_regla", "sondeo_regla", "pred",
                                 "puntuacion"] + FEATS)
        self.f_son = open(os.path.join(SALIDA, f"sondeos_{base}"), "w", newline="")
        self.w_son = csv.writer(self.f_son)
        self.w_son.writerow(["t_epoch", "dpid", "sondeo", "reglas", "clasificadas", "bloqueadas_nuevas",
                             "ms_variables", "ms_modelo", "ms_total", "saltados_total", "flowmod_evitados_total"])
        self.logger.info("CSV en %s/*_%s", SALIDA, base)

    def precalcula(self, hosts, enlaces, macs):
        """Tabla MAC -> puerto de todos los switches a partir de la topologia (arbol: un camino por host)."""
        ady = {}
        for a, pa, b, pb in enlaces:
            ady.setdefault(int(a), []).append((int(b), int(pa), int(pb)))
            ady.setdefault(int(b), []).append((int(a), int(pb), int(pa)))
        tabla = {}
        for ip, (dpid, port) in hosts.items():
            mac = macs.get(ip)
            if mac is None:
                continue
            self.ip_to_mac[ip] = mac
            dpid = int(dpid)
            tabla.setdefault(dpid, {})[mac] = int(port)
            vistos, cola = {dpid}, [dpid]
            while cola:
                u = cola.pop()
                for v, _, pv in ady.get(u, ()):
                    if v not in vistos:
                        vistos.add(v)
                        tabla.setdefault(v, {})[mac] = pv      # en v, hacia el host se sale por pv
                        cola.append(v)
        self.mac_to_port = tabla                               # topologia nueva: tablas nuevas
        self.topologia = True
        self.logger.info("topologia de HOSTS: %d enlaces entre switches, %d hosts; sin barrido ARP",
                         len(enlaces), len(macs))

    def lee_hosts(self):
        """Carga HOSTS si existe y ha cambiado desde la ultima vez."""
        try:
            mt = os.path.getmtime(HOSTS)
        except OSError:
            return
        if mt == self.hosts_mtime:
            return
        try:
            datos = json.load(open(HOSTS))
        except ValueError:
            return                      # a medio escribir: se intenta en el siguiente sondeo
        self.hosts_mtime = mt
        topo = datos.pop("_topo", None)
        enlaces, macs = datos.pop("_enlaces", None), datos.pop("_macs", None)
        if enlaces is not None and macs:
            self.precalcula(datos, enlaces, macs)
        self.host_port = {}
        for ip, (dpid, port) in datos.items():
            self.host_port.setdefault(int(dpid), {})[ip] = int(port)
        self.solo_borde = SOLO_ACCESO or not self.topologia   # sin topologia solo se conocen los de acceso
        if topo:
            t = f"{topo.get('tipo', 'tree')}{topo.get('depth', '')}"
        else:
            n = len(datos)
            t = f"tree{n.bit_length() - 1}" if n and n & (n - 1) == 0 else f"{n}hosts"
        etiqueta = f"{nombre_x(X)}_{t}"
        if etiqueta != self.etiqueta:
            self.etiqueta = etiqueta
            self.abre_csv()
        self.logger.info("hosts (%s): %d en %d switches (se sondean solo esos)", HOSTS,
                         sum(len(v) for v in self.host_port.values()), len(self.host_port))

    # ------------------------------ instalacion ------------------------------
    def add_flow(self, dp, priority, match, actions, idle_timeout=0, hard_timeout=0):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=priority, match=match, instructions=inst,
                                      idle_timeout=idle_timeout, hard_timeout=hard_timeout))

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        self.datapaths[dp.id] = dp
        self.lee_hosts()
        self.add_flow(dp, 0, parser.OFPMatch(), [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])
        self.add_flow(dp, 1, parser.OFPMatch(eth_type=ether_types.ETH_TYPE_LLDP), [])
        if self.topologia or dp.id in self.barridos:
            # topologia conocida (o barrido ya hecho): el ARP lo resuelve el propio switch
            self.add_flow(dp, 1, parser.OFPMatch(eth_type=ether_types.ETH_TYPE_ARP),
                          [parser.OFPActionOutput(ofp.OFPP_NORMAL)])
            return
        self.barridos.add(dp.id)
        self.add_flow(dp, 1, parser.OFPMatch(eth_type=ether_types.ETH_TYPE_ARP),
                      [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER),
                       parser.OFPActionOutput(ofp.OFPP_FLOOD)])
        hub.spawn(self.arp_sweep_to_Ctrl, dp, CTRL_IP, CTRL_MAC, RED_ARP, 0.03)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        msg = ev.msg
        dp = msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        in_port, dpid = msg.match["in_port"], dp.id
        try:                      # solo Ethernet + IPv4/ARP: nada de TCP/UDP
            eth, _, resto = ethernet.ethernet.parser(msg.data)
            tabla = self.mac_to_port.setdefault(dpid, {})
            if eth.ethertype == ether_types.ETH_TYPE_ARP:
                a = arp.arp.parser(resto)[0]
                tabla[eth.src] = in_port
                self.ip_to_mac[a.src_ip] = eth.src
                return
            if eth.ethertype != ether_types.ETH_TYPE_IP:
                return
            ip = ipv4.ipv4.parser(resto)[0]
        except Exception:
            self.no_decodificados = getattr(self, "no_decodificados", 0) + 1
            return
        tabla[eth.src] = in_port
        self.ip_to_mac.setdefault(ip.src, eth.src)
        out_port = tabla.get(eth.dst)
        if out_port is not None and self._puerto_de(dpid, ip.src) == in_port:
            self.extra.setdefault(dpid, {}).setdefault((ip.src, ip.proto, out_port), []).append(
                (time.time(), len(msg.data)))          # paquete de vuelta que no cuenta ninguna regla
        if out_port is not None:       # regla (in_port, ipv4_dst, ip_proto) solo si se conoce la salida
            k, ahora = (dpid, in_port, ip.dst, ip.proto), time.monotonic()
            if ahora - self.mandadas.get(k, -1e9) > REPITE_FLOWMOD:
                self.mandadas[k] = ahora
                match = parser.OFPMatch(in_port=in_port, eth_type=ether_types.ETH_TYPE_IP, ipv4_dst=ip.dst,
                                        ip_proto=ip.proto)
                self.add_flow(dp, PRIO_FWD, match, [parser.OFPActionOutput(out_port)], idle_timeout=self.idle,
                              hard_timeout=HARD_FWD)
            else:
                self.flowmod_evitados += 1
        actions = [parser.OFPActionOutput(out_port if out_port is not None else ofp.OFPP_FLOOD)]
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port,
                                        actions=actions, data=data))

    # -------------------------------- sondeo --------------------------------
    def _monitor(self):
        t_sig = time.monotonic()
        while True:
            self.n_sondeo += 1
            self.lee_hosts()
            if self.n_sondeo % 60 == 0:
                lim = time.monotonic() - 10
                self.mandadas = {k: t for k, t in self.mandadas.items() if t > lim}
            for dpid, dp in list(self.datapaths.items()):
                if self.solo_borde and dpid not in self.host_port:
                    continue
                p = self.pendiente.get(dpid)
                if p is not None and self.n_sondeo - p[1] < ESPERA_MAX:
                    self.saltados += 1              # aun no ha contestado al anterior
                    continue
                parser = dp.ofproto_parser
                req = parser.OFPFlowStatsRequest(dp)
                dp.set_xid(req)
                self.pendiente[dpid] = (req.xid, self.n_sondeo)
                self.partes[(dpid, req.xid)] = []
                dp.send_msg(req)
            t_sig += X
            ahora = time.monotonic()
            while t_sig <= ahora:          # si va con retraso, se salta los sondeos perdidos
                t_sig += X
            hub.sleep(t_sig - ahora)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply_handler(self, ev):
        msg = ev.msg
        dp = msg.datapath
        clave = (dp.id, msg.xid)
        self.partes.setdefault(clave, []).extend(msg.body)
        if msg.flags & dp.ofproto.OFPMPF_REPLY_MORE:
            return
        cuerpo = self.partes.pop(clave)
        if self.pendiente.get(dp.id, (None,))[0] == msg.xid:
            del self.pendiente[dp.id]
        self.procesa(dp, cuerpo)

    def _puerto_de(self, dpid, ip):
        if self.solo_borde:
            return self.host_port.get(dpid, {}).get(ip)
        return self.mac_to_port.get(dpid, {}).get(self.ip_to_mac.get(ip))

    def puertos_host(self, dpid):
        if self.solo_borde:
            return self.host_port.get(dpid, {})
        tabla = self.mac_to_port.get(dpid, {})
        return {ip: tabla[mac] for ip, mac in self.ip_to_mac.items() if mac in tabla}

    def procesa(self, dp, cuerpo):
        t0 = time.perf_counter()
        parser = dp.ofproto_parser
        reglas, bloq = [], set()
        for st in cuerpo:
            m = st.match
            if "ipv4_dst" not in m or "ip_proto" not in m or "in_port" not in m:
                continue
            k = (m["in_port"], m["ipv4_dst"], m["ip_proto"])
            if st.priority == PRIO_DROP:
                bloq.add(k)
                continue
            if st.priority != PRIO_FWD:
                continue
            out = None
            for ins in st.instructions:
                for a in getattr(ins, "actions", []):
                    if isinstance(a, parser.OFPActionOutput):
                        out = a.port
                        break
            reglas.append((k[0], k[1], k[2], out, st.packet_count, st.byte_count,
                           st.duration_sec + st.duration_nsec * 1e-9))
        ahora = time.monotonic()
        dt = self.drop_t.setdefault(dp.id, {})
        for k in [k for k, t in dt.items() if ahora - t >= 2 * X]:
            del dt[k]
        ya = bloq | set(dt)            # drops que estan en el switch o que se acaban de mandar
        filas = self.estado.setdefault(dp.id, EstadoSwitch()).actualiza(reglas, self.puertos_host(dp.id),
                                                                        self.extra.pop(dp.id, None), time.time())
        filas = [f for f in filas if f[0] not in ya]
        t1 = time.perf_counter()
        nuevas = 0
        if filas:
            pred = self.bin.predice([f[1] for f in filas])
            if GUARDA_VARIABLES:
                pun = self.bin.puntua([f[1] for f in filas])
                t_v = time.time()
                for (k, v, ns), p, q in zip(filas, pred, pun):
                    self.w_var.writerow([f"{t_v:.3f}", dp.id, k[0], k[1], k[2], ns, int(p), f"{q:.4f}"]
                                        + [f"{v[f]:.6g}" for f in FEATS])
                self.f_var.flush()
            atq = [f for f, p in zip(filas, pred) if p == self.ataque]
            if atq:
                clases = (self.multi.predice([f[1] for f in atq]) if self.multi else [None] * len(atq))
                t_ep = time.time()
                for (k, v, ns), c in zip(atq, clases):
                    xid = self.bloquea(dp, k)
                    nombre = self.multi.clases[c] if c is not None else ""
                    med = self.medidor()
                    if med is not None:
                        med.registra_drop(t_ep, dp.id, k, ns, nombre, xid, v["Flow Duration"])
                    self.w_bloq.writerow([f"{t_ep:.3f}", dp.id, k[0], k[1], k[2], ns, nombre,
                                          f"{v['Flow Duration']:.3f}", v["Total Fwd Packets"],
                                          v["Total Backward Packets"], f"{v['Fwd Packets/s']:.1f}"])
                    if VERBOSO:
                        self.logger.info("BLOQUEO s%s puerto %s -> %s proto %s (sondeo %d, %s)",
                                         dp.id, k[0], k[1], k[2], ns, nombre)
                nuevas = len(atq)
                self.f_bloq.flush()
        t2 = time.perf_counter()
        self.w_son.writerow([f"{time.time():.3f}", dp.id, self.n_sondeo, len(reglas), len(filas), nuevas,
                             f"{1e3 * (t1 - t0):.3f}", f"{1e3 * (t2 - t1):.3f}", f"{1e3 * (t2 - t0):.3f}",
                             self.saltados, self.flowmod_evitados])
        self.f_son.flush()

    def bloquea(self, dp, k):
        parser = dp.ofproto_parser
        match = parser.OFPMatch(in_port=k[0], eth_type=ether_types.ETH_TYPE_IP, ipv4_dst=k[1], ip_proto=k[2])
        self.add_flow(dp, PRIO_DROP, match, [], idle_timeout=self.idle, hard_timeout=DROP_HARD)
        self.drop_t.setdefault(dp.id, {})[k] = time.monotonic()
        req = parser.OFPBarrierRequest(dp)       # la respuesta llega cuando el switch ya ha aplicado el drop
        dp.send_msg(req)
        return req.xid

    def medidor(self):
        if self._medidor is None:
            self._medidor = app_manager.lookup_service_brick("MedidorDDoS") or False
        return self._medidor or None

    # ------------------------------ barrido ARP ------------------------------
    def _cidr_hosts(self, cidr):
        try:
            net, mask = cidr.split("/")
            if mask != "24":
                return []
            a, b, c, _ = [int(x) for x in net.split(".")]
            return [f"{a}.{b}.{c}.{i}" for i in range(1, 255)]
        except ValueError:
            return []

    def arp_sweep_to_Ctrl(self, dp, vip_ip, vip_mac, cidr, gap=0.03):
        """ARP request a toda la /24 desde la IP/MAC virtual para aprender donde esta cada host;
        al acabar, el ARP pasa a NORMAL."""
        ofp, parser = dp.ofproto, dp.ofproto_parser
        for target in self._cidr_hosts(cidr):
            if target == vip_ip:
                continue
            p = packet.Packet()
            p.add_protocol(ethernet.ethernet(dst="ff:ff:ff:ff:ff:ff", src=vip_mac,
                                             ethertype=ether_types.ETH_TYPE_ARP))
            p.add_protocol(arp.arp(opcode=arp.ARP_REQUEST, src_mac=vip_mac, src_ip=vip_ip,
                                   dst_mac="00:00:00:00:00:00", dst_ip=target))
            p.serialize()
            dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER, in_port=ofp.OFPP_CONTROLLER,
                                            actions=[parser.OFPActionOutput(ofp.OFPP_FLOOD)], data=p.data))
            hub.sleep(gap)
        hub.sleep(0.1)
        self.logger.info("barrido ARP del switch %s terminado", dp.id)
        self.add_flow(dp, 1, parser.OFPMatch(eth_type=ether_types.ETH_TYPE_ARP),
                      [parser.OFPActionOutput(ofp.OFPP_NORMAL)])


if __name__ == "__main__":
    import sys
    from os_ken.cmd import manager
    apps = [os.path.abspath(__file__)] + ([os.path.join(DIR, "medidor.py")] if CON_MEDIDOR else [])
    if "--salida" in sys.argv:                  # python controlador_ddos.py --salida log_ctrl/escalado
        os.environ["_DDOS_SALIDA"] = os.path.abspath(sys.argv[sys.argv.index("--salida") + 1])
    if "--X" in sys.argv:                       # python controlador_ddos.py --X 0.5
        os.environ["_DDOS_X_ARRANQUE"] = sys.argv[sys.argv.index("--X") + 1]
    sys.argv = [sys.argv[0], "--ofp-tcp-listen-port", str(PUERTO_OF)] + apps
    manager.main()