#!/usr/bin/env python3
# lanza_ataques.py v2.5 (2026-12-22)
#
# Lanza los ataques para el metodo propuesto (el baseline del paper, CICFlowMeter,
# se mide aparte con paso5_consumo_cfm.py y paso5b_escalado_cfm.py).
# Se ejecuta con sudo en el portatil de Mininet. NO mide nada: las medidas las
# hace medidor.py en el portatil del controlador.
#
# Topologia tree,depth con fanout 2. El atacante es siempre h1 (no genera trafico
# benigno) y la victima el ultimo host (ramas opuestas: el ataque cruza
# 2*depth-1 switches). Trafico benigno de fondo como en el paper anterior: iperf
# TCP entre pares al azar sin h1, de 1 a 5 s, puertos 4000-6000, cada 0.5-2 s.
# Cada CICLO s (60) lanza un ataque de 15 s y deja descansar la red el resto del
# minuto; con --ataques a,b,c los va alternando. Dos modos:
#   --modo pcap  (por defecto) reproduce con tcpreplay los fragmentos del dia de
#       test de CIC que deja prepara_pcaps.py en pcaps/: h1 manda la ida y la
#       victima la vuelta grabada (con iptables para que sus kernels no contesten).
#       La victima tiene la IP/MAC de pcaps.json (10.0.0.200) en todas las
#       profundidades. Enlaces sin limite por defecto.
#   --modo hping hping3 desde h1 (syn, udp, ldap, icmp); enlaces de 10 Mbit/s.
#
# Al montar la red escribe hosts.json en la carpeta de este script, que es donde
# lo busca el controlador (lo relee cuando cambia). Si el controlador esta en
# otra maquina, genera el fichero con --solo-hosts y copialo alli.
#
# Uso: arranca primero el controlador (python controlador_ddos.py) y luego:
#        sudo python3 lanza_ataques.py --depth 4 --n 15                      (PCAP de CIC, todos alternados)
#        sudo python3 lanza_ataques.py --depth 4 --ataques Syn,LDAP --n 6
#        sudo python3 lanza_ataques.py --depth 4 --modo hping --ataques syn --n 3
#        (--ctrl IP si el controlador esta en otra maquina)
# Necesita: Mininet, Open vSwitch, iperf (v2), tcpreplay (modo pcap) o hping3 (modo hping).
#   Si algo se queda colgado: sudo mn -c
#

import os
import sys
import json
import shutil
import time
import random
import argparse
import threading
import subprocess
from functools import partial

from mininet.net import Mininet
from mininet.topolib import TreeTopo
from mininet.node import RemoteController, OVSSwitch
from mininet.link import Link, TCLink
from mininet.log import setLogLevel

ATAQUES = {                       # opciones de hping3
    "syn":  "-S -p 80",
    "udp":  "--udp -p 53 -d 100",
    "ldap": "--udp -s 389 -k -p 40000 -d 1000",   # respuestas reflejadas tipo LDAP
    "icmp": "--icmp",                             # ojo: no hay ICMP de ataque en CIC
}


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, required=True, help="profundidad del arbol (2, 4, 6)")
    p.add_argument("--ctrl", default="127.0.0.1", help="IP del controlador (por defecto, esta misma maquina)")
    p.add_argument("--puerto", type=int, default=6653)
    p.add_argument("--modo", choices=["pcap", "hping"], default="pcap")
    p.add_argument("--ataques", default="", help="lista separada por comas que se alternan; vacio = todos los de "
                   "pcaps.json (modo pcap) o syn (modo hping)")
    p.add_argument("--pcaps", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "pcaps"))
    p.add_argument("--n", type=int, default=10, help="cuantos ataques se lanzan en total (uno por ciclo de 60 s)")
    p.add_argument("--dur", type=float, default=15, help="duracion de cada ataque (s), hping3 o tcpreplay")
    p.add_argument("--multiplicador", type=float, default=1.0,
                   help="modo pcap: tasa del ataque = m x la del PCAP (tcpreplay --multiplier)")
    p.add_argument("--salida", default="", help="carpeta para el lanzador_ (por defecto log_ctrl/)")
    p.add_argument("--ciclo", type=float, default=60, help="s entre el inicio de dos ataques")
    p.add_argument("--desfase", type=float, default=5,
                   help="cada ataque empieza entre 0 y esto s despues de su minuto (al azar), para no ir en fase "
                        "con el sondeo del controlador; 0 = sin desfase")
    p.add_argument("--tasa", type=float, default=0, help="paquetes/s del ataque; 0 = --flood")
    p.add_argument("--spoof", action="store_true", help="hping3 --rand-source (la victima no puede contestar)")
    p.add_argument("--espera", type=float, default=12, help="s de espera tras conectar los switches")
    p.add_argument("--calentamiento", type=float, default=30, help="s de trafico benigno antes del 1er ataque")
    p.add_argument("--prob-victima", type=float, default=0.0,
                   help="prob. extra de que un iperf benigno vaya a la victima (ademas de salir al azar)")
    p.add_argument("--victima-sin-benigno", action="store_true",
                   help="la victima no recibe ni manda trafico benigno (el ataque siempre crea su regla)")
    p.add_argument("--sin-benigno", action="store_true")
    p.add_argument("--bw", type=float, default=None,
                   help="Mbit/s de los enlaces (TCLink); 0 = sin limite; por defecto 0 en pcap y 10 en hping")
    p.add_argument("--tasa-benigno", default="1M", help="iperf -b de cada flujo benigno ('' = sin limite)")
    p.add_argument("--solo-hosts", action="store_true", help="solo escribe hosts_tree<d>.json y sale")
    p.add_argument("--semilla", type=int, default=1)
    return p.parse_args()


def puerto_sw(h):
    """(switch, interfaz del switch, numero de puerto) donde esta conectado el host."""
    i = h.defaultIntf()
    si = i.link.intf2 if i.link.intf1 is i else i.link.intf1
    return si.node, si, si.node.ports[si]


def guarda_hosts(net, fichero, depth=None):
    m = {h.IP(): [int(puerto_sw(h)[0].dpid, 16), puerto_sw(h)[2]] for h in net.hosts}
    if depth is not None:
        m["_topo"] = {"tipo": "tree", "depth": depth, "fanout": 2}
    sws = set(net.switches)
    m["_enlaces"] = [[int(l.intf1.node.dpid, 16), l.intf1.node.ports[l.intf1],
                      int(l.intf2.node.dpid, 16), l.intf2.node.ports[l.intf2]]
                     for l in net.links if l.intf1.node in sws and l.intf2.node in sws]
    m["_macs"] = {h.IP(): h.MAC() for h in net.hosts}
    json.dump(m, open(fichero, "w"), indent=1)
    return m


def red(a, con_controlador=True):
    topo = TreeTopo(depth=a.depth, fanout=2, lopts={"bw": a.bw} if a.bw else {})
    net = Mininet(topo=topo, switch=partial(OVSSwitch, protocols="OpenFlow13"), controller=None,
                  link=TCLink if a.bw else Link, autoSetMacs=True, autoStaticArp=True, build=False)
    if con_controlador:
        net.addController("c0", controller=RemoteController, ip=a.ctrl, port=a.puerto)
    net.build()
    return net


def sin_offload(net):
    """Sin TSO/GSO/GRO, los paquetes son de tamano real (<= MTU), como en una red y en CIC; con offload
    iperf manda supersegmentos de hasta 64 KB que OVS cuenta como un paquete."""
    opc = "tso off gso off gro off"
    for h in net.hosts:
        for i in h.intfList():
            if i.name != "lo":
                h.cmd(f"ethtool -K {i.name} {opc} > /dev/null 2>&1")
    for sw in net.switches:
        for i in sw.intfList():
            if i.name != "lo":
                subprocess.run(f"ethtool -K {i.name} {opc}", shell=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    h = net.hosts[0]
    out = h.cmd(f"ethtool -k {h.defaultIntf().name} | grep -E 'tcp-segmentation-offload|generic-segmentation'")
    print("offload en", h.defaultIntf().name, ":", " ".join(out.split()))


def benigno(net, atacante, victima, a, parar, rnd):
    hosts = [h for h in net.hosts if h is not atacante and not (a.victima_sin_benigno and h is victima)]
    while not parar.is_set():
        src = rnd.choice(hosts)
        if rnd.random() < a.prob_victima and src is not victima and not a.victima_sin_benigno:
            dst = victima
        else:
            otros = [h for h in hosts if h is not src and not (a.victima_sin_benigno and h is victima)]
            if not otros:
                parar.wait(0.5)
                continue
            dst = rnd.choice(otros)
        port, dur = rnd.randint(4000, 6000), rnd.randint(1, 5)
        dst.cmd(f"timeout {dur + 5} iperf -s -p {port} > /dev/null 2>&1 &")
        b = f" -b {a.tasa_benigno}" if a.tasa_benigno else ""
        src.cmd(f"(sleep 0.2; iperf -c {dst.IP()} -p {port} -t {dur}{b}) > /dev/null 2>&1 &")
        parar.wait(rnd.uniform(0.5, 2.0))


def cambia_victima(net, dirs):
    """Modo pcap: la victima con la IP/MAC de los PCAP reescritos."""
    if not dirs:
        return
    v = net.hosts[-1]
    v.setIP(dirs["victima_ip"], prefixLen=8)
    v.setMAC(dirs["victima_mac"])
    if net.hosts[0].IP() != dirs["h1_ip"]:
        sys.exit(f"h1 tiene {net.hosts[0].IP()} y los PCAP esperan {dirs['h1_ip']}")
    net.staticArp()

DIR = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(DIR, "log_ctrl")


def de_usuario(f):
    """Los ficheros que escribe sudo, para el usuario que lo lanzo."""
    try:
        os.chown(f, int(os.environ.get("SUDO_UID", -1)), int(os.environ.get("SUDO_GID", -1)))
    except (OSError, ValueError):
        pass


def lee_tcpreplay(f):
    """(paquetes, segundos, pps) de la salida de tcpreplay, o Nones."""
    import re
    try:
        t = open(f).read()
    except OSError:
        return None, None, None
    m1 = re.search(r"Actual: (\d+) packets .*? sent in ([\d.]+) seconds", t)
    m2 = re.search(r"Rated: .*?([\d.]+) pps", t)
    return (int(m1.group(1)) if m1 else None, float(m1.group(2)) if m1 else None,
            float(m2.group(1)) if m2 else None)


def escribe_lanzador(fichero, lanzados):
    import csv
    os.makedirs(LOG, exist_ok=True)
    with open(fichero, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "t_lanzado_epoch", "ataque", "multiplicador", "pps_pcap", "pps_nominal",
                    "paquetes_ida", "s_ida", "pps_real_ida", "paquetes_vuelta", "pps_real_vuelta"])
        for x in lanzados:
            pa, sa, ra = lee_tcpreplay(x["log_a"])
            pv, _, rv = lee_tcpreplay(x["log_v"]) if x["log_v"] else (None, None, None)
            w.writerow([x["n"], f"{x['t']:.3f}", x["tipo"], f"{x['m']:g}", f"{x['pps']:.1f}",
                        f"{x['pps'] * x['m']:.1f}", pa, sa, ra, pv, rv])
    de_usuario(fichero)


def main():
    global LOG
    a = args_()
    if a.salida:
        LOG = os.path.abspath(a.salida)
    setLogLevel("warning")
    if a.bw is None:
        a.bw = 0 if a.modo == "pcap" else 10
    lista = [x.strip() for x in a.ataques.split(",") if x.strip()]
    meta, dirs = {}, None
    if a.modo == "pcap":
        f_meta = os.path.join(a.pcaps, "pcaps.json")
        if not os.path.exists(f_meta):
            sys.exit(f"no encuentro {f_meta}: lanza antes prepara_pcaps.py")
        meta = json.load(open(f_meta))
        dirs = meta.pop("_direcciones")
        lista = lista or sorted(meta)
        validos = meta
        if not shutil.which("tcpreplay"):
            sys.exit("falta tcpreplay: sudo apt install tcpreplay")
    else:
        lista = lista or ["syn"]
        validos = ATAQUES
    for x in lista:
        if x not in validos:
            sys.exit(f"ataque desconocido: {x} (hay {', '.join(validos)})")
    if a.solo_hosts:
        net = red(a, con_controlador=False)
        cambia_victima(net, dirs)
        f = f"hosts_tree{a.depth}.json"
        m = guarda_hosts(net, f, a.depth)
        net.stop()
        print(f"{f}: {len(net.hosts)} hosts. Si el controlador esta en otra maquina, copialo alli como hosts.json")
        return

    rnd = random.Random(a.semilla)
    rnd_atq = random.Random(a.semilla + 1)          # desfases de los ataques (aparte del benigno)
    parar = threading.Event()
    net = red(a)
    cambia_victima(net, dirs)
    f_hosts = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hosts.json")
    guarda_hosts(net, f_hosts, a.depth)      # antes de arrancar: el controlador lo lee al conectar
    os.chmod(f_hosts, 0o644)
    time.sleep(1.5)                          # el controlador lo relee en su siguiente sondeo
    net.start()
    lanzados, f_lanz = [], None
    try:
        if not net.waitConnected(timeout=60):
            sys.exit("los switches no conectan con el controlador (IP, puerto 6653, firewall?)")
        sin_offload(net)
        atacante, victima = net.hosts[0], net.hosts[-1]
        sw_v = puerto_sw(victima)[0]
        print(f"tree,{a.depth}: {len(net.hosts)} hosts, {len(net.switches)} switches; atacante {atacante.name} "
              f"({atacante.IP()}), victima {victima.name} ({victima.IP()}, switch {sw_v.name})")
        fecha = time.strftime("%Y%m%d_%H%M%S")
        f_lanz = os.path.join(LOG, f"lanzador_M{a.multiplicador:g}_tree{a.depth}_{fecha}.csv")
        print(f"esperando {a.espera:g} s a que el controlador termine de configurar los switches...")
        time.sleep(a.espera)
        if not a.sin_benigno:
            threading.Thread(target=benigno, args=(net, atacante, victima, a, parar, rnd), daemon=True).start()
            print(f"trafico benigno; calentamiento {a.calentamiento:g} s")
            time.sleep(a.calentamiento)
        ritmo = "--flood" if a.tasa <= 0 else f"-i u{max(1, int(1e6 / a.tasa))}"
        spoof = " --rand-source" if a.spoof else ""
        if a.modo == "pcap":                 # que los kernels de h1 y la victima no contesten
            atacante.cmd(f"iptables -A INPUT -s {victima.IP()} -j DROP")
            victima.cmd(f"iptables -A INPUT -s {atacante.IP()} -j DROP")
        t_ini = time.monotonic()
        for i in range(a.n):
            t_atq = t_ini + i * a.ciclo + rnd_atq.uniform(0, a.desfase)
            time.sleep(max(0.0, t_atq - time.monotonic()))
            tipo = lista[i % len(lista)]
            if a.modo == "pcap":
                m = meta[tipo]
                mul = a.multiplicador
                print(f"{time.strftime('%H:%M:%S')} ataque {i + 1}/{a.n}: {tipo} (PCAP de CIC x{mul:g}, "
                      f"{m['pps_ida'] * mul:,.0f} pps nominales, Down/Up {m['down_up']})")
                ida = os.path.join(a.pcaps, f"ida_{tipo}.pcap")
                vta = os.path.join(a.pcaps, f"vuelta_{tipo}.pcap")
                opc = f"-q --multiplier {mul:g} --loop 0 --duration {int(round(a.dur))}"
                d = m["desfase_vuelta_s"]
                log_a, log_v = f"/tmp/tcpreplay_a_{i + 1}.log", None
                if m["paquetes_vuelta"] and d is not None:
                    espera_v, espera_i = max(0.0, d) / mul, max(0.0, -d) / mul
                    log_v = f"/tmp/tcpreplay_v_{i + 1}.log"
                    victima.cmd(f"(sleep {espera_v:.6f}; tcpreplay {opc} -i {victima.defaultIntf().name} {vta}) "
                                f"> {log_v} 2>&1 &")
                else:
                    espera_i = 0.0
                atacante.cmd(f"(sleep {espera_i:.6f}; tcpreplay {opc} -i {atacante.defaultIntf().name} {ida}) "
                             f"> {log_a} 2>&1 &")
                lanzados.append(dict(n=i + 1, t=time.time() + espera_i, tipo=tipo, m=mul, pps=m["pps_ida"],
                                     log_a=log_a, log_v=log_v))
            else:
                print(f"{time.strftime('%H:%M:%S')} ataque {i + 1}/{a.n}: {tipo} {a.dur:g} s")
                atacante.cmd(f"timeout -s INT {a.dur:g} hping3 {ATAQUES[tipo]} {ritmo}{spoof} {victima.IP()} "
                             f"> /tmp/hping_{i + 1}.log 2>&1 &")
        time.sleep(max(0.0, t_ini + a.n * a.ciclo - time.monotonic()))
        print("fin; los resultados estan en el portatil del controlador (log_ctrl/ataques_*.csv)")
    finally:
        parar.set()
        subprocess.run("pkill -f 'iperf -'; pkill hping3; pkill tcpreplay", shell=True)
        if lanzados and f_lanz:
            escribe_lanzador(f_lanz, lanzados)
            print(f"lanzador: {os.path.basename(f_lanz)}")
        net.stop()


if __name__ == "__main__":
    main()