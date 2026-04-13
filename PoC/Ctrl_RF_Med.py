from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, tcp, udp, icmp, ether_types, arp
from ryu.lib import hub
import psutil
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
import time

STATS_INTERVAL = 1.5  # Intervalo de consulta en segundos
Flow_Time = 1 
warnings.filterwarnings("ignore", category=UserWarning)

with open('rf.pkl', 'rb') as f:
    modelo = pickle.load(f)
with open('scaler_entrenado.pkl', 'rb') as g:
    scaler = pickle.load(g)


class FullLearningSwitchWithStats(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(FullLearningSwitchWithStats, self).__init__(*args, **kwargs)
        # tabla MAC a puerto por cada switch (dpid)
        self.mac_to_port = {}
        self.ip_to_mac = {}
        # VIP del gateway virtual
        self.Ctrl_ip = "10.0.0.254"
        self.Ctrl_mac = "aa:bb:cc:dd:ee:ff"

        self.next_cookie=0
        self.datapaths = {}
        self.proc = psutil.Process()
        self.monitor_thread = hub.spawn(self._monitor)
        # self.monitor_thread = hub.spawn(self._ConARP)
        self.cpu_thread = hub.spawn(self._monitor_cpu)
        self.mem_thread = hub.spawn(self._monitor_mem)

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        self.datapaths[dp.id] = dp
        ofp = dp.ofproto
        parser = dp.ofproto_parser

        # Regla por defecto: mandar todo al controlador
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                          ofp.OFPCML_NO_BUFFER)]
        self.add_flow(dp, 0, match, actions, 0, 0)

        # ARP al controller (y flood)
        match_any_arp = parser.OFPMatch(eth_type=0x0806)
        actions_any_arp = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                                  ofp.OFPCML_NO_BUFFER),
                           parser.OFPActionOutput(ofp.OFPP_FLOOD)]
        self.add_flow(dp, 1, match_any_arp, actions_any_arp, 0, 0)

        # ignoramos LLDP
        match_lldp = parser.OFPMatch(eth_type=ether_types.ETH_TYPE_LLDP)
        self.add_flow(dp, 1, match_lldp, [], 0, 0)

        hub.spawn(self.arp_sweep_to_Ctrl, dp, self.Ctrl_ip, self.Ctrl_mac,
                  "10.0.0.0/24", 0.005)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):

        msg = ev.msg
        datapath = msg.datapath
        self.datapaths[datapath.id] = datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match['in_port']
        dpid = datapath.id
        
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        
        if eth.ethertype == ether_types.ETH_TYPE_ARP:
            arp_pkt = pkt.get_protocol(arp.arp)
            if arp_pkt:
                self.mac_to_port.setdefault(dpid, {})
                self.mac_to_port[dpid][eth.src] = in_port
                self.ip_to_mac[arp_pkt.src_ip] = eth.src
            return
        
        elif eth.ethertype == ether_types.ETH_TYPE_IP: # es IPv4
            ip_pkt = pkt.get_protocol(ipv4.ipv4)
            ip_src, ip_dst = ip_pkt.src, ip_pkt.dst
            if ip_pkt:
                #self.logger.info("PacketIn recibido en Switch %s: src_ip=%s dst_ip=%s",dpid, ip_src, ip_dst)
                dst = eth.dst
                src = eth.src
                self.mac_to_port.setdefault(dpid, {})
                self.mac_to_port[dpid][src] = in_port

                if dst in self.mac_to_port[dpid]:
                    out_port = self.mac_to_port[dpid][dst]
                else:
                    out_port = ofproto.OFPP_FLOOD
                actions = [parser.OFPActionOutput(out_port)]
                actions_rev = [parser.OFPActionOutput(in_port)]
                  
                ip_proto = ip_pkt.proto

                if ip_proto == 6:  # TCP
                    pkt_tcp = pkt.get_protocol(tcp.tcp)
                    match_fwd = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=ip_dst, ip_proto=ip_proto,
                        tcp_dst=pkt_tcp.dst_port)
                    match_rev = parser.OFPMatch(
                        in_port=out_port, eth_type=0x0800,
                        ipv4_dst=ip_src, ip_proto=ip_proto,
                        tcp_dst=pkt_tcp.src_port)
                elif ip_proto == 17:  # UDP
                    pkt_udp = pkt.get_protocol(udp.udp)
                    match_fwd = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=ip_dst,ip_proto=ip_proto,
                        udp_dst=pkt_udp.dst_port)
                    match_rev = parser.OFPMatch(
                        in_port=out_port, eth_type=0x0800,
                        ipv4_dst=ip_src, ip_proto=ip_proto,
                        udp_dst=pkt_udp.src_port)
                elif ip_proto == 1:
                   # ICMP u otros protocolos IP
                    pkt_icmp = pkt.get_protocol(icmp.icmp)
                    match_fwd = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=ip_dst, ip_proto=ip_proto)
                    match_rev = parser.OFPMatch(
                        in_port=out_port, eth_type=0x0800,
                        ipv4_dst=ip_src, ip_proto=ip_proto)
                else:
                    self.logger.info("PacketIn recibido NO ICMP/TCP/UDP de %s: src_ip=%s dst_ip=%s con Protocolo=%s",dpid, ip_src, ip_dst,ip_proto )
                    return
                self.next_cookie += 1
                self.add_flow(datapath, 10, match_fwd, actions, 
                              idle_timeout=Flow_Time, hard_timeout=0,cookie=self.next_cookie)
                self.add_flow(datapath,9 , match_rev, actions_rev, 
                              idle_timeout=Flow_Time, hard_timeout=0,cookie=self.next_cookie)
                
                data = None
                if msg.buffer_id == ofproto.OFP_NO_BUFFER:
                    data = msg.data

                out = parser.OFPPacketOut(
                    datapath=datapath, buffer_id=msg.buffer_id,
                    in_port=in_port, actions=actions, data=data
                )
                datapath.send_msg(out)


    def add_flow(self, datapath, priority, match, actions,
                idle_timeout=0, hard_timeout=0,
                cookie=0):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        inst = [parser.OFPInstructionActions(
            ofproto.OFPIT_APPLY_ACTIONS, actions)]

        mod = parser.OFPFlowMod(
            datapath=datapath, priority=priority,
            match=match, instructions=inst,
            idle_timeout=idle_timeout, hard_timeout=hard_timeout,
            cookie=cookie)

        datapath.send_msg(mod)

    def _monitor(self):
        while True:
            for dp in list(self.datapaths.values()):
                self._request_flow_stats(dp)
            hub.sleep(STATS_INTERVAL)

    def _ConARP(self):
        hub.sleep(2)
        for dpid, tabla in self.mac_to_port.items():
            self.logger.info("Switch %s:", dpid)
            for mac, port in tabla.items():
                self.logger.info("  MAC %s --> puerto %s", mac, port)

    def _request_flow_stats(self, datapath):
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply_handler(self, ev):
        dp = ev.msg.datapath
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        dpid = dp.id

        # key = cookie -> flujo agregado F/B
        entradas_dict = {}

        # 1) Recoger stats y ACUMULAR por cookie
        for stat in ev.msg.body:
            # Ignorar cosas que no son IPv4 con dst
            if 'ipv4_dst' not in stat.match:
                continue

            cookie = stat.cookie
            prio = stat.priority
            ip_proto = stat.match.get('ip_proto', 0)

            # Solo nuestras reglas de datos: forward=10, backward=9
            if prio not in (9, 10):
                continue

            pkt_count = stat.packet_count
            byte_count = stat.byte_count
            duration = stat.duration_sec + stat.duration_nsec / 1e9

            # Descartar reglas sin tráfico
            if pkt_count == 0 and byte_count == 0:
                continue

            dst_ip = stat.match['ipv4_dst']
            in_port = stat.match.get('in_port', 0)

            if ip_proto == 6:
                l4_dst = stat.match.get('tcp_dst', 0)
            elif ip_proto == 17:
                l4_dst = stat.match.get('udp_dst', 0)
            else:
                l4_dst = 0

            flow = entradas_dict.setdefault(cookie, {
                'dst_ip': dst_ip,
                'ip_proto': ip_proto,
                'l4_dst': l4_dst,
                'in_port_fwd': None,
                'in_port_bwd': None,
                'acciones': [],
                'fwd_pkts': 0,
                'fwd_bytes': 0,
                'bwd_pkts': 0,
                'bwd_bytes': 0,
                'duration_sum': 0.0,
                'n_rules': 0,
            })

            # forward (prio 10) vs backward (prio 9)
            if prio == 10:
                flow['fwd_pkts'] += pkt_count
                flow['fwd_bytes'] += byte_count
                flow['in_port_fwd'] = in_port
            else:  # prio 9
                flow['bwd_pkts'] += pkt_count
                flow['bwd_bytes'] += byte_count
                flow['in_port_bwd'] = in_port

            flow['duration_sum'] += duration
            flow['n_rules'] += 1

            # Acciones de esta regla
            acciones_regla = []
            for inst in stat.instructions:
                if hasattr(inst, 'actions'):
                    acciones_regla += [a.__class__.__name__ for a in inst.actions]
            if acciones_regla:
                flow['acciones'] = acciones_regla

        # 2) Convertir el diccionario en lista de entradas agregadas
        entradas = []

        for cookie, flow in entradas_dict.items():
            if flow['n_rules'] > 0:
                duration = flow['duration_sum'] / flow['n_rules']
            else:
                duration = 0.0

            if duration <= 0:
                duration = 1e-6  # evitar división por cero

            Fpkts = flow['fwd_pkts']
            Bpkts = flow['bwd_pkts']
            Fbytes = flow['fwd_bytes']
            Bbytes = flow['bwd_bytes']

            flow_bps = (Fbytes + Bbytes) / duration
            flow_pps = (Fpkts + Bpkts) / duration
            fwd_pps = Fpkts / duration
            bwd_pps = Bpkts / duration
            avg_pkt_size = ((Fbytes + Bbytes) / (Fpkts + Bpkts)
                            if (Fpkts + Bpkts) > 0 else 0.0)
            down_up_ratio = (float(Bbytes) / Fbytes) if Fbytes > 0 else 0.0

            entrada = [
                None,                     # 0 src_ip (no lo usamos)
                flow['dst_ip'],           # 1
                flow['in_port_fwd'],      # 2
                flow['l4_dst'],           # 3
                flow['acciones'],         # 4
                flow['ip_proto'],         # 5
                duration,                 # 6
                Fpkts,                    # 7
                Bpkts,                    # 8
                Fbytes,                   # 9
                Bbytes,                   # 10
                flow_bps,                 # 11
                flow_pps,                 # 12
                fwd_pps,                  # 13
                bwd_pps,                  # 14
                avg_pkt_size,             # 15
                down_up_ratio             # 16
            ]

            entradas.append(entrada)

        # 3) Pasar al modelo
        X = [entrada[5:] for entrada in entradas]  # ip_proto..down_up_ratio
        if not X:
            return

        X_array = np.array(X)
        X_train_scaled = scaler.transform(X_array)
        y_pred = modelo.predict(X_train_scaled)

        for entrada, pred in zip(entradas, y_pred):
            in_port = entrada[2]
            dst_ip = entrada[1]
            l4_dst = entrada[3]
            acciones = entrada[4]
            ip_proto = entrada[5]
            es_drop = (len(acciones) == 0)
            if False:
                self.logger.info(
                    "ENTRADA src_ip=%s dst_ip=%s in_port=%s l4_dst=%s acciones=%s "
                    "ip_proto=%d dur=%.4f Fpkts=%d Bpkts=%d Fbytes=%d Bbytes=%d "
                    "Bps=%.1f Pps=%.1f Fpps=%.1f Bpps=%.1f AvgSize=%.1f DownUp=%.4f pred=%d",
                    entrada[0],   # src_ip (None)
                    entrada[1],   # dst_ip
                    entrada[2],   # in_port
                    entrada[3],   # l4_dst
                    entrada[4],   # acciones
                    entrada[5],   # ip_proto
                    entrada[6],   # duration
                    entrada[7],   # Fpkts
                    entrada[8],   # Bpkts
                    entrada[9],   # Fbytes
                    entrada[10],  # Bbytes
                    entrada[11],  # flow_bps
                    entrada[12],  # flow_pps
                    entrada[13],  # fwd_pps
                    entrada[14],  # bwd_pps
                    entrada[15],  # avg_pkt_size
                    entrada[16],  # down_up_ratio
                    pred
                )

            if pred == 1:
                # aquí ya puedes ignorar es_drop y bloquear siempre que el modelo diga 1,
                # o mantener tu lógica
                if ip_proto == 6:
                    match_block = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=dst_ip, ip_proto=ip_proto,
                        tcp_dst=l4_dst)
                elif ip_proto == 17:
                    match_block = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=dst_ip, ip_proto=ip_proto,
                        udp_dst=l4_dst)
                elif ip_proto == 1:
                    match_block = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=dst_ip, ip_proto=ip_proto)
                else:
                    continue

                self.add_flow(dp, 20, match_block, [],
                            idle_timeout=Flow_Time, hard_timeout=0)
                bloqueo_ts = time.time()
                self.logger.info(
                    "BLOQUEO t=%.6f dpid=%s in_port=%s dst_ip=%s l4_dst=%s pred=%d",
                    bloqueo_ts, dpid, in_port, dst_ip, l4_dst, pred
                )
            else:
                continue
                self.logger.info(
                    "Flujo del Switch %s Puerto %s a IP %s puerto %s clasificado como: %d",
                    dpid, in_port, dst_ip, l4_dst, pred
                )

    def _cidr_hosts(self, cidr):
        try:
            net, mask = cidr.split('/')
            if mask != '24':
                return []
            a, b, c, d = [int(x) for x in net.split('.')]
            base = "%d.%d.%d." % (a, b, c)
            return [base + str(i) for i in range(1, 128)]
        except:
            return []

    def arp_sweep_to_Ctrl(self, datapath, vip_ip, vip_mac, cidr, gap=0.03,
                          install_arp_to_controller=True,
                          set_arp_to_normal_after=True):
        ofp = datapath.ofproto
        parser = datapath.ofproto_parser
        dpid = datapath.id

        targets = self._cidr_hosts(cidr)
        try:
            targets.remove(vip_ip)
        except ValueError:
            pass
        for target in targets:
            eth = ethernet.ethernet(dst="ff:ff:ff:ff:ff:ff",
                                    src=vip_mac,
                                    ethertype=ether_types.ETH_TYPE_ARP)
            a = arp.arp(opcode=arp.ARP_REQUEST,
                        src_mac=vip_mac, src_ip=vip_ip,
                        dst_mac="00:00:00:00:00:00", dst_ip=target)
            p = packet.Packet()
            p.add_protocol(eth)
            p.add_protocol(a)
            p.serialize()

            actions = [parser.OFPActionOutput(ofp.OFPP_FLOOD)]
            out = parser.OFPPacketOut(datapath=datapath,
                                      buffer_id=ofp.OFP_NO_BUFFER,
                                      in_port=ofp.OFPP_CONTROLLER,
                                      actions=actions,
                                      data=p.data)
            datapath.send_msg(out)
            hub.sleep(gap)

        hub.sleep(0.1)
        match_any_arp = parser.OFPMatch(eth_type=0x0806)
        actions_any_arp = [parser.OFPActionOutput(ofp.OFPP_NORMAL)]
        self.logger.info("Configurando ARP del switch %s", dpid)
        self.add_flow(datapath, 1, match_any_arp, actions_any_arp, 0, 0)

    def _monitor_cpu(self):
        while True:
            cpu_proc = self.proc.cpu_percent(interval=1)
            self.logger.info("CPU proceso Ryu+ML: %.1f%%", cpu_proc)
            hub.sleep(0.1)

    def _monitor_mem(self):
        while True:
            mem_bytes = self.proc.memory_info().rss
            mem_mb = mem_bytes / (1024 * 1024)
            self.logger.info("Memoria proceso Ryu+ML: %.2f MB", mem_mb)
            hub.sleep(10)