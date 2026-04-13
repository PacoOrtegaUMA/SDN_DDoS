from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, tcp, udp, icmp, ether_types,arp
from ryu.lib import hub
from collections import defaultdict
import time

import pickle  
import numpy as np
from sklearn.preprocessing import StandardScaler,MinMaxScaler
import warnings
STATS_INTERVAL =1  # Intervalo de consulta en segundos
Flow_Time=2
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
        
        
        self.datapaths = {}
        self.monitor_thread = hub.spawn(self._monitor)
        #self.monitor_thread = hub.spawn(self._ConARP)

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        self.datapaths[dp.id] = dp
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        
        match = parser.OFPMatch()                        
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER,ofp.OFPCML_NO_BUFFER)]
        self.add_flow(dp, 0, match, actions,0,0)
        
        match_any_arp = parser.OFPMatch(eth_type=0x0806)
        actions_any_arp = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER),
                           parser.OFPActionOutput(ofp.OFPP_FLOOD)]
        self.add_flow(dp, 1, match_any_arp, actions_any_arp, 0, 0)
        
        #ignoramos paquetes LLDP
        match_lldp = parser.OFPMatch(eth_type=ether_types.ETH_TYPE_LLDP)
        self.add_flow(dp, 1, match_lldp, [], 0, 0)
        hub.spawn(self.arp_sweep_to_Ctrl, dp, self.Ctrl_ip, self.Ctrl_mac, "10.0.0.0/24", 0.03)
        
           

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
                self.logger.info("PacketIn recibido en Switch %s: src_ip=%s dst_ip=%s",dpid, ip_src, ip_dst)
                dst = eth.dst
                src = eth.src
                self.mac_to_port.setdefault(dpid, {})
                self.mac_to_port[dpid][src] = in_port

                if dst in self.mac_to_port[dpid]:
                    out_port = self.mac_to_port[dpid][dst]
                else:
                    out_port = ofproto.OFPP_FLOOD
                actions = [parser.OFPActionOutput(out_port)]
        
                  
                ip_proto = ip_pkt.proto

                if ip_proto == 6:  # TCP
                    pkt_tcp = pkt.get_protocol(tcp.tcp)
                    match_fwd = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=ip_dst,
                        ip_proto=ip_proto,
                        tcp_dst=pkt_tcp.dst_port)
                elif ip_proto == 17:  # UDP
                    pkt_udp = pkt.get_protocol(udp.udp)
                    match_fwd = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=ip_dst,
                        ip_proto=ip_proto,
                        udp_dst=pkt_udp.dst_port)
                elif ip_proto == 1:
                   # ICMP u otros protocolos IP
                    pkt_icmp = pkt.get_protocol(icmp.icmp)
                    match_fwd = parser.OFPMatch(
                        in_port=in_port, eth_type=0x0800,
                        ipv4_dst=ip_dst,
                        ip_proto=ip_proto)
                else:
                    self.logger.info("PacketIn recibido NO ICMP/TCP/UDP de %s: src_ip=%s dst_ip=%s con Protocolo=%s",dpid, ip_src, ip_dst,ip_proto )
                    return
                self.add_flow(datapath, 10, match_fwd, actions, idle_timeout=Flow_Time, hard_timeout=0)


                data = None
                if msg.buffer_id == ofproto.OFP_NO_BUFFER:
                    data = msg.data

                out = parser.OFPPacketOut(
                    datapath=datapath, buffer_id=msg.buffer_id,
                    in_port=in_port, actions=actions, data=data
                )
                datapath.send_msg(out)

    def add_flow(self, datapath, priority, match, actions, idle_timeout=60, hard_timeout=0):
        #self.logger.info("Instalando flow en switch %s: match=%s actions=%s", datapath.id, match, actions)
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath, priority=priority,
            match=match, instructions=inst,
            idle_timeout=idle_timeout, hard_timeout=hard_timeout
        )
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
        entradas_dict = {}  # clave: (src,dst,proto) → entrada completa
        entradas = []       # lista para almacenar todas las entradas en orden
        
        
        for stat in ev.msg.body:
            if 'ipv4_dst' not in stat.match:  # solo necesitamos destino para identificar el objetivo
                continue
            in_port = stat.match.get('in_port', 0)
            dst_ip = stat.match['ipv4_dst']
            ip_proto = stat.match.get('ip_proto', 0)
            acciones = []


            for inst in stat.instructions:
                if hasattr(inst, 'actions'):
                    acciones += [a.__class__.__name__ for a in inst.actions]
            if ip_proto == 6:  # TCP
                l4_dst = stat.match.get('tcp_dst', 0)
            elif ip_proto == 17:  # UDP
                l4_dst = stat.match.get('udp_dst', 0)
            else:  # ICMP u otros
                l4_dst = 0
            key = (in_port, dst_ip, ip_proto, l4_dst)

            duration          = stat.duration_sec + stat.duration_nsec / 1e9
            total_fwd_packets = stat.packet_count
            total_len_fwd     = stat.byte_count

            total_bwd_packets = 0
            total_len_bwd     = 0

            flow_bps = (total_len_fwd + total_len_bwd) / duration if duration > 0 else 0
            flow_pps = (total_fwd_packets + total_bwd_packets) / duration if duration > 0 else 0
            fwd_pps  = total_fwd_packets / duration if duration > 0 else 0
            bwd_pps  = 0

            avg_pkt_size = ((total_len_fwd + total_len_bwd) /
                            (total_fwd_packets + total_bwd_packets)
                if (total_fwd_packets + total_bwd_packets) > 0 else 0)
            
            down_up_ratio = (total_len_bwd / total_len_fwd) if total_len_fwd > 0 else 0

            entrada = [
                None, dst_ip,in_port,l4_dst,acciones,ip_proto, duration, 
                total_fwd_packets, total_bwd_packets,
                total_len_fwd, total_len_bwd,
                flow_bps, flow_pps, fwd_pps, bwd_pps,
                avg_pkt_size, down_up_ratio
            ]

            entradas_dict[key] = {'data': entrada}
            entradas.append(entrada)

        #self.logger.info("Entradas generadas para el modelo: %s", entradas)
        
        
        # quitamos src_ip, dst_ip (posiciones 0 y 1) → nos quedamos con 12 valores + ip_proto
        X = [entrada[5:] for entrada in entradas]  # desde ip_proto hasta down_up_ratio
        X_array = np.array(X)
        if len(X_array) == 0:
            #self.logger.warning("No hay datos para escalar en esta iteración, se omite entrenamiento.")
            return
       
        X_train_scaled = scaler.transform(X_array)
        y_pred = modelo.predict(X_train_scaled)
        self.logger.info("Features: %s, pred=%d", X_array[0], y_pred[0])
        for entrada, pred in zip(entradas, y_pred):
            in_port, dst_ip,l4_dst,acciones,ip_proto = entrada[2], entrada[1],entrada[3],entrada[4],entrada[5]
            es_drop = (len(acciones) == 0)

            if pred ==1:
                if not es_drop:
                    if ip_proto == 6:  # TCP
                        match_fwd = parser.OFPMatch(
                            in_port=in_port, eth_type=0x0800,
                            ipv4_dst=dst_ip,ip_proto=ip_proto,
                            tcp_dst=l4_dst)
                    elif ip_proto == 17:  # UDP
                        match_fwd = parser.OFPMatch(
                            in_port=in_port, eth_type=0x0800,
                            ipv4_dst=dst_ip,ip_proto=ip_proto,
                            udp_dst=l4_dst)
                    elif ip_proto == 1:
                       # ICMP u otros protocolos IP
                        match_fwd = parser.OFPMatch(
                            in_port=in_port, eth_type=0x0800,
                            ipv4_dst=dst_ip,ip_proto=ip_proto)
                    else:
                        self.logger.info("PacketIn recibido NO ICMP/TCP/UDP de %s: src_ip=%s dst_ip=%s con Protocolo=%s",dpid, ip_src, ip_dst,ip_proto )
                        return
                    self.add_flow(dp, 10, match_fwd, [], idle_timeout=Flow_Time, hard_timeout=0)
                    self.logger.info("Bloqueando Switch %s Puerto %s a IP %s puerto %s clasificado como: %d",dpid, in_port, dst_ip,l4_dst, pred)
                else:
                    self.logger.info("Trafico ya bloqueado del Switch %s Puerto %s a IP %s puerto %s clasificado como: %d",dpid, in_port, dst_ip,l4_dst, pred)
                    continue
            else:
                self.logger.info("Flujo del Switch %s Puerto %s a IP %s puerto %s clasificado como: %d",dpid, in_port, dst_ip,l4_dst, pred)
                continue
                
    def _cidr_hosts(self, cidr):
        # simple: solo /24 soportado aqui
        try:
            net, mask = cidr.split('/')
            if mask != '24':
                return []
            a,b,c,d = [int(x) for x in net.split('.')]
            base = "%d.%d.%d." % (a,b,c)
            return [base + str(i) for i in range(1,255)]
        except:
            return []

    def arp_sweep_to_Ctrl(self, datapath, vip_ip,vip_mac,cidr, gap=0.03,
                     install_arp_to_controller=True,
                     set_arp_to_normal_after=True):
        """
        Realiza un ARP-sweep sobre cidr enviando ARP requests con SPA=vip_ip, SHA=vip_mac.
        Opcional: instala temporalmente una flow rule que manda ARP al controller para
        captar las respuestas.
        """
        ofp = datapath.ofproto
        parser = datapath.ofproto_parser
        dpid = datapath.id

        targets = self._cidr_hosts(cidr)
        # evita preguntar por la VIP misma (no necesario)
        try:
            targets.remove(vip_ip)
        except ValueError:
            pass
        for target in targets:
            # ethernet
            eth = ethernet.ethernet(dst="ff:ff:ff:ff:ff:ff",
                                    src=vip_mac,
                                    ethertype=ether_types.ETH_TYPE_ARP)
            # arp request: spa = vip_ip, sha = vip_mac, tpa = target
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
        #Cualquier otro ARP -> Normal
        match_any_arp = parser.OFPMatch(eth_type=0x0806)
        actions_any_arp = [parser.OFPActionOutput(ofp.OFPP_NORMAL)]
        self.logger.info("Configurando ARP del switch %s",dpid)
        self.add_flow(datapath, 1, match_any_arp, actions_any_arp, 0, 0) 