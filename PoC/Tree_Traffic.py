#!/usr/bin/python

from mininet.net import Mininet
from mininet.topolib import TreeTopo
from mininet.node import RemoteController, OVSKernelSwitch
from mininet.log import setLogLevel, info
from mininet.cli import CLI
from mininet.term import makeTerms

import random
import time


def run(depth=3, wait_start=5, n_flows=20):
    setLogLevel('info')

    topo = TreeTopo(depth=depth, fanout=2)
    net = None

    try:
        net = Mininet(
            topo=topo,
            controller=lambda name: RemoteController(
                name, ip='127.0.0.1', port=6653
            ),
            switch=OVSKernelSwitch,
            autoSetMacs=True,
            autoStaticArp=True
        )

        net.start()

        info('*** Links:\n')
        for l in net.links:
            info('  %s\n' % l)

        hosts = net.hosts
        info('*** Hosts: %s\n' % [h.name for h in hosts])

        # xterm solo en h1 (atacante)
        h1 = net.get('h1')
        makeTerms([h1])

        # hosts para tráfico aleatorio, excluyendo h1
        hosts_no_h1 = [h for h in hosts if h.name != 'h1']

        info('*** Waiting %d seconds before starting random traffic\n'
             % wait_start)
        time.sleep(wait_start)

        # Generar n_flows flujos aleatorios (sin hilos)
        for i in range(n_flows):
            if len(hosts_no_h1) < 2:
                break

            src, dst = random.sample(hosts_no_h1, 2)
            duration = random.uniform(1.0, 5.0)
            port = random.randint(4000, 6000)

            info('*** [%d/%d] Traffic: %s -> %s for %.1fs on port %d\n'
                 % (i + 1, n_flows, src.name, dst.name, duration, port))

            # servidor iperf3
            dst.cmd('iperf -s -p %d >/dev/null 2>&1 &' % port)
            time.sleep(0.2)

            # cliente iperf3
            src.cmd(
                'iperf -c %s -p %d -t %.1f -n 100K -l 512 '
                '> /dev/null 2>&1 &'
                % (dst.IP(), port, duration)
            )

            time.sleep(random.uniform(0.5, 2.0))

        # CLI para que puedas seguir jugando con la red
        CLI(net)

    finally:
        if net is not None:
            net.stop()


if __name__ == '__main__':
    import sys
    depth = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    wait = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    runs= int(sys.argv[3]) if len(sys.argv) > 3 else 20
    run(depth=depth, wait_start=wait,n_flows=runs)
exi