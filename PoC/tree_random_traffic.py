#!/usr/bin/python

from mininet.net import Mininet
from mininet.topolib import TreeTopo
from mininet.node import RemoteController
from mininet.log import setLogLevel, info
from mininet.cli import CLI
from mininet.term import makeTerms
import random, time

def run(depth=3, wait_start=5):
    setLogLevel('info')

    topo = TreeTopo(depth=depth, fanout=2)
    net = Mininet(
        topo=topo,
        controller=lambda name: RemoteController(
            name, ip='127.0.0.1', port=6653
        )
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

    # (opcional) tráfico aleatorio, sin h1
    hosts_no_h1 = [h for h in hosts if h.name != 'h1']

    info('*** Waiting %d seconds before starting random traffic\n' % wait_start)
    time.sleep(wait_start)

    def random_traffic():
        while True:
            if len(hosts_no_h1) < 2:
                time.sleep(1)
                continue

            src, dst = random.sample(hosts_no_h1, 2)
            duration = random.uniform(1.0, 5.0)
            port = random.randint(4000, 6000)

            info('*** Traffic: %s -> %s for %.1fs on port %d\n'
                 % (src.name, dst.name, duration, port))

            dst.cmd('iperf -s -p %d >/dev/null 2>&1 &' % port)
            time.sleep(0.2)

            src.cmd('iperf -c %s -p %d -t %.1f -n 100K -l 512 >/dev/null 2>&1 &'
                    % (dst.IP(), port, duration))

            time.sleep(random.uniform(0.5, 2.0))

    from threading import Thread
    t = Thread(target=random_traffic)
    t.daemon = True
    t.start()

    CLI(net)
    net.stop()

if __name__ == '__main__':
    import sys
    depth = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    wait  = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    run(depth=depth, wait_start=wait)