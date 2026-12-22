#!/usr/bin/env bash
# bateria.sh v1.8 (2026-12-22)
#
# Lanza en ESTA maquina todas las combinaciones de X, depth y multiplicador, una
# detras de otra: para cada una arranca el controlador con --X (en el nucleo
# NUCLEO_CTRL) y los ataques con lanza_ataques.py en el resto de nucleos; al acabar
# para todo y limpia Mininet. Resultados en CARPETA:
#   ataques_/drops_/recursos_/sondeos_/variables_/bloqueos_X<x>_tree<d>_<fecha>.csv  (controlador y medidor)
#   lanzador_M<m>_tree<d>_<fecha>.csv     (tipo, hora y pps reales de cada ataque)
#   consola_X<x>_tree<d>_M<m>.txt         (consola del controlador)
#
# Uso (desde la carpeta PoC, SIN sudo; pide la clave una vez):
#     chmod +x bateria.sh
#     ./bateria.sh
# Cada tanda dura ~ 12 + 30 + N*60 s (con N=10, unos 11-12 min).
#
# Para la grafica de escalado:  XS="1"  DEPTHS="4"  MULTIS="0.25 0.5 1 2 4"  N=10
# Para las baterias de X:       otra CARPETA, los XS y DEPTHS que quieras y MULTIS="1"

# ============================== CONFIGURACION ==============================
CARPETA=""                                     # donde sale todo (relativa a esta carpeta o absoluta); "" = log_ctrl/<EXPERIMENTO>_<fecha>/
EXPERIMENTO="escalado"              # solo si CARPETA="": log_ctrl/<EXPERIMENTO>_<fecha>/
XS="1"                # X a probar (tiene que haber modelos X<x>/ en MODELOS)
DEPTHS="4"                      # profundidades del arbol
MULTIS="0.25 0.5 1 2 4"                         # tasa del ataque = m x la del PCAP de CIC
N=40                                # ataques por tanda
EXTRA="--victima-sin-benigno --tasa-benigno 200k"   # resto de opciones de lanza_ataques.py
PY="${PY:-$HOME/miniforge3/envs/Ken/bin/python}"   # python con os-ken (o: PY=/ruta/a/python ./bateria.sh)
[ -x "$PY" ] || PY=$(command -v python3)            # si no existe ese entorno, el python3 del PATH
NUCLEO_CTRL=0                       # nucleo del controlador
PERFIL="performance"                # perfil de energia durante la bateria ("" = no tocarlo)
# ==========================================================================

cd "$(dirname "$0")" || exit 1
[ -z "$CARPETA" ] && CARPETA="log_ctrl/${EXPERIMENTO}_$(date +%Y%m%d_%H%M)"
mkdir -p "$CARPETA" || exit 1
NC=$(nproc)
[ "$NC" -lt 3 ] && { echo "hacen falta al menos 3 nucleos"; exit 1; }
[ -x "$PY" ] || { echo "no encuentro $PY (cambia PY)"; exit 1; }
RESTO=$(seq 0 $(( NC - 1 )) | grep -vx "$NUCLEO_CTRL" | paste -sd, -)   # nucleos de Mininet

enchufado() {                       # 1 si algun cargador (tipo Mains) esta conectado
    for p in /sys/class/power_supply/*; do
        [ "$(cat "$p/type" 2>/dev/null)" = "Mains" ] && [ "$(cat "$p/online" 2>/dev/null)" = "1" ] && { echo 1; return; }
    done; echo 0
}
PERFIL_ANTES=""
if [ -n "$PERFIL" ]; then
    command -v powerprofilesctl >/dev/null || { echo "no esta powerprofilesctl: pon PERFIL=\"\" o instalalo"; exit 1; }
    PERFIL_ANTES=$(powerprofilesctl get)
    powerprofilesctl set "$PERFIL" || { echo "no he podido poner el perfil $PERFIL"; exit 1; }
fi
restaura() { [ -n "$PERFIL_ANTES" ] && powerprofilesctl set "$PERFIL_ANTES"; }
[ "$(enchufado)" = "1" ] || echo "AVISO: el portatil no esta enchufado: la CPU puede ir mas lenta y salir inflada"
apunta_maquina() {                  # perfil, cargador y MHz medios antes de cada tanda
    local mhz; mhz=$(awk -F: '/MHz/ {s+=$2; n++} END {if (n) printf "%.0f", s/n}' /proc/cpuinfo)
    echo "$(date +%Y-%m-%d_%H:%M:%S) X=$1 depth=$2 m=$3 perfil=$(powerprofilesctl get 2>/dev/null) enchufado=$(enchufado) MHz=$mhz" >> "$CARPETA/maquina.txt"
}

sudo -v || exit 1                                   # clave una sola vez
( while true; do sudo -n true; sleep 50; kill -0 $$ 2>/dev/null || exit; done ) 2>/dev/null &
MANTIENE=$!

CTRL=""
para_ctrl() {
    [ -n "$CTRL" ] && kill "$CTRL" 2>/dev/null && { for i in $(seq 10); do kill -0 "$CTRL" 2>/dev/null || break; sleep 1; done; kill -9 "$CTRL" 2>/dev/null; }
    CTRL=""
}
trap 'echo; echo "interrumpido"; para_ctrl; sudo mn -c >/dev/null 2>&1; kill $MANTIENE 2>/dev/null; restaura; exit 1' INT TERM

echo "bateria: X = $XS | depth = $DEPTHS | m = $MULTIS | $N ataques -> $CARPETA/"
echo "         controlador en nucleo $NUCLEO_CTRL, Mininet en $RESTO; perfil $(powerprofilesctl get 2>/dev/null), enchufado=$(enchufado)"
for x in $XS; do
  for d in $DEPTHS; do
    for m in $MULTIS; do
      CONS="$CARPETA/consola_X${x}_tree${d}_M${m}.txt"
      echo; echo "=== $(date +%H:%M:%S)  X=$x  depth=$d  m=$m ==="
      apunta_maquina "$x" "$d" "$m"
      sudo mn -c >/dev/null 2>&1
      while ss -ltn | grep -q ':6653 '; do echo "  el 6653 sigue ocupado, espero..."; sleep 2; done

      sudo python3 lanza_ataques.py --depth "$d" --solo-hosts >/dev/null 2>&1 && sudo cp "hosts_tree${d}.json" hosts.json \
          || { echo "  no he podido generar hosts_tree${d}.json"; continue; }
      sudo mn -c >/dev/null 2>&1
      taskset -c "$NUCLEO_CTRL" "$PY" controlador_ddos.py --X "$x" --salida "$CARPETA" > "$CONS" 2>&1 &
      CTRL=$!
      for i in $(seq 30); do ss -ltn | grep -q ':6653 ' && break; sleep 1; done
      if ! kill -0 "$CTRL" 2>/dev/null || ! ss -ltn | grep -q ':6653 '; then
          echo "  el controlador no arranca; mira $CONS"; tail -5 "$CONS"
          para_ctrl; continue
      fi

      sudo taskset -c "$RESTO" python3 lanza_ataques.py --depth "$d" --n "$N" --multiplicador "$m" \
          --salida "$CARPETA" $EXTRA
      sleep 3                                      # que el medidor cierre el ultimo episodio
      echo "  ataques mitigados (consola): $(grep -c 'mitigado en' "$CONS") de $N"
      para_ctrl
      sudo mn -c >/dev/null 2>&1
      sleep 5
    done
  done
done
kill $MANTIENE 2>/dev/null
restaura
echo; echo "bateria terminada $(date +%H:%M:%S). Resultados en $CARPETA/"