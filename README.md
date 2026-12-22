# Lightweight In-Controller DDoS Detection and Mitigation in SDN

This repository contains the code, trained models and results of the paper
*Lightweight In-Controller DDoS Detection and Mitigation in SDN* (under review).

Archived version of this repository: https://doi.org/10.5281/zenodo.25529242.
Datasets: https://doi.org/10.5281/zenodo.25529600.

The detector runs inside the SDN controller and uses only the counters of
OpenFlow 1.3 rules. The steps are:

- The controller installs one rule per `(in_port, ipv4_dst, ip_proto)` with an
  idle timeout of ⌈3X⌉ s.
- Every X seconds it reads the counters of all live rules and computes twelve
  features.
- An SVM (binary) decides whether to block. XGBoost (multiclass) only labels the
  type of attack.
- A blocked rule gets a drop rule with the same match, higher priority and a
  20 s hard timeout.
- The rules of every switch on the path are classified, so the block moves back
  to the attacker's access switch.

The baseline is CICFlowMeter V4 with flow-level classifiers. Both are trained
on CIC-DDoS2019 (01-12, training day) and tested on 03-11 (test day). The
attacks are labelled by the time windows actually observed in the captures. The
proof of concept runs os-ken 3.1.1 and Mininet, and replays the 03-11 captures
with tcpreplay.

> Code comments, configuration names and console output are in Spanish. Every
> script has a `CONFIGURACION` block at the top with all its parameters, and a
> header that says what it reads, what it writes and how to run it.

## Layout

```
Analysis/   offline pipeline on CIC-DDoS2019 (baseline and proposed method)
PoC/        controller, Mininet launcher and measurement batteries
```

All paths are relative to the folder of each script. The CIC-DDoS2019 data, and
the large datasets created from it, go inside `Analysis/` (see *Data* below).

### Analysis/: common step

| Script | Reads | Writes |
|---|---|---|
| `paso1_describe_ataques.py` | `PCAP_<day>`, `CSVs_<day>` | `descripcion_ataques/`: observed attack windows (`ventanas.csv`), per-attack statistics, per-second profiles |
| `figura_paper.py` | `descripcion_ataques/` | `figuras_paper/trafico_<day>.pdf`: attacker traffic vs. official labels |

### Analysis/: baseline (CICFlowMeter V4 + flow classifiers)

| Script | Reads | Writes |
|---|---|---|
| `paso2_crea_dataset.py` (once with `DIA="01_12"`, once with `"03_11"`) | PCAPs, official CSVs (benign rows only), CICFlowMeter | `dataset_v4_franjas/` (Zenodo) |
| `paso3_entrena_modelos.py` | `dataset_v4_franjas/train_*.csv` | `modelos_v4_franjas/` |
| `paso4_evalua_test.py` | test set and models | `resultados_test_franjas/` |
| `paso5_consumo_cfm.py` | PCAPs, CICFlowMeter | `consumo_cfm/`: time, CPU and memory of CICFlowMeter per 120 s chunk |
| `figura_consumo.py` | `consumo_cfm/trozos.csv` | `figuras_paper/consumo_cfm.pdf` |
| `paso5b_escalado_cfm.py` | PCAPs, CICFlowMeter, `paso5_consumo_cfm.py` | `consumo_cfm_escalado/`: CICFlowMeter cost at 0.25–4× the attack rate, capture duplicates removed |
| `paso6_latencia_baseline.py` | test set and models | `resultados_test_franjas/latencia_baseline.*` |

### Analysis/: proposed method (OpenFlow counters)

| Script | Reads | Writes |
|---|---|---|
| `pasoB1_dataset_openflow.py` | PCAPs, `descripcion_ataques/ventanas.csv` | `dataset_openflow/X<x>/` (Zenodo): emulated flow table, twelve features per rule and poll, capture duplicates removed |
| `pasoB2_entrena_modelos.py` | `dataset_openflow/X<x>/train_*.csv` | `modelos_openflow/X<x>/` |
| `pasoB3_evalua_mitigacion.py` | test set, all rows of 03-11, models | `resultados_openflow/`: row metrics and simulated mitigation per poll |
| `pasoB4_estabilidad_syn.py` | datasets and models | `resultados_openflow/estabilidad_syn/`: seed, counterfactual and split-threshold analysis of SYN |
| `diagnostico_syn.py` | datasets and models (including the `_dil` variant) | `resultados_openflow/diagnostico_syn.txt`. Auxiliary script; the `_dil` variant is not in the paper or in this repository |

### PoC/: emulation

| Script | Role |
|---|---|
| `prepara_pcaps.py` | Cuts a 15 s fragment of each 03-11 attack, rewrites the addresses to the Mininet hosts and removes capture duplicates. Output: `PoC/pcaps/` (run once) |
| `controlador_ddos.py` | os-ken application with the proposed method. It loads `medidor.py` and the models from `../Analysis/modelos_openflow` |
| `medidor.py` | Measures detection and mitigation times, drops, CPU, memory and packet-ins of the controller |
| `lanza_ataques.py` | Builds the Mininet tree (fanout 2), sends benign iperf traffic and replays the attacks (run with sudo) |
| `bateria.sh` | Runs every combination of X, tree depth and rate multiplier, one after another |
| `graficas_bateria.py` | Tables and figures of a battery (default `log_ctrl_PoC_sindup`) |
| `grafica_escalado.py` | Controller vs. CICFlowMeter at 0.25–4× the attack rate (`log_ctrl_Comparativa_sindup` + `../Analysis/consumo_cfm_escalado`) |

## Included results

| Folder | Content |
|---|---|
| `Analysis/modelos_openflow/` | Models of the proposed method, one folder per X (used by the controller) |
| `Analysis/modelos_v4_franjas/` | Baseline models |
| `Analysis/resultados_openflow/`, `Analysis/resultados_test_franjas/` | Evaluation results and LaTeX tables |
| `Analysis/descripcion_ataques/` | Observed attack windows and traffic profiles |
| `Analysis/consumo_cfm/`, `Analysis/consumo_cfm_escalado/` | CICFlowMeter cost measurements |
| `Analysis/figuras_paper/` | Figures generated by the scripts |
| `PoC/log_ctrl_Comparativa_sindup/` | Controller battery for the comparison with CICFlowMeter (depth 4, X = 1 s, 0.25–4×, 40 attacks per rate) |
| `PoC/log_ctrl_PoC_sindup.zip` | Proof-of-concept battery (X ∈ {0.1, 0.5, 1, 2, 3, 5} s, depths 2, 4 and 6, 40 attacks per combination). Unzip it in `PoC/` before running `graficas_bateria.py` |

The datasets `dataset_openflow/` and `dataset_v4_franjas/` are too large for
GitHub. They are on Zenodo, https://doi.org/10.5281/zenodo.25529600. Unzip them
into `Analysis/`, or
rebuild them with `pasoB1_dataset_openflow.py` and `paso2_crea_dataset.py`.

## Data

Download CIC-DDoS2019 from <https://www.unb.ca/cic/datasets/ddos-2019.html>
and place it as follows:

```
Analysis/PCAP_01_12/   PCAP files of 01-12 (any subfolder structure)
Analysis/PCAP_03_11/   PCAP files of 03-11
Analysis/CSVs_01_12/   official CSV files of 01-12 (directly in the folder)
Analysis/CSVs_03_11/   official CSV files of 03-11
```

The PCAPs are read directly, without any external library. About half of the
packets in the CIC-DDoS2019 captures are capture duplicates. A packet counts as
a duplicate if it has the same IP total length, IP id, addresses and first 40
transport bytes as another packet less than 1 ms apart. `pasoB1`,
`prepara_pcaps` and `paso5b` remove them. The flow-level baseline (`paso2`)
keeps them, as in the literature.

## Requirements

- Python 3.12 with the packages in `requirements.txt`. The saved models need the
  same scikit-learn and XGBoost versions. TensorFlow is only needed
  for the DNN, CNN and GRU models. The scripts that use it select the GPU with
  `CUDA_VISIBLE_DEVICES` at the top.
- CICFlowMeter V4 (baseline only), built from
  <https://github.com/ahlashkari/CICFlowMeter>. The scripts look for
  `CICFlowMeter/build/distributions/CICFlowMeter-4.0/bin/cfm` next to the
  repository folder, or in the folder given by the environment variable
  `CFM_BIN`.
- PoC: Mininet, Open vSwitch, iperf (v2), tcpreplay and os-ken 3.1.1. The
  controller looks for the models in `../Analysis/modelos_openflow`, or in the
  folder given by `MODELOS_OPENFLOW`. `bateria.sh` uses the Python in `PY`;
  if `PY` is not set, it uses `python3`.

## Reproducing

```bash
cd Analysis
python3 paso1_describe_ataques.py
python3 pasoB1_dataset_openflow.py
python3 pasoB2_entrena_modelos.py
python3 pasoB3_evalua_mitigacion.py
# baseline: paso2 (DIA="01_12", then "03_11"), paso3, paso4, paso5, paso5b, paso6

cd ../PoC
python3 prepara_pcaps.py
./bateria.sh            # set XS, DEPTHS, MULTIS and N in its CONFIGURACION block
python3 graficas_bateria.py log_ctrl/<battery folder>
python3 grafica_escalado.py log_ctrl/<battery folder>
```

To run the controller on its own:

```bash
python3 controlador_ddos.py --X 1
sudo python3 lanza_ataques.py --depth 4 --n 10
```

## License

Copyright (C) 2026 Francisco Ortega-Zamorano.
The code, trained models and results in this repository are distributed under
the GNU General Public License v3.0 or later (see `LICENSE`).
