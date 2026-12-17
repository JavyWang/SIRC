#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python run.py -e SIM -n HBA -np n_l 800 n_h 200 n0_l 5 n0_h 5 nt_l 4 nt_h 1 m_l 5 m_h 5 p_ll 0.8 p_hh 0.8 -m SIRC -mp beta 0.2 gamma 0.1 psi 0.1 -r 5 --seed 42 -o demo
