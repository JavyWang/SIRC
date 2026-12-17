# Collective Dynamics of Misinformation Correction in Heterogeneous Social Networks

Gengjun Yao, Jingwei Wang, Yanling Zhang, Qiyu Bai

This repository contains SIRC simulations, mean-field functions and archived run-level data. The examples cover network generation, spreading dynamics and random forest regression.

## Quick start

Use **Python 3.12** with the packages pinned in `requirements.txt`. This release was tested on Linux with Python 3.12.16. The original experiments used Python 3.10 with earlier package versions.

Run the commands below from the directory containing this README. No GPU or raw social graph is needed.

```bash
conda create -n sirc python=3.12 pip -y
conda activate sirc
python -m pip install -r requirements.txt
python code/check.py
bash code/run.sh
python code/ML.py
```

The check prints HER OK, HBA OK and HER final size OK. The Bash demo runs five 1,000-node HBA simulations (seeds 42–46). The mean peak number infected was 441.00 in the test environment. On Windows, use Git Bash or copy the Python command from code/run.sh and replace run.py with code/run.py.

Each results/demo_*.json contains a list of runs. history records counts of susceptible, infected, recovered and corrector nodes. cum_I_ratio is the final (I + R) divided by the number of regular nodes. Check the last I before treating this as a completed outbreak. Runs stop after consecutive zero-infection steps or the step limit. Change -o for concurrent jobs because timestamps have second precision.

## Choose the regression data

| Command | Input |
| --- | --- |
| `python code/ML.py` | Bundled results in `data/real_network_detailed_results.csv` (79,200 rows) |
| `python code/ML.py --demo` | 200 generated examples in memory |
| `python code/ML.py --data my_results.csv` | Your own CSV, relative to the working directory or an absolute path |

The default path resolves from the script location. If the requested file is missing, the script prints its path and automatically runs the demo. Each score is labelled `[CSV]` or `[SYNTHETIC DEMO]`. The demo uses a noisy linear function of three random inputs, with 50 examples per network name. These names are illustrative. No graph is loaded and no files are written by the demo.

Custom CSVs need columns `net_type`, `hpos`, `hrate`, `psi` and `cum_I_ratio`. Provide at least 10 rows per network for five-fold R². Invalid CSVs raise errors.

## Simulate a fixed graph

```bash
python code/run.py -e GEN -n HER -np n_l 80 n_h 20 p_ll 0.1 p_hh 0.1 p_hl 0.05 --seed 10
python code/run.py -e SIM -i HER/n_l_80_n_h_20_p_ll_0_1_p_hh_0_1_p_hl_0_05/network_10.gml -n HER -m SIRC -mp beta 0.2 gamma 0.1 psi 0.1 -r 2 --seed 10 -o fixed
```

GEN writes graphs under data/. Use -nn for multiple graphs. With -i, all repetitions use the same graph. Without -i each repetition generates a new topology. For a 20 × 100 design generate 20 graphs and run each with -r 100 and distinct seed ranges. Supply --seed explicitly. SIRC defaults to 10 initial infections. beta, gamma and psi are transmission, spontaneous recovery and persuasion probabilities per step. HBA uses n0 for initial sizes, nt for batch sizes and m for attempted links per new node. Suffixes l and h denote regular and corrector nodes.

For an included BA graph try

```bash
python code/run.py -e SIM -n BA -i related_BA_test/BA_network_nodes4039_avgdeg11.gml -hp h_pos 0.5 h_rate 0.2 -m SIRC -mp beta 0.2 gamma 0.1 psi 0.1 -r 2 --seed 42 -o ba
```

For Facebook, replace the graph path with facebook.gml after placing an undirected GML in data/ and set -n facebook. Input paths are relative to data/ or absolute. Use -hp on unlabelled graphs to assign correctors. h_pos ranges from 0 (hubs) to 1 (low degree), h_rate is their fraction. Without -hp SIRC needs cog attributes 0 or 1. See python code/run.py --help. Raw third-party social graphs are excluded. See manuscript references 42–45 and data/network_basic_info.csv for sources and graph sizes. Exact preprocessing scripts are unavailable.

## Archived data and evaluation

* `data/HBA.csv.gz` (1,256,000 runs) and `data/HER.csv.gz` (866,000 runs) together contain 2,122,000 synthetic runs. Read either file with, for example, `pandas.read_csv("data/HBA.csv.gz", chunksize=100000)`. Both files include a header. Concatenate HBA followed by HER to recover the original row order. Historical SIRP strings are preserved. The CLI uses SIRC.
* data/BA_real_test.csv contains 99,000 BA runs. data/related_BA_test contains three BA graphs.
* data/real_network_detailed_results.csv contains 19,800 runs per empirical network. ML.py predicts cum_I_ratio from hpos, hrate and psi using 100 trees and shuffled five-fold row splits (seed 42). It averages fold MSE and R². Facebook yielded approximately 0.001568 and 0.9768. Repeated settings can occur in training and validation. This measures prediction for repeated runs, not generalization to unseen interventions.
* The two sweeps overlap at psi=0.1 and hrate=0.2. Each hpos there has 200 rows per network with reused run IDs. All rows are retained.
* code/math_compute.py provides HER and HBA mean-field functions. code/check.py includes a numerical HER example.

## Implementation notes

The HBA seed graph uses shuffled targets and can contain self-loops. Fixed seeds control graph generation and simulation in the tested environment. Historical runs used different seed handling. The regression example uses all archived rows without outlier removal.

## License and contact

The code is distributed under the [MIT License](LICENSE). The authors’ simulation outputs and generated BA graphs are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the authors and paper listed above. Third-party networks remain subject to their respective terms.

Contact: baiqiyu@pku.edu.cn
