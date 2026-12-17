# Collective Dynamics of Misinformation Correction in Heterogeneous Social Networks

Gengjun Yao, Jingwei Wang, Yanling Zhang, Qiyu Bai

This repository provides the SIRC model for studying how misinformation spreads and how correctors influence its reach in heterogeneous social networks. It includes network generators, simulation code, mean-field calculations and data from individual simulation runs.

## Installation

**Python 3.12 is required.** Run the following commands from the repository root.

```bash
conda create -n sirc python=3.12 pip -y
conda activate sirc
python -m pip install -r requirements.txt
```

## Quick start

```bash
python code/check.py
bash code/run.sh
python code/ML.py
```

| Script | Purpose |
| --- | --- |
| `code/check.py` | Verifies simulation reproducibility and population conservation on heterogeneous Erdős–Rényi (HER) and Barabási–Albert (HBA) networks. It also checks the numerical solution of the HER final-size equation. |
| `code/run.sh` | Runs five SIRC simulations on 1,000-node HBA networks and saves the results to `results/demo_*.json`. |
| `code/ML.py` | Trains and evaluates a random forest regressor for each of the four empirical networks. |

The examples run on a CPU and require no external network files. On Windows, use Git Bash to run `code/run.sh`.

## Network simulation

### Fixed network

The first command generates an HER network and saves it under `data/`. The second runs two independent simulations on that network.

```bash
python code/run.py -e GEN -n HER -np n_l 80 n_h 20 p_ll 0.1 p_hh 0.1 p_hl 0.05 --seed 10
python code/run.py -e SIM -i HER/n_l_80_n_h_20_p_ll_0_1_p_hh_0_1_p_hl_0_05/network_10.gml -n HER -m SIRC -mp beta 0.2 gamma 0.1 psi 0.1 -r 2 --seed 10 -o fixed
```

The `-i` option selects a fixed network for all repetitions. Without `-i`, the simulator generates a new network for each repetition. Use `-r` to specify the number of repetitions and `--seed` to set the random seed.

### Networks without node labels

The following example assigns correctors to one of the three Barabási–Albert (BA) networks included in the repository.

```bash
python code/run.py -e SIM -n BA -i related_BA_test/BA_network_nodes4039_avgdeg11.gml -hp h_pos 0.5 h_rate 0.2 -m SIRC -mp beta 0.2 gamma 0.1 psi 0.1 -r 2 --seed 42 -o ba
```

For an empirical network, place an undirected GML file in `data/` and specify its filename and network name, for example `-i facebook.gml -n facebook`. The simulator also accepts absolute paths.

### Model parameters

| Parameter | Definition |
| --- | --- |
| `beta` | Probability of transmission from an infected node to a susceptible neighbor per time step |
| `gamma` | Probability of spontaneous recovery per time step |
| `psi` | Probability of recovery through persuasion by a single neighboring corrector per time step |
| `h_rate` | Proportion of nodes assigned as correctors |
| `h_pos` | Degree-based placement of correctors, ranging from the highest-degree nodes (0) to the lowest-degree nodes (1) |

By default, simulations begin with 10 infected regular nodes. If `-hp` is omitted, each node in the input graph must have a `cog` attribute of 0 (regular node) or 1 (corrector).

For HBA networks, `n0`, `nt` and `m` specify the initial node count, the number of nodes added per batch and the number of attempted links per new node, respectively. The suffixes `_l` and `_h` distinguish regular nodes from correctors. The initial HBA graph may contain self-loops.

Run `python code/run.py --help` for the full list of command-line options. The module `code/math_compute.py` provides mean-field calculations for HER and HBA networks.

### Simulation output

Each JSON file contains one record per simulation. The `history` field tracks the numbers of susceptible (S), infected (I), recovered (R) and corrector (C) nodes at each time step.

The cumulative infection ratio, `cum_I_ratio`, is the fraction of regular nodes that have been infected by the final recorded step, calculated as `(I + R) / (S + I + R)`. If the simulation reaches the step limit while infections remain active, this value describes the outbreak up to that point.

## Data

| File or directory | Contents |
| --- | --- |
| `data/HBA.csv.gz` | 1,256,000 HBA simulation runs |
| `data/HER.csv.gz` | 866,000 HER simulation runs |
| `data/BA_real_test.csv` | 99,000 BA benchmark runs |
| `data/related_BA_test/` | Three BA benchmark networks in GML format |
| `data/real_network_detailed_results.csv` | 19,800 runs each for Facebook, AnyBeat, Google+ and S-Opinion |
| `data/network_basic_info.csv` | Summary statistics for the four empirical networks |

Both compressed CSV files include column headers and can be read directly with pandas. Some archived model identifiers contain `SIRP`. The simulation interface uses `SIRC`.

The original empirical network files are available from the sources cited in references 42–45 of the paper.

## Random forest regression

The regression model predicts `cum_I_ratio` from corrector placement (`hpos`), corrector proportion (`hrate`) and persuasion probability (`psi`). For each network, the script reports mean squared error and R² averaged over five cross-validation folds.

| Command | Data source |
| --- | --- |
| `python code/ML.py` | Simulation results from the four empirical networks |
| `python code/ML.py --demo` | 200 synthetic observations generated in memory |
| `python code/ML.py --data my_results.csv` | A user-supplied CSV file |

Custom files must contain `net_type`, `hpos`, `hrate`, `psi` and `cum_I_ratio`. Include at least 10 observations per network so that each validation fold contains at least two observations.

If the specified file is missing, the script automatically switches to demonstration mode. The output labels `[CSV]` and `[SYNTHETIC DEMO]` identify the data source for each score.

The evaluation uses all recorded runs. The two parameter sweeps overlap at `psi = 0.1` and `hrate = 0.2`, giving 200 observations per placement value for each network at that intersection. Cross-validation splits individual runs, so the same parameter settings may appear in both training and validation folds.

## License and contact

The code is distributed under the [MIT License](LICENSE). The authors’ simulation outputs and generated BA graphs are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the authors and paper listed above. Third-party networks remain subject to their respective terms.

Contact: baiqiyu@pku.edu.cn
