#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# File: run.py
# Language: Python 3.10
# Author:  Jingwei Wang & Gengjun Yao
# Date:    2026-06-29
# License: MIT
# Description:
#   Functions for running misinformation spreading simulations.
# -----------------------------------------------------------------------------

import os
import re
import argparse
import json
from pathlib import Path
import numpy as np
import simulator as sim
import time
import networkx as nx
import networks as nw


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def parse_kv_list(kv_list):
    """
    Parse a list like ["n_l", "1000", "m_l", "5"] into a dictionary {"n_l": 1000, "m_l": 5}.
    """
    if len(kv_list) % 2 != 0:
        raise ValueError("The number of key-value pairs must be even.")
    d = {}
    for k, v in zip(kv_list[::2], kv_list[1::2]):
        # Automatically try to convert to numbers
        try:
            d[k] = int(v)
        except ValueError:
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
    return d


def safe_dir_name(params: dict) -> str:
    """Convert a parameter dictionary into a valid directory name."""
    text = "_".join(f"{k}_{v}" for k, v in params.items())
    # Replace all dots with underscores first
    text = text.replace('.', '_')
    # Replace other invalid characters
    return re.sub(r'[^\w\-_]', '_', text)


def load_graph(input_file):
    """Load a graph from a local file."""
    input_path = DATA_DIR / input_file
    if not input_path.exists() and Path(input_file).is_file():
        input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    # Select the reading function based on the file extension
    ext = input_path.suffix.lower()
    if ext == '.graphml':
        G = nx.read_graphml(input_path)
    elif ext == '.gml':
        G = nx.read_gml(input_path)
    elif ext in {'.txt', '.edges', '.edgelist'}:
        G = nx.read_edgelist(input_path, nodetype=int)
    else:
        raise ValueError(f"Unsupported file format: {ext} (please use .graphml/.gml/.txt)")
    return G


def main():
    parser = argparse.ArgumentParser(description="Misinformation spreading simulation on social networks")
    
    # Network parameters
    parser.add_argument("-i", "--input", type=str, default=None,
                        help="Read network directly from a local file (GraphML/GML/edge-list); if specified, -n/-np network generation parameters are ignored")
    parser.add_argument("-hp", "--h_params", nargs="*", default=None,
                        help="Corrector (H-node) parameters, given in key-value pairs, e.g., h_pos 0.5 h_rate 0.2")
    parser.add_argument("-n", "--net_type", type=str, required=True,
                        help="Network type or name, e.g., BA, ER, HBA, HER, etc.")
    parser.add_argument("-np", "--net_params", nargs="+",
                        help="Network generation parameters, given in key-value pairs, e.g., n_l 1000 m_l 5")
    
    # Model parameters
    parser.add_argument("-m", "--model_type", choices=["SIR", "SIRC"],
                        help="Spreading model type")
    parser.add_argument("-mp", "--model_params", nargs="+",
                        help="Model parameters, given in key-value pairs, e.g., beta 0.25 gamma 0.1")
    
    # Experiment mode
    parser.add_argument("-e", "--exp_type", choices=["GEN", "SIM"], required=True,
                        help="Experiment type: 'GEN' to only generate the network, 'SIM' to run the simulation")
    parser.add_argument("-nn", "--net_number", type=int, default=1,
                        help="Number of simulation networks to generate")
    
    # Run parameters
    parser.add_argument("-r", "--runs", type=int, default=1,
                        help="Number of Monte Carlo simulation runs (default: 1)")
    parser.add_argument("--max_steps", type=int, default=1000,
                        help="Maximum number of time steps")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping threshold: consecutive steps with zero infections")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("-o", "--output_prefix", default="",
                        help="Prefix for output result files")
    
    args = parser.parse_args()
    if min(args.runs, args.net_number, args.max_steps, args.patience) < 1:
        parser.error("Counts must be positive")
    if (args.exp_type == "GEN" or not args.input) and not args.net_params:
        parser.error("Provide -np for network generation")
    if args.exp_type == "SIM" and not (args.model_type and args.model_params):
        parser.error("SIM requires -m and -mp")

    if args.exp_type in ["GEN"]:
        # Parse parameter dictionary
        net_params = parse_kv_list(args.net_params)
        for net_id in range(1, args.net_number + 1):
            seed = net_id if args.seed is None else args.seed + net_id - 1
            G = sim.gen_network(
                net_type=args.net_type,
                net_params=net_params,
                seed=seed,
            )
            net_dir = DATA_DIR / args.net_type / safe_dir_name(net_params)
            net_dir.mkdir(parents=True, exist_ok=True)
            file_path = net_dir / f"network_{seed}.gml"
            nx.write_gml(G, file_path)
            print(f"Network generated and saved to: {file_path}")
            
    elif args.exp_type in ["SIM"]:
        # Start timer
        t0 = time.perf_counter()
        model_params = parse_kv_list(args.model_params)
        
        if args.input:
            G = load_graph(args.input)
            G = nx.convert_node_labels_to_integers(G)
            if args.h_params:
                h_params = parse_kv_list(args.h_params)
                G = nw.select_h_node(G, **h_params, seed=args.seed)
            # Run simulation experiment
            result = sim.multi_run(
                net_type=args.net_type,
                net_params=None,
                model_type=args.model_type,
                model_params=model_params,
                runs=args.runs,
                max_steps=args.max_steps,
                patience=args.patience,
                G=G,
                seed=args.seed,
            )
        else:
            # Parse parameter dictionary
            net_params = parse_kv_list(args.net_params)
            # Run simulation experiment
            result = sim.multi_run(
                net_type=args.net_type,
                net_params=net_params,
                model_type=args.model_type,
                model_params=model_params,
                runs=args.runs,
                max_steps=args.max_steps,
                patience=args.patience,
                seed=args.seed,
            )

        # End timer
        elapsed = time.perf_counter() - t0
        print("All simulation experiments completed in {:.2f}s".format(elapsed))

        # Save results
        for record in result:
            record["command_args"] = vars(args)
        fpath = sim.save_run(result, prefix=args.output_prefix)
        print("Simulation results saved to:", fpath)

        # Print data from the last step
        if isinstance(result, dict):
            print("Last step of the single simulation run:", result["history"][-1])
        else:
            # Calculate average peak
            max_I = [max(h["I"] for h in run["history"]) for run in result]
            print(f"Monte Carlo {args.runs} runs completed, average I peak: {np.mean(max_I):.2f}")


if __name__ == "__main__":
    main()