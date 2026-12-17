#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# File: simulator.py
# Language: Python 3.12
# Author:  Jingwei Wang & Gengjun Yao
# Date:    2026-06-29
# License: MIT
# Description:
#   Functions for misinformation spreading simulation.
#   Simulation scheduler:
#   - single_run : Executes a single complete simulation.
#   - multi_run  : Executes multiple Monte Carlo simulation runs.
#   - save_run   : Saves the simulation results to the results/ directory.
#   - load_run   : Loads simulation results from disk.
# -----------------------------------------------------------------------------

from __future__ import annotations
from typing import List, Dict, Any, Union, Optional
import os
import json
import time
from pathlib import Path

import numpy as np
import networkx as nx

import models
import networks as nw

# --------------------------
# Utils: Ensure results/ directory exists
# --------------------------
RESULT_DIR = Path(__file__).resolve().parent.parent / "results"
RESULT_DIR.mkdir(exist_ok=True)


# --------------------------
# Network Generation
# --------------------------
def gen_network(
    net_type: str,
    net_params: Dict[str, Any],
    seed: int = None,
) -> nx.Graph:
    """
    Generate the network topology for the simulation.
    
    Parameters
    ----------
    net_type : {"BA", "ER", "HBA", "HER"}
        The type of network to generate.
    net_params : dict
        Parameters required for the specific network type.
        e.g., BA -> {"n": int, "m": int}
              ER -> {"n": int, "p": float}
    seed : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    G : networkx.Graph
        The generated undirected network.
    """
    if net_params is None:
        raise ValueError("net_params must be provided when passing net_type.")
    
    if net_type.upper() == "BA":
        G = nw.gen_ba(**net_params, seed=seed)
    elif net_type.upper() == "ER":
        G = nw.gen_er(**net_params, seed=seed)
    elif net_type.upper() == "HBA":
        G = nw.gen_nh_ba(**net_params, seed=seed)
    elif net_type.upper() == "HER":
        G = nw.gen_nh_er(**net_params, seed=seed)
    else:
        raise ValueError(f"Unknown network type: {net_type}")
    
    return G


# --------------------------
# Single Simulation Run
# --------------------------
def single_run(
    net_type: str,
    net_params: Dict[str, Any],
    model_type: str,
    model_params: Dict[str, Any],
    max_steps: int = 1000,
    patience: int = 5,
    G: Optional[nx.Graph] = None,
    seed: int = None,
) -> Dict[str, Any]:
    """
    Execute a single complete simulation run.
    
    Parameters
    ----------
    net_type : str
        Network type (e.g., "BA", "ER", "HBA", "HER").
    net_params : dict
        Parameters for network generation.
    model_type : {"SIR", "SIRC"}
        The spreading model to use.
    model_params : dict
        Parameters for the spreading model (e.g., beta, gamma, psi).
    max_steps : int
        Maximum number of time steps.
    patience : int
        Early stopping threshold: stop if the number of infected (I) 
        remains 0 for 'patience' consecutive steps.
    G : networkx.Graph, optional
        An existing network graph. If provided, net_params must be empty or None.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    dict:
        A dictionary containing the simulation history, configuration, 
        time costs, and key statistical indicators.
    """
    t0 = time.perf_counter()    # Start timer

    # 1. Initialize Network
    if G is not None:
        if net_params is not None:
            raise ValueError("When G is provided, net_params must be an empty dict or None.")
    else:
        G = gen_network(net_type, net_params, seed)
    
    t1 = time.perf_counter() - t0  # Network generation time

    # 2. Initialize Model
    if model_type.upper() == "SIR":
        model_cls = models.SIRModel
    elif model_type.upper() == "SIRC":
        model_cls = models.SIRCModel
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model_cls(G, **model_params, seed=seed)

    # 3. Main Simulation Loop
    steps = 0
    no_infect_counter = 0
    while steps < max_steps:
        counts = model.step()
        steps += 1
        if counts.get("I", 0) == 0:
            no_infect_counter += 1
            if no_infect_counter >= patience:
                break
        else:
            no_infect_counter = 0

    t2 = time.perf_counter() - t0  # End timer

    # Extract key metrics from history
    hist = model.history
    I_list = [h["I"] for h in hist]
    R_list = [h["R"] for h in hist]
    # Total regular agents (excluding Correctors)
    N = hist[0]["S"] + hist[0]["I"] + hist[0]["R"]  

    # Peak infection metrics
    peak_I = max(I_list)
    peak_step = I_list.index(peak_I)

    # Cumulative infection = Final Recovered + Remaining Infected
    final_R = R_list[-1]
    final_I = I_list[-1]
    cum_infected = final_R + final_I
    cum_ratio = cum_infected / N 

    # 4. Construct Results
    result = {
        "net_type": net_type,                    
        "net_params": net_params,                
        "model_type": model_type,                
        "model_params": model_params,            
        "history": model.history,                
        "steps": steps,                          
        "patience": patience,                    
        "seed": seed,                            
        "peak_I_num": peak_I,                    
        "peak_I_step": peak_step,                
        "cum_I_num": cum_infected,               
        "cum_I_ratio": cum_ratio,                
        "gen_net_seconds": t1,                   
        "sim_exp_seconds": t2 - t1,              
        "single_run_seconds": t2,                
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),  
    }
    return result


# --------------------------
# Monte Carlo Multiple Runs
# --------------------------
def multi_run(
    net_type: str,                  
    net_params: Dict[str, Any],     
    model_type: str,
    model_params: Dict[str, Any],
    runs: int = 30,
    G: Optional[nx.Graph] = None,   
    **single_kwargs,
) -> List[Dict[str, Any]]:
    """
    Execute multiple independent simulation runs (Monte Carlo).
    
    Parameters
    ----------
    runs : int
        Number of repetitions. Each run uses a different random seed.
    single_kwargs :
        Additional keyword arguments passed to single_run.
        
    Returns
    -------
    list[dict]
        A list where each element is the result dictionary from a single_run.
    """
    results = []
    base = single_kwargs.pop("seed", None) or 0
    for run_id in range(runs):
        seed = base + run_id
        res = single_run(
            net_type=net_type,
            net_params=net_params,
            model_type=model_type,
            model_params=model_params,
            G=G,
            seed=seed,
            **single_kwargs,
        )
        res["run_id"] = run_id
        results.append(res)
    return results


# --------------------------
# Data IO Operations
# --------------------------
def save_run(
    result: Union[Dict[str, Any], List[Dict[str, Any]]],
    prefix: str = "",
) -> Path:
    """
    Save the simulation results to a JSON file.
    Returns the saved file path.
    """
    timestamp = result.get("timestamp") if isinstance(result, dict) else result[0]["timestamp"]
    fname = f"{prefix}_{timestamp}.json" if prefix else f"{timestamp}.json"
    fpath = RESULT_DIR / fname
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return fpath


def load_run(fpath: Union[str, Path]) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Load simulation results from a JSON file.
    """
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# --------------------------
# Quick Tests
# --------------------------
if __name__ == "__main__":
    # Example: HBA network + SIRC model, 3 Monte Carlo runs
    res_list = multi_run(
        net_type="HBA",
        net_params={
            "n_l": 800, "n_h": 200,
            "n0_l": 5, "n0_h": 5,
            "nt_l": 4, "nt_h": 1,
            "m_l": 5, "m_h": 5,
            "p_ll": 0.8, "p_hh": 0.8,
        },
        model_type="SIRC",
        model_params={"beta": 0.25, "gamma": 0.1, "psi": 0.1},
        runs=3,
        max_steps=200,
    )
    fpath = save_run(res_list, prefix="HBA_SIRC_demo")
    print("Saved to:", fpath)