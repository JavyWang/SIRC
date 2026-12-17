#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# File: models.py
# Language: Python 3.10
# Author:  Jingwei Wang & Gengjun Yao
# Date:    2026-06-30
# License: MIT
# Description:
#   Classes of misinformation correction models.
#   SIR and its variant models
#   - SIRModel    : Classical SIR
#   - SIRCModel   : SIR + Corrector mechanism
#   Unified interface for all models:
#       __init__(G, beta, gamma, ...)
#       step() -> dict
# -----------------------------------------------------------------------------

from typing import Dict, List
import numpy as np
import networkx as nx
import random

__all__ = ["SIRModel", "SIRCModel"]


# --------------------------
# 1. Classical SIR
# --------------------------
class SIRModel:
    def __init__(
        self,
        G: nx.Graph,
        beta: float,
        gamma: float,
        I0: List[int] = None,
        seed: int = None,
    ):
        """
        Classical SIR Model
        States:
            S : Susceptible
            I : Infected (Misinformation/Panic)
            R : Recovered
            
        Parameters
        ----------
        G : networkx.Graph
            Network topology.
        beta : float
            Infection probability (S -> I).
        gamma : float
            Spontaneous recovery probability (I -> R).
        I0 : list[int], optional
            List of initial infected nodes, default is a randomly chosen node.
        seed : int, optional
            Random seed.
        """
        if seed is not None:
            np.random.seed(seed)

        self.G = G
        self.beta = beta
        self.gamma = gamma
        self.N = G.number_of_nodes()

        # Initialize states
        self.S = set(G.nodes)   # Susceptible
        self.I = set()          # Infected
        self.R = set()          # Recovered

        if I0 is None:
            I0 = [np.random.choice(list(self.S))]
        for node in I0:
            self.S.discard(node)
            self.I.add(node)

        # Record history
        self.history = [{"S": len(self.S), "I": len(self.I), "R": len(self.R)}]

    def step(self) -> Dict[str, int]:
        """Single step evolution, returns the number of agents in each state."""
        new_infected = set()
        new_recovered = set()

        # I -> R
        for node in self.I:
            if np.random.rand() < self.gamma:
                new_recovered.add(node)

        # S -> I
        for node in self.S:
            if any(nbr in self.I for nbr in self.G[node]):
                # Independent infection trial from the environment
                if np.random.rand() < self.beta:
                    new_infected.add(node)

        # Update status
        self.S -= new_infected
        self.I |= new_infected
        self.I -= new_recovered
        self.R |= new_recovered

        # Record the number of each status
        counts = {"S": len(self.S), "I": len(self.I), "R": len(self.R)}
        self.history.append(counts)
        return counts
    

# --------------------------
# 2. SIRC (Introducing Corrector Agents)
# --------------------------
class SIRCModel:
    def __init__(
        self,
        G: nx.Graph,
        beta: float,
        gamma: float,
        psi: float,
        I0: List[int] = None,
        I0_num: int = 10, 
        seed: int = None,
    ):
        """
        SIRC Model
        States:
            S : Susceptible (Regular Agent)
            I : Infected (Regular Agent)
            R : Recovered (Regular Agent)
            C : Corrector (H-nodes, permanently immune and active persuaders)
            
        Parameters
        ----------
        G : networkx.Graph
            Network topology.
        beta : float
            Infection probability (S -> I).
        gamma : float
            Spontaneous recovery probability (I -> R).
        psi : float
            Persuasion probability by correctors (I --C-> R).
        I0 : list[int], optional
            List of initial infected nodes.
        I0_num : int
            Number of initial infected nodes, default is 10.
        seed : int, optional
            Random seed.
        """
        if seed is not None:
            np.random.seed(seed)

        self.G = G
        self.beta = beta
        self.gamma = gamma
        self.psi = psi
        self.N = G.number_of_nodes()

        # Initialize states based on node attributes (L-nodes and H-nodes)
        self.l_nodes = [v for v, d in G.nodes(data="cog") if d == 0]
        self.h_nodes = [v for v, d in G.nodes(data="cog") if d == 1]
        
        self.S = set(self.l_nodes)      # Susceptible
        self.I = set()                  # Infected
        self.R = set()                  # Recovered
        self.C = set(self.h_nodes)      # Corrector
        if len(self.S) + len(self.C) != self.N:
            raise ValueError("SIRC requires cog=0 or 1 on every node. Use HBA, HER or supply -hp for loaded graphs.")

        if I0 is None:
            I0 = random.Random(seed).sample([v for v in G if v in self.S], I0_num)
        for node in I0:
            self.S.discard(node)
            self.I.add(node)

        # Record history
        self.history = [{"S": len(self.S), "I": len(self.I), "R": len(self.R), "C": len(self.C)}]

    def step(self) -> Dict[str, int]:
        """Single step evolution, returns the number of agents in each state."""
        new_infected = set()
        new_recovered = set()

        # 1. Infection spreading I -> S (Only traverse S-neighbors of I)
        for v in self.I:
            for nb in self.G[v]:          # All neighbors
                if nb in self.S:          # Check if the neighbor is Susceptible
                    if np.random.rand() < self.beta:
                        new_infected.add(nb)

        # 2. Recovery I -> R (Spontaneous + Persuasion-induced)
        for v in self.I:
            nb_h = 0     # Number of Corrector (H-node) neighbors
            for nb in self.G[v]:
                if nb in self.C:
                    nb_h += 1
                    
            # Effective recovery threshold
            recovered_rate = 1 - (1 - self.gamma) * (1 - self.psi)**nb_h     
            
            if np.random.rand() < recovered_rate:
                new_recovered.add(v)
    
        # 3. Unified update
        self.S -= new_infected
        self.I |= new_infected
        self.I -= new_recovered
        self.R |= new_recovered

        counts = {"S": len(self.S), "I": len(self.I),
                  "R": len(self.R), "C": len(self.C)}
        self.history.append(counts)
        return counts