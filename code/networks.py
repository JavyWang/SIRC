#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# File: networks.py
# Language: Python 3.10
# Author:  Jingwei Wang & Gengjun Yao
# Date:    2025-08-30
# License: MIT
# Description:
#   Functions for generating networks.
# -----------------------------------------------------------------------------

from typing import List, Dict
from collections import defaultdict
import networkx as nx
import numpy as np
import random

__all__ = ["gen_ba", "gen_nh_ba", 
           "gen_er", "gen_nh_er", "select_h_node"]


# --------------------------
# Classical Networks
# --------------------------
def gen_ba(n: int, m: int, seed: int = None) -> nx.Graph:
    """
    Generate a Barabási-Albert (BA) scale-free network.
    
    Parameters
    ----------
    n : int
        Total number of nodes in the network.
    m : int
        Number of edges to attach from a new node to existing nodes (1 <= m < n).
    seed : int, optional
        Random seed.
        
    Returns
    -------
    G : networkx.Graph
        Undirected BA network.
    """
    if not (1 <= m < n):
        raise ValueError("m must satisfy 1 <= m < n")
    G = nx.barabasi_albert_graph(n=n, m=m, seed=seed)
    return G


def gen_er(n: int, p: float, seed: int = None) -> nx.Graph:
    """
    Generate an Erdős-Rényi (ER) random network.
    
    Parameters
    ----------
    n : int
        Total number of nodes in the network.
    p : float
        Probability for edge creation (0 <= p <= 1).
    seed : int, optional
        Random seed.
        
    Returns
    -------
    G : networkx.Graph
        Undirected ER network.
    """
    if not (0 <= p <= 1):
        raise ValueError("p must be in the interval [0, 1]")
    G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
    return G


# --------------------------
# Networks with Node Heterogeneity
# --------------------------
def gen_nh_ba(n_l: int, n_h: int, n0_l: int, n0_h: int, nt_l: int, nt_h: int,
              m_l: int, m_h: int, p_ll: float, p_hh: float, seed: int = None) -> nx.Graph:
    """
    Generate a Heterogeneous Barabási-Albert (HBA) network with two types of nodes 
    (L-nodes/regular agents and H-nodes/correctors).
    
    Parameters
    ----------
    n_l, n_h      : Total number of L-nodes and H-nodes, respectively.
    n0_l, n0_h    : Number of initial seed L-nodes and H-nodes.
    nt_l, nt_h    : Number of L-nodes and H-nodes added at each time step.
    m_l, m_h      : Number of edges contributed by each newly added L-node and H-node.
    p_ll, p_hh    : Probability of connecting to a node of the same type. 
                    * Note: These correspond to the homogeneous connection probability (p_s or p_same) 
                    in the main text. In subsequent implementations, they are typically set to be equal.
    seed          : Random seed.
    
    Returns
    -------
    G : networkx.Graph
        Undirected node-heterogeneous BA network.
    Node attributes:
        G.nodes[v]['cog'] = 0  # L-node (regular agent)
        G.nodes[v]['cog'] = 1  # H-node (corrector)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # ---------- 0. Parameter Validation ----------
    p_ll, p_hh = float(p_ll), float(p_hh)
    if any(v <= 0 for v in (n_l, n0_l, nt_l, m_l)):
        raise ValueError("n_l, n0_l, nt_l, m_l must be > 0")
    if any(v < 0 for v in (n_h, n0_h, nt_h, m_h)):
        raise ValueError("n_h, n0_h, nt_h, m_h must be >= 0")
    if not (0 <= p_ll <= 1 and 0 <= p_hh <= 1):
        raise ValueError("p_ll and p_hh must be in [0, 1]")
    if not (m_l * p_ll <= n0_l and m_h * p_hh <= n0_h):
        raise ValueError("m_l and m_h cannot exceed the number of initial seed nodes")
    if not (n0_l <= n_l and n0_h <= n_h):
        raise ValueError("n0_l <= n_l and n0_h <= n_h must be satisfied")

    # ---------- 1. Initialize Empty Graph ----------
    G = nx.Graph()
    cog_attr: Dict[int, int] = {}

    # ---------- 2. Initialize Seed Graph ----------
    # Seed L-nodes
    l_seeds = list(range(n0_l))
    G.add_nodes_from(l_seeds)
    cog_attr.update({v: 0 for v in l_seeds})
    
    # Sample seed targets using the archived rule.
    targets = l_seeds.copy()
    random.shuffle(targets)
    # Historical shuffled targets can produce self-loops and repeated edges.
    G.add_edges_from([(i, targets[(i + 1) % n0_l]) for i in l_seeds])   

    # Seed H-nodes
    offset = n0_l
    h_seeds = list(range(offset, offset + n0_h))
    G.add_nodes_from(h_seeds)
    cog_attr.update({v: 1 for v in h_seeds})
    
    targets = h_seeds.copy()
    random.shuffle(targets)
    G.add_edges_from([(i, targets[(i + 1) % n0_h]) for i in h_seeds])

    # ---------- 3. Preferential Attachment Queues ----------
    l_queue = set(l_seeds)   # L-node queue (already in the graph)
    h_queue = set(h_seeds)   # H-node queue (already in the graph)
    
    # Counters to avoid redundant graph traversals
    cnt_l = n0_l
    cnt_h = n0_h

    # ---------- 4. Main Growth Loop ----------
    next_id = offset + n0_h
    if n_h > n0_h and nt_h == 0:
        raise ValueError("nt_h must be positive when H nodes remain to be added")
    while cnt_l < n_l or cnt_h < n_h:
        batch_edges = defaultdict(list)  # Temporarily store batch edges: (new_node, target_node)
        
        l_degrees = np.array([G.degree[n] for n in l_queue])
        l_weights = l_degrees.astype(float)
        
        h_degrees = np.array([G.degree[n] for n in h_queue])
        h_weights = h_degrees.astype(float)

        # 4a. Introduce L-nodes
        for _ in range(nt_l):
            if cnt_l >= n_l:
                break
            new_node = next_id
            next_id += 1
            G.add_node(new_node)
            cog_attr[new_node] = 0
            cnt_l += 1

            # Sample the number of homogeneous edges
            flags = [random.random() < p_ll for _ in range(m_l)] 
            k_same = sum(flags)         # Number of homogeneous edges
            k_diff = m_l - k_same       # Number of heterogeneous edges

            # Connect homogeneous edges (L to L)
            if k_same and l_queue:
                same_targets = np.random.choice(
                    list(l_queue), 
                    size=min(k_same, len(l_queue)),
                    p=l_weights/l_weights.sum(),
                    replace=False
                )
                batch_edges[new_node].extend(same_targets)

            # Connect heterogeneous edges (L to H)
            if k_diff and h_queue:
                diff_targets = np.random.choice(
                    list(h_queue), 
                    size=min(k_diff, len(h_queue)),
                    p=h_weights/h_weights.sum(),
                    replace=False
                )
                batch_edges[new_node].extend(diff_targets)

        # 4b. Introduce H-nodes
        for _ in range(nt_h):
            if cnt_h >= n_h:
                break
            new_node = next_id
            next_id += 1
            G.add_node(new_node)
            cog_attr[new_node] = 1
            cnt_h += 1

            # Sample the number of homogeneous edges
            flags = [random.random() < p_hh for _ in range(m_h)] 
            k_same = sum(flags)         # Number of homogeneous edges
            k_diff = m_h - k_same       # Number of heterogeneous edges

            # Connect homogeneous edges (H to H)
            if k_same and h_queue:
                same_targets = np.random.choice(
                    list(h_queue), 
                    size=min(k_same, len(h_queue)),
                    p=h_weights/h_weights.sum(),
                    replace=False
                )
                batch_edges[new_node].extend(same_targets)

            # Connect heterogeneous edges (H to L)
            if k_diff and l_queue:
                diff_targets = np.random.choice(
                    list(l_queue),
                    size=min(k_diff, len(l_queue)),
                    p=l_weights/l_weights.sum(),
                    replace=False
                )
                batch_edges[new_node].extend(diff_targets)
        
        # 4c. Bulk write to graph & queues (ensuring nodes in the same batch do not interconnect)
        for new_node, targets in batch_edges.items():
            G.add_edges_from((new_node, t) for t in targets)
            
            # Connected nodes have degree +1 -> Add to queue
            if cog_attr[new_node] == 0:          # L-node batch
                l_queue.add(new_node)
                for t in targets:
                    if cog_attr[t] == 0:
                        l_queue.add(t)
            else:                                # H-node batch
                h_queue.add(new_node)
                for t in targets:
                    if cog_attr[t] == 1:
                        h_queue.add(t)

    # ---------- 5. Apply Attributes ----------
    nx.set_node_attributes(G, cog_attr, name="cog")
    return G


def gen_nh_er(n_l: int, n_h: int, p_ll: float, p_hh: float, p_hl: float, seed: int = None) -> nx.Graph:
    """
    Generate a Heterogeneous Erdős-Rényi (HER) random network with two types of nodes.
    
    Parameters
    ----------
    n_l : int
        Total number of L-nodes in the network.
    n_h : int
        Total number of H-nodes in the network.
    p_ll : float
        Probability of an edge existing between two L-nodes (0 <= p_ll <= 1).
        * Note: Corresponds to p_s (p_same) in the main text.
    p_hh : float
        Probability of an edge existing between two H-nodes (0 <= p_hh <= 1).
        * Note: Also corresponds to p_s (p_same) in the main text, typically p_ll = p_hh.
    p_hl : float
        Probability of an edge existing between an L-node and an H-node (0 <= p_hl <= 1).
        * Note: Corresponds to p_c (heterogeneous connection probability / p_diff) in the main text.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    G : networkx.Graph
        Undirected node-heterogeneous ER network.
    Node attributes:
        G.nodes[v]['cog'] = 0  # L-node
        G.nodes[v]['cog'] = 1  # H-node
    """
    p_ll, p_hh, p_hl = float(p_ll), float(p_hh), float(p_hl)
    if not (0 <= p_ll <= 1 and 0 <= p_hh <= 1 and 0 <= p_hl <= 1):
        raise ValueError("p_ll, p_hh, p_hl must be in the interval [0, 1]")
    
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    G = nx.Graph()
    N = n_l + n_h
    G.add_nodes_from(range(N))

    # Apply node attributes
    l_nodes = range(n_l)
    h_nodes = range(n_l, N)
    nx.set_node_attributes(G, {v: 0 for v in l_nodes}, name="cog")
    nx.set_node_attributes(G, {v: 1 for v in h_nodes}, name="cog")
    
    # Generate L-L connections
    G_l = nx.erdos_renyi_graph(n_l, p_ll)
    G.add_edges_from(G_l.edges())
    
    # Generate H-H connections
    G_h = nx.erdos_renyi_graph(n_h, p_hh)
    mapping = {old: old + n_l for old in G_h.nodes()}
    G_h = nx.relabel_nodes(G_h, mapping)
    G.add_edges_from(G_h.edges())
    
    # Generate L-H connections (using an efficient bipartite graph generator)
    G_hl = nx.bipartite.random_graph(n_l, n_h, p_hl)
    G.add_edges_from(G_hl.edges())
    
    return G


def select_h_node(G: nx.Graph,
                  h_pos: float = 0.5,
                  h_rate: float = 0.2,
                  seed: int = None) -> nx.Graph:
    """
    Directly label H-nodes / L-nodes on the original graph G, returning the modified graph object.
    
    Parameters
    ----------
        G : networkx.Graph
            Input graph.
        h_pos : float
            Heterogeneous connectivity control parameter (eta). 
            h_pos=0 maximizes structural isolation (hub-targeted), 
            h_pos=1 targets peripheral nodes.
        h_rate : float
            Proportion of H-nodes (correctors) in the network.
        seed : int, optional
            Random seed.
            
    Returns
    -------
        G : networkx.Graph
        Node attributes: 'cog' = 1 for H-nodes, 'cog' = 0 for L-nodes.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    nodes = list(G.nodes)
    degrees = np.array([G.degree[n] for n in nodes])
    N = len(nodes)
    M = int(np.ceil(h_rate * N))

    # 1. Sort by degree in descending order (get indices)
    sort_idx = np.argsort(-degrees)
    nodes_arr = np.array(nodes)  
    sorted_nodes = nodes_arr[sort_idx]
    sorted_deg = degrees[sort_idx]

    # 2. Calculate the selection interval [start, end] (consistent with formula in paper)
    if h_pos <= 0.5:
        tau = min(N, M + int(2 * h_pos * (N - M)))
        start, end = 0, tau - 1
    else:
        tau = N - M + 1 + int(2 * (h_pos - 1) * (N - M))
        start, end = max(0, tau - 1), N - 1

    # 3. Randomly select M distinct nodes from the interval
    cand = sorted_nodes[start:end+1]
    h_set = set(random.sample(list(cand), min(M, cand.size)))
    
    # 4. Directly assign attributes
    nx.set_node_attributes(G, {n: 1 for n in h_set}, name='cog')
    nx.set_node_attributes(G, {n: 0 for n in nodes if n not in h_set}, name='cog')
    
    return G


# --------------------------
# Quick Tests
# --------------------------
if __name__ == "__main__":
    # Test HBA network
    net_cfg = {
        "n_l": 100, "n_h": 100,
        "n0_l": 5, "n0_h": 5,
        "nt_l": 2, "nt_h": 2,
        "m_l": 5, "m_h": 5,
        "p_ll": 0.5, "p_hh": 0.5,
    }
    G = gen_nh_ba(**net_cfg, seed=42)
    print("Total Nodes:", G.number_of_nodes(),
          "Total Edges:", G.number_of_edges(),
          "H-nodes:", sum(1 for _, d in G.nodes(data='cog') if d == 1),
          "L-nodes:", sum(1 for _, d in G.nodes(data='cog') if d == 0))