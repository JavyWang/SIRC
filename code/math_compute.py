#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# File: math_compute.py
# Language: Python 3.12
# Author:  Jingwei Wang & Gengjun Yao
# Date:    2026-06-30
# License: MIT
# Description:
#   math compute R0/final size # HER+HBA 
# -----------------------------------------------------------------------------

import numpy as np
from scipy.integrate import quad

__all__ = [
    "k_mean_HER", 
    "R0_HER", 
    "final_size_bisect_HER", 
    "solve_R0_final_size_HBA"
]

# ==========================================
# HER Network Calculations
# ==========================================

def k_mean_HER(n_l: int, n_h: int, p_ll: float, p_hl: float):
    """
    Calculate the expected homogeneous (k1) and heterogeneous (k2) degrees 
    for L-nodes (regular agents) in HER networks.
    """
    k1_mean = (n_l - 1) * p_ll
    k2_mean = n_h * p_hl
    return k1_mean, k2_mean


def R0_HER(beta: float, gamma: float, psi: float, k1_mean: float, k2_mean: float):
    """
    Calculate the Basic Reproduction Number (R0) and effective recovery rate (mu) 
    for HER networks based on mean-field approximation.
    """
    mu = 1.0 - (1.0 - gamma) * (1.0 - psi)**(k2_mean)
    R0 = beta * k1_mean / mu
    return R0, mu


def final_size_bisect_HER(R0: float, tol: float = 1e-12, maxiter: int = 200) -> float:
    """
    Solve the self-consistent transcendental equation for the final outbreak size 
    in HER networks using the bisection method.
    Equation: r = 1 - exp(-R0 * r)
    """
    if R0 <= 1.0:
        return 0.0
    
    a, b = 1e-12, 1.0
    fa = 1.0 - np.exp(-R0 * a) - a
    
    for _ in range(maxiter):
        m = 0.5 * (a + b)
        fm = 1.0 - np.exp(-R0 * m) - m
        
        if abs(fm) < tol:
            return m
        if fa * fm < 0:
            b = m
        else:
            a = m
            fa = fm
            
    return 0.5 * (a + b)


# ==========================================
# HBA Network Calculations
# ==========================================

def solve_R0_final_size_HBA(
    beta: float, 
    gamma: float, 
    psi: float, 
    nt_l: int, 
    nt_h: float, 
    m_l: int, 
    m_h: int, 
    p_ll: float, 
    p_hl: float, 
    n_l: int
):
    """
    Calculate the cumulative infection hazard (phi), final outbreak size (R_inf_l), 
    average homogeneous degree (avg_k1), and Basic Reproduction Number (R0) 
    for L-nodes in Heterogeneous Barabasi-Albert (HBA) networks.
    """
    
    # ---------------------------------------------------------
    # Boundary Condition 1: Absence of Correctors (H = 0)
    # Physically, if there are no correctors, the network degrades to a standard homogeneous BA network.
    # Regular agents can only connect to each other.
    # ---------------------------------------------------------
    if nt_h <= 1e-6 or m_h <= 0:
        nt_h = 0.0
        m_h = 0
        p_hl = 0.0
        p_ll = 1.0
        psi = 0.0  # Persuasion is meaningless without correctors
        
    # ---------------------------------------------------------
    # Boundary Condition 2: Extreme Heterophily (p_ll -> 0)
    # If regular agents ONLY connect to correctors, c1 -> 0. 
    # This creates a singularity in the continuous mean-field degree distribution.
    # ---------------------------------------------------------
    if p_ll < 1e-6:
        # Return NaNs to safely skip this unphysical extreme state in plotting
        return np.nan, np.nan, np.nan, np.nan

    # Calculate degree growth constants (c1, c2) based on L-nodes' perspective
    D = 2.0 * nt_l * m_l * p_ll + nt_h * m_h * p_hl + nt_l * m_l * p_hl
    c1 = (nt_l * m_l * p_ll) / D
    c2 = (nt_h * m_h * p_hl) / D
    b_val = c1 + c2
    
    # Degree distribution parameters for L-nodes
    gamma_exp = 1.0 + 1.0 / b_val
    A = (c1 * m_l / b_val) ** (1.0 / b_val)
    C_val = m_l * (p_ll - c1 / b_val)
    
    # Add a tiny epsilon to k_min to prevent zero-power singularity at the integral lower bound
    k_min = m_l * p_ll + 1e-9
    
    # Estimate the maximum degree based on the total number of L-nodes
    k_max = C_val + ((c1 * m_l) / b_val) * ((n_l / nt_l) ** b_val)
    
    # Expected homogeneous degree <k1> for L-nodes
    avg_k1 = m_l * (p_ll + c1 / (1.0 - b_val))
    
    # Heterogeneous degree mapping function: k2 as a continuous function of k1
    def k2_func(k):
        return (c2 / c1) * k + m_l * ((1.0 - p_ll) - p_ll * c2 / c1)
    
    # Effective recovery rate mapping function
    def delta_k(k):
        return 1.0 - (1.0 - gamma) * (1.0 - psi) ** k2_func(k)
    
    # Probability density function for homogeneous degree k1
    def p_k(k):
        # Ensure the base is strictly positive to avoid complex numbers or division errors
        base = max(k - C_val, 1e-12)
        return (1.0 / b_val) * A * (base) ** (-gamma_exp)
    
    # ---------------------------------------------------------
    # 1. Solve the self-consistent equation for phi
    # ---------------------------------------------------------
    def self_consistent_eq(phi_val):
        """Right side of the self-consistent equation."""
        def integrand(k):
            return k * p_k(k) * (1.0 - np.exp(-beta * k * phi_val)) / delta_k(k)
        
        integral, _ = quad(integrand, k_min, k_max, limit=1000, epsabs=1e-6)
        return integral / avg_k1
    
    # Iterative solver for phi
    phi = 1.0  # Initial guess
    for _ in range(10000):
        phi_new = self_consistent_eq(phi)
        if abs(phi_new - phi) < 1e-6:
            break
        phi = phi_new
        
    # ---------------------------------------------------------
    # 2. Calculate Final Outbreak Size (Cumulative Infection)
    # ---------------------------------------------------------
    def integrand_R(k):
        return p_k(k) * np.exp(-beta * k * phi)

    s_inf, _ = quad(integrand_R, k_min, k_max, limit=1000, epsabs=1e-6)
    R_inf_l = 1.0 - s_inf  # Final outbreak size among L-nodes
    
    # ---------------------------------------------------------
    # 3. Calculate the Basic Reproduction Number (R0)
    # ---------------------------------------------------------
    def calc_R0(avg_k1_val):
        def integrand_R0(k):
            return (k**2) * p_k(k) / delta_k(k)
            
        integral_c, _ = quad(integrand_R0, k_min, k_max, limit=1000, epsabs=1e-6)
        return beta * (integral_c / avg_k1_val)
        
    R0 = calc_R0(avg_k1)
    
    return phi, R_inf_l, avg_k1, R0