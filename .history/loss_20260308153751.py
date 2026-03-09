# loss.py
"""
Physics-informed loss functions for PIGNN.
Implements Eqs. (7)-(14) from the paper.
"""

import torch
import torch.nn as nn


def safe_reciprocal(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Element-wise reciprocal. When x(i)=0, use mean of x instead.
    Implements the X^{-1} operator described in the paper.
    """
    mean_val = x.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    denom = torch.where(x.abs() < eps, mean_val, x.abs())
    return 1.0 / denom


def physics_informed_loss(
    V_real: torch.Tensor,  # (B, n)
    V_imag: torch.Tensor,  # (B, n)
    Y: torch.Tensor,       # (B, n, n) complex admittance matrix
    S_known: torch.Tensor, # (B, n) complex - known S for PQ/PV buses
    V_known: torch.Tensor, # (B, n) real - known |V| for PV/SL buses (0 elsewhere)
    T_PQ: torch.Tensor,    # (B, n) binary
    T_PV: torch.Tensor,    # (B, n) binary
    T_SL: torch.Tensor,    # (B, n) binary
    w1: float = 1.0,
    w2: float = 100.0,
    w3: float = 100.0,
):
    """
    Compute physics-informed LOSS = w1*loss1 + w2*loss2 + w3*loss3.

    Eq. (7):  LOSS = sum_i w_i * loss_i
    Eq. (8):  S_hat = V_hat ∘ (Y @ V_hat)*
    Eq. (9):  D1 = |S^{-1}| ∘ [|S_hat-S| ∘ T_PQ + |Real(S_hat-S)| ∘ T_PV]
    Eq. (10): loss1 = (1/n) * sum D1(i)
    Eq. (11): D2 = ||V_hat| ∘ (T_PV + T_SL) - V| ∘ |V^{-1}|
    Eq. (12): loss2 = (1/n) * sum D2(i)
    Eq. (13): D3 = |Imag(V_hat) ∘ T_SL| ∘ |V^{-1}|
    Eq. (14): loss3 = (1/n) * sum D3(i)
    """
    B, n = V_real.shape

    # Predicted complex voltage: V_hat = V_real + j*V_imag
    V_hat = torch.complex(V_real, V_imag)  # (B, n)

    # ------------------------------------------------------------------ #
    # Eq. (8): S_hat = V_hat ∘ (Y @ V_hat)*
    # Y: (B, n, n), V_hat: (B, n) -> (B, n, 1)
    YV = torch.bmm(Y, V_hat.unsqueeze(2)).squeeze(2)  # (B, n)
    S_hat = V_hat * YV.conj()                          # (B, n)

    # ------------------------------------------------------------------ #
    # Eq. (9): D1
    # S^{-1} - element-wise reciprocal of |S|
    S_abs = S_known.abs()  # (B, n)
    S_inv_abs = safe_reciprocal(S_abs)  # (B, n)

    dS = S_hat - S_known  # (B, n) complex
    #print first element of the tensor
    # print(f"dS: {dS[0,0]}, S_known: {S_known[0,0]}")
    
    # PQ contribution: |dS| for all (P & Q mismatch)
    PQ_term = dS.abs() * T_PQ  # (B, n)
    # PV contribution: |Real(dS)| for P mismatch only
    PV_term = dS.real.abs() * T_PV  # (B, n)

    D1 = S_inv_abs * (PQ_term)  # (B, n)
    D2 = S_inv_abs * (PV_term)  # (B, n)
    loss1 = D1.mean(dim=-1).mean()         # scalar
    loss2 = D2.mean(dim=-1).mean()         # scalar

    # ------------------------------------------------------------------ #
    # Eq. (11): D2 = ||V_hat| ∘ (T_PV + T_SL) - V_known| ∘ |V^{-1}|
    V_hat_mag = V_hat.abs()  # (B, n)
    T_PVSL = (T_PV + T_SL).clamp(0, 1)

    V_known_safe = V_known.clone()
    # Replace zeros in V_known with mean for reciprocal
    V_inv = safe_reciprocal(V_known_safe)  # (B, n)

    D3 = (V_hat_mag * T_PVSL - V_known).abs() * V_inv  # (B, n)
    loss3 = D3.mean(dim=-1).mean()

    # ------------------------------------------------------------------ #
    # Eq. (13): D4 = |Imag(V_hat) ∘ T_SL| ∘ |V^{-1}|
    D4 = (V_imag * T_SL).abs() * V_inv  # (B, n)
    loss4 = D4.mean(dim=-1).mean()

    # ------------------------------------------------------------------ #
    # Eq. (7): LOSS = w1*loss1 + w2*loss2 + w3*loss3
    total_loss = w1 * (loss1 + loss2) + w2 * loss3 + w3 * loss4

    return total_loss, loss1, loss2, loss3, loss4, D1, D2, D3, D4  

def mse_loss_supervised(
    V_real_pred: torch.Tensor,
    V_imag_pred: torch.Tensor,
    V_real_true: torch.Tensor,
    V_imag_true: torch.Tensor,
) -> torch.Tensor:
    """MSE loss for supervised fine-tuning stage."""
    # print(V_real_pred)
    loss_real = ((V_real_pred - V_real_true) ** 2).mean()
    loss_imag = ((V_imag_pred - V_imag_true) ** 2).mean()
    return loss_real + loss_imag
