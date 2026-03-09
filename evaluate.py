# evaluate.py
"""
Evaluate PIGNN vs pandapower AC power flow on case39.
Computes D1, D2, D3 metrics and voltage errors.
"""

import torch
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import matplotlib.pyplot as plt
import time

from model import PIGNN
from loss import physics_informed_loss
from dataset import (
    extract_features, run_powerflow_labels, perturb_loads_gens,get_pinn_data
)


def evaluate_single_sample(model, net, device):
    """
    Evaluate PIGNN on a single pandapower network.
    Returns predictions, labels, physics loss, and timing.
    """
    pinn_data = get_pinn_data(net)
    T_PQ, T_PV, T_SL, Y = pinn_data["T_PQ"], pinn_data["T_PV"], pinn_data["T_SL"], pinn_data["Y"]
    
    H, S_known, V_known = extract_features(net, T_PQ, T_PV, T_SL)

    # Tensors
    H_t = torch.tensor(H, dtype=torch.float32).unsqueeze(0).to(device)
    Y_t = torch.tensor(Y, dtype=torch.complex64).unsqueeze(0).to(device)
    S_t = torch.tensor(S_known, dtype=torch.complex64).unsqueeze(0).to(device)
    V_kn_t = torch.tensor(V_known, dtype=torch.float32).unsqueeze(0).to(device)
    T_PQ_t = torch.tensor(T_PQ, dtype=torch.float32).unsqueeze(0).to(device)
    T_PV_t = torch.tensor(T_PV, dtype=torch.float32).unsqueeze(0).to(device)
    T_SL_t = torch.tensor(T_SL, dtype=torch.float32).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        t0 = time.time()
        V_real_pred, V_imag_pred = model(H_t, Y_t)
        t_pignn = time.time() - t0

        loss, l1, l2, l3, l4, D1, D2, D3, D4 = physics_informed_loss(
            V_real_pred, V_imag_pred, Y_t, S_t, V_kn_t,
            T_PQ_t, T_PV_t, T_SL_t
        )

    # AC power flow labels
    t0 = time.time()
    V_real_ac, V_imag_ac = run_powerflow_labels(net)
    t_ac = time.time() - t0

    results = {
        'V_real_pred': V_real_pred.squeeze().cpu().numpy(),
        'V_imag_pred': V_imag_pred.squeeze().cpu().numpy(),
        'V_real_ac': V_real_ac,
        'V_imag_ac': V_imag_ac,
        'T_PQ': T_PQ, 'T_PV': T_PV, 'T_SL': T_SL,
        'loss': loss.item(),
        'D1': D1.squeeze().cpu().numpy(),
        'D2': D2.squeeze().cpu().numpy(),
        'D3': D3.squeeze().cpu().numpy(),
        't_pignn': t_pignn,
        't_ac': t_ac,
    }
    return results


def evaluate_test_set(model_path: str, n_test: int = 100):
    """Full evaluation on perturbed case39 networks."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    n_buses = ckpt['n_buses']

    model = PIGNN(
        in_features=3,
        d_model=ckpt.get('d_model', 256),
        d_ff=ckpt.get('d_ff', 256),
        n_gat_blocks=ckpt.get('n_gat_blocks', 2),
        n_heads=ckpt.get('n_heads', 4),
        n_buses=n_buses,
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Loaded model from {model_path} (stage: {ckpt.get('stage', 'unknown')})")

    base_net = pn.case39()
    pinn_data = get_pinn_data(base_net)
    T_PQ_base, T_PV_base, T_SL_base = pinn_data["T_PQ"], pinn_data["T_PV"], pinn_data["T_SL"]

    # Metrics storage
    all_vm_errors = []   # |V| error per bus (pu)
    all_va_errors = []   # angle error per bus (degrees)
    all_losses = []
    all_D1 = []
    all_D2 = []
    all_D3 = []
    t_pignn_list = []
    t_ac_list = []

    print(f"\nEvaluating {n_test} test samples...")
    for i in range(n_test):
        net = perturb_loads_gens(base_net, scale_range=(0.8, 1.2))
        res = evaluate_single_sample(model, net, device)

        if res['V_real_ac'] is None:
            continue

        # Voltage magnitude error
        Vm_pred = np.sqrt(res['V_real_pred']**2 + res['V_imag_pred']**2)
        Vm_ac = np.sqrt(res['V_real_ac']**2 + res['V_imag_ac']**2)
        vm_err = np.abs(Vm_pred - Vm_ac)

        # Voltage angle error
        Va_pred = np.degrees(np.arctan2(res['V_imag_pred'], res['V_real_pred']))
        Va_ac = np.degrees(np.arctan2(res['V_imag_ac'], res['V_real_ac']))
        va_err = np.abs(Va_pred - Va_ac)

        all_vm_errors.append(vm_err)
        all_va_errors.append(va_err)
        all_losses.append(res['loss'])
        all_D1.append(res['D1'])
        all_D2.append(res['D2'])
        all_D3.append(res['D3'])
        t_pignn_list.append(res['t_pignn'] * 1000)
        t_ac_list.append(res['t_ac'] * 1000)

    all_vm_errors = np.array(all_vm_errors)  # (n_test, n_buses)
    all_va_errors = np.array(all_va_errors)

    print("\n" + "="*60)
    print("EVALUATION RESULTS on IEEE 39-bus System")
    print("="*60)
    print(f"\n{'Metric':<35} {'PIGNN':>12} {'AC PF':>12}")
    print("-"*60)
    print(f"{'Avg Time per Sample (ms)':<35} "
          f"{np.mean(t_pignn_list):>12.2f} "
          f"{np.mean(t_ac_list):>12.2f}")
    print(f"{'Speedup Factor':<35} "
          f"{np.mean(t_ac_list)/np.mean(t_pignn_list):>12.1f}x")
    print(f"\n{'Max |V| Error (pu)':<35} {all_vm_errors.max():>12.6f}")
    print(f"{'Mean |V| Error (pu)':<35} {all_vm_errors.mean():>12.6f}")
    print(f"{'Max angle Error (deg)':<35} {all_va_errors.max():>12.4f}")
    print(f"{'Mean angle Error (deg)':<35} {all_va_errors.mean():>12.4f}")
    print(f"\n{'Mean Physics LOSS':<35} {np.mean(all_losses)*100:>12.4f}%")
    print(f"{'Mean D1 (power mismatch)':<35} {np.mean(all_D1)*100:>12.4f}%")
    print(f"{'Mean D2 (|V| mismatch PV/SL)':<35} {np.mean(all_D2)*100:>12.4f}%")
    print(f"{'Mean D3 (angle mismatch SL)':<35} {np.mean(all_D3)*100:>12.4f}%")

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    T_PQ_base, T_PV_base, T_SL_base = pinn_data["T_PQ"], pinn_data["T_PV"], pinn_data["T_SL"]
    bus_labels = np.arange(1, n_buses + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PIGNN vs AC Power Flow - IEEE 39-bus System', fontsize=14)

    # D1 per bus (mean over test samples)
    ax = axes[0, 0]
    mean_D1 = np.mean(all_D1, axis=0) * 100
    ax.bar(bus_labels[T_PQ_base == 1], mean_D1[T_PQ_base == 1],
           color='steelblue', label='PQ buses', alpha=0.8)
    ax.bar(bus_labels[T_PV_base == 1], mean_D1[T_PV_base == 1],
           color='orange', label='PV buses', alpha=0.8)
    ax.set_xlabel('Bus Number')
    ax.set_ylabel('D1 (%)')
    ax.set_title('D1: Power Mismatch (ΔP, ΔQ)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # D2 per bus (PV and SL buses only)
    ax = axes[0, 1]
    mean_D2 = np.mean(all_D2, axis=0) * 100
    pvsl_mask = (T_PV_base + T_SL_base) > 0
    ax.bar(bus_labels[pvsl_mask], mean_D2[pvsl_mask],
           color='green', alpha=0.8)
    ax.set_xlabel('Bus Number')
    ax.set_ylabel('D2 (%)')
    ax.set_title('D2: Voltage Magnitude Mismatch (PV/SL buses)')
    ax.grid(True, alpha=0.3)

    # Voltage magnitude comparison (one sample)
    ax = axes[1, 0]
    res_single = evaluate_single_sample(
        model, perturb_loads_gens(base_net), device
    )
    if res_single['V_real_ac'] is not None:
        Vm_pred_s = np.sqrt(res_single['V_real_pred']**2 + res_single['V_imag_pred']**2)
        Vm_ac_s = np.sqrt(res_single['V_real_ac']**2 + res_single['V_imag_ac']**2)
        ax.plot(bus_labels, Vm_ac_s, 'b-o', markersize=4, label='AC Power Flow', lw=2)
        ax.plot(bus_labels, Vm_pred_s, 'r--s', markersize=4, label='PIGNN', lw=2)
    ax.set_xlabel('Bus Number')
    ax.set_ylabel('Voltage Magnitude (pu)')
    ax.set_title('Voltage Magnitude: PIGNN vs AC Power Flow')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Voltage angle comparison
    ax = axes[1, 1]
    if res_single['V_real_ac'] is not None:
        Va_pred_s = np.degrees(np.arctan2(res_single['V_imag_pred'], res_single['V_real_pred']))
        Va_ac_s = np.degrees(np.arctan2(res_single['V_imag_ac'], res_single['V_real_ac']))
        ax.plot(bus_labels, Va_ac_s, 'b-o', markersize=4, label='AC Power Flow', lw=2)
        ax.plot(bus_labels, Va_pred_s, 'r--s', markersize=4, label='PIGNN', lw=2)
    ax.set_xlabel('Bus Number')
    ax.set_ylabel('Voltage Angle (degrees)')
    ax.set_title('Voltage Angle: PIGNN vs AC Power Flow')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('pignn_evaluation.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nPlot saved to 'pignn_evaluation.png'")

    return {
        'vm_errors': all_vm_errors,
        'va_errors': all_va_errors,
        'losses': all_losses,
    }


if __name__ == '__main__':
    evaluate_test_set('pignn_case39_pretrained.pt', n_test=100)