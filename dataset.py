# dataset.py
"""
Dataset generation for PIGNN using pandapower case39.

Pre-training: Randomly disconnect 1-10 branches, vary loads/gens by 0.8-1.2.
              Self-supervised (no labels needed).
Fine-tuning:  Supervised - use pandapower AC power flow as labels.

Per paper Section IV-A-1:
  - 10,000 power networks via random branch disconnections + data augmentation
  - 85% pre-training, 15% fine-tuning/testing
  - Pre-train: multiply P/Q by independent random in [0.8, 1.2] per network
    -> 800,000 samples total
  - Fine-tune/test: 20,000 samples, split 50/20/30
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandapower as pp
import pandapower.networks as pn
import warnings
import pandapower.topology as top
import networkx as nx

warnings.filterwarnings('ignore')


# -------------------------------------------------------------------------
# Helper: Build complex admittance matrix from pandapower network
from pandapower.pypower.makeYbus import makeYbus
from pandapower.pypower.makeSbus import makeSbus
from pandapower.converter.pypower import to_ppc
# -------------------------------------------------------------------------

def get_pinn_data(net):
    """
    一次性提取 PINN 损失函数所需的所有导纳矩阵和节点掩码
    """
    pp.runpp(net)
    ppc = net._ppc
    baseMVA, bus, gen, branch = ppc["baseMVA"], ppc["bus"], ppc["gen"], ppc["branch"]

    # 1. 构建 Ybus
    Ybus, _, _ = makeYbus(baseMVA, bus, branch)
    Ybus = Ybus.toarray() # 转为稠密矩阵 (n, n)
    
    # 2. 确定节点类型
    # bus[:, 1] 是 BUS_TYPE: 1=PQ, 2=PV, 3=Slack
    T_PQ = (bus[:, 1] == 1).astype(float)
    T_PV = (bus[:, 1] == 2).astype(float)
    T_SL = (bus[:, 1] == 3).astype(float)
    
    # 3. 提取已知量 (S_known, V_known)
    # S = P + jQ (标幺值)
    Sbus = makeSbus(baseMVA, bus, gen) 
    
    # V_known: 对于 PV 和 SL 节点，记录其目标电压幅值
    V_known = np.zeros(len(bus))
    # 对于 PV 和 Slack 节点，已知量是电压幅值 (bus[:, 7])
    v_mask = (bus[:, 1] == 2) | (bus[:, 1] == 3)
    V_known[v_mask] = bus[v_mask, 7] 
        
    return {
        "Y": Ybus,
        "S_known": Sbus,
        "V_known": V_known,
        "T_PQ": T_PQ,
        "T_PV": T_PV,
        "T_SL": T_SL,
    }

def extract_features(net: pp.pandapowerNet, 
                     T_PQ: np.ndarray, T_PV: np.ndarray, T_SL: np.ndarray,
                     ):
    """
    保持原结构：根据 Eq. (3)-(5) 构建 H = [P, Q, V]
    """
    # 直接调用上面的标准化函数获取物理量
    pinn_dict = get_pinn_data(net)
    S_known = pinn_dict["S_known"]
    V_known_vec = pinn_dict["V_known"]
    
    n = len(S_known)
    H = np.zeros((n, 3))

    # H 向量构建逻辑 (完全遵循论文 Eq. 3-5)
    H[:, 0] = S_known.real             # P_net (PQ + PV)
    H[:, 1] = S_known.imag * T_PQ      # Q_net (Only PQ)
    H[:, 2] = V_known_vec * (T_PV + T_SL) # V_known (PV + Slack)

    return H, S_known, V_known_vec

def run_powerflow_labels(net: pp.pandapowerNet):
    """
    保持原结构：运行潮流并提取电压标签
    """
    try:
        # 使用 pp.runpp 运行，但从返回的内部 ppc 提取结果
        pp.runpp(net, algorithm='nr', verbose=False)
        # 获取运行后的内部 ppc (已包含计算结果)
        ppc = to_ppc(net)
        bus = ppc["bus"]
        
        vm = bus[:, 7]        # 第 8 列是 VM_PU
        va = np.deg2rad(bus[:, 8]) # 第 9 列是 VA_DEGREE
        
        V_real = vm * np.cos(va)
        V_imag = vm * np.sin(va)
        
        return V_real, V_imag
    except Exception:
        return None, None

# -------------------------------------------------------------------------
# Network perturbation helpers
# -------------------------------------------------------------------------
import copy 
def perturb_loads_gens(net: pp.pandapowerNet, scale_range=(0.8, 1.2)):
    """Multiply each load/gen P,Q by independent random factor in scale_range."""
    net = copy.deepcopy(net)
    lo, hi = scale_range
    for idx in net.load.index:
        f = np.random.uniform(lo, hi)
        net.load.at[idx, 'p_mw'] *= f
        net.load.at[idx, 'q_mvar'] *= f
    for idx in net.gen.index:
        f = np.random.uniform(lo, hi)
        if net.gen.at[idx, 'p_mw'] <= net.gen.at[idx, 'max_p_mw']:
            net.gen.at[idx, 'p_mw'] *= f
        else:
            net.gen.at[idx, 'p_mw'] = net.gen.at[idx, 'max_p_mw']
    return net

def is_network_connected(net: pp.pandapowerNet) -> bool:
    """Check if pandapower network is fully connected."""
    G = top.create_nxgraph(net, include_trafos=True)
    return nx.is_connected(G)

def disconnect_random_branches(net: pp.pandapowerNet, n_disconnect: int):
    """
    Randomly disconnect n_disconnect branches (lines + transformers).
    Ensures the network remains connected (best effort).
    """
    net = copy.deepcopy(net)
    available_lines = list(net.line[net.line.in_service].index)
    n_disconnect = min(n_disconnect, len(available_lines) - 1)
    if n_disconnect <= 0:
        return net
    chosen = np.random.choice(available_lines, size=n_disconnect, replace=False)
    for line_idx in chosen:
        net.line.at[line_idx, 'in_service'] = False
    return net

# -------------------------------------------------------------------------
# Datasets
# -------------------------------------------------------------------------

class PreTrainingDataset(Dataset):
    def __init__(self, samples): self.samples = samples
    def __len__(self):           return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'H':       torch.tensor(s['H'],            dtype=torch.float32),
            'Y_real':  torch.tensor(s['Y'].real,       dtype=torch.float32),
            'Y_imag':  torch.tensor(s['Y'].imag,       dtype=torch.float32),
            'S_real':  torch.tensor(s['S_known'].real, dtype=torch.float32),
            'S_imag':  torch.tensor(s['S_known'].imag, dtype=torch.float32),
            'V_known': torch.tensor(s['V_known'],      dtype=torch.float32),
            'T_PQ':    torch.tensor(s['T_PQ'],         dtype=torch.float32),
            'T_PV':    torch.tensor(s['T_PV'],         dtype=torch.float32),
            'T_SL':    torch.tensor(s['T_SL'],         dtype=torch.float32),
        }


class FineTuningDataset(Dataset):
    """
    Supervised fine-tuning dataset.
    Labels are AC power flow solutions from pandapower.
    """

    def __init__(self, samples: list):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'H':        torch.tensor(s['H'],        dtype=torch.float32),
            'Y_real':   torch.tensor(s['Y'].real,   dtype=torch.float32),
            'Y_imag':   torch.tensor(s['Y'].imag,   dtype=torch.float32),
            'S_real':   torch.tensor(s['S_known'].real, dtype=torch.float32),
            'S_imag':   torch.tensor(s['S_known'].imag, dtype=torch.float32),
            'V_known':  torch.tensor(s['V_known'],  dtype=torch.float32),
            'T_PQ':     torch.tensor(s['T_PQ'],     dtype=torch.float32),
            'T_PV':     torch.tensor(s['T_PV'],     dtype=torch.float32),
            'T_SL':     torch.tensor(s['T_SL'],     dtype=torch.float32),
            'V_real_label': torch.tensor(s['V_real_label'], dtype=torch.float32),
            'V_imag_label': torch.tensor(s['V_imag_label'], dtype=torch.float32),
        }


def generate_datasets(
    n_networks: int = 300,       # reduced for quick test (paper uses 10000)
    n_pretrain_variations: int = 10,  # load variations per network for pretrain
    n_finetune_variations: int = 5,
):
    """
    Generate pre-training and fine-tuning datasets for case39.

    Paper: 10,000 networks -> 85% pretrain, 15% finetune/test
    Pretrain: 800,000 samples (load variations)
    Finetune: 20,000 samples
    """
    print("Loading pandapower case39...")
    base_net = pn.case39()

    # Get static info from base network
    pinn_data = get_pinn_data(base_net)
    T_PQ_base, T_PV_base, T_SL_base = pinn_data['T_PQ'], pinn_data['T_PV'], pinn_data['T_SL']
    n_buses = len(T_PQ_base)
    print(f"  n_buses={n_buses}, n_lines={len(base_net.line)}")
    print(f"  PQ buses: {int(T_PQ_base.sum())}, PV buses: {int(T_PV_base.sum())}, "
          f"Slack buses: {int(T_SL_base.sum())}")

    pretrain_samples = []
    finetune_samples = []

    print(f"\nGenerating {n_networks} perturbed networks...")
    n_pretrain = int(0.85 * n_networks)
    n_finetune = n_networks - n_pretrain

    for i in range(n_networks):
        # Disconnect 1-3 random branches
        # n_disc = np.random.randint(1, min(3, len(base_net.line) - 5) + 1)
        n_disc = 0
        net_topo = disconnect_random_branches(base_net, n_disc)

        # Check if network is connected
        if not is_network_connected(net_topo):
            continue

        # Recompute bus types and Y for this topology
        pinn_data = get_pinn_data(net_topo)
        Y, T_PQ, T_PV, T_SL = pinn_data['Y'], pinn_data['T_PQ'], pinn_data['T_PV'], pinn_data['T_SL']
        
        is_pretrain = (i < n_pretrain)
        n_variations = n_pretrain_variations if is_pretrain else n_finetune_variations

        for _ in range(n_variations):
            # Perturb loads and generators
            net_var = perturb_loads_gens(net_topo, scale_range=(0.8, 1.2))
            H, S_known, V_known = extract_features(
                net_var, T_PQ, T_PV, T_SL
            )
            sample = {
                    'H': H, 'Y': Y,
                    'S_known': S_known, 'V_known': V_known,
                    'T_PQ': T_PQ, 'T_PV': T_PV, 'T_SL': T_SL,
            }
            if is_pretrain:
                pretrain_samples.append(sample)
            else:
                # For fine-tuning, run AC power flow to get labels
                try:
                    V_real_lbl, V_imag_lbl = run_powerflow_labels(
                        net_var
                    )
                    if V_real_lbl is None:
                        continue
                    # Permute labels too
                    sample['V_real_label'] = V_real_lbl
                    sample['V_imag_label'] = V_imag_lbl
                    finetune_samples.append(sample)
                except Exception:
                    continue

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_networks}] pretrain={len(pretrain_samples)}, "
                  f"finetune={len(finetune_samples)}")

    print(f"\nGenerated: {len(pretrain_samples)} pre-train, "
          f"{len(finetune_samples)} fine-tune samples")
    return pretrain_samples, finetune_samples