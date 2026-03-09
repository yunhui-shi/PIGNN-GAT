# train.py
"""
Pre-training (self-supervised, physics-informed loss) and
fine-tuning (supervised, MSE loss) for PIGNN.
"""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from model import PIGNN
from loss import physics_informed_loss, mse_loss_supervised
from dataset import (
    PreTrainingDataset, FineTuningDataset, generate_datasets
)
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('./runs')


def batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def pretrain_epoch(model: PIGNN, loader: DataLoader,
                   optimizer: optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_l1 = 0.0
    total_l2 = 0.0
    total_l3 = 0.0
    total_l4 = 0.0

    for batch in loader:
        batch = batch_to_device(batch, device)
        H = batch['H']           # (B, n, 3)
        Y = torch.complex(batch['Y_real'], batch['Y_imag'])  # (B, n, n)
        S_known = torch.complex(batch['S_real'], batch['S_imag'])  # (B, n)
        V_known = batch['V_known']
        T_PQ = batch['T_PQ']
        T_PV = batch['T_PV']
        T_SL = batch['T_SL']
        print(T_PQ, T_PV, T_SL)
        optimizer.zero_grad()
        V_real_pred, V_imag_pred = model(H, Y)

        loss, l1, l2, l3, l4, _, _, _, _ = physics_informed_loss(
            V_real_pred, V_imag_pred, Y, S_known, V_known,
            T_PQ, T_PV, T_SL
        )

        if torch.isnan(loss):
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        total_loss += loss.item()
        total_l1 += l1.item()
        total_l2 += l2.item()
        total_l3 += l3.item()
        total_l4 += l4.item()

    return total_loss / max(len(loader), 1), total_l1 / max(len(loader), 1), total_l2 / max(len(loader), 1), total_l3 / max(len(loader), 1), total_l4 / max(len(loader), 1)


def finetune_epoch(model: PIGNN, loader: DataLoader,
                   optimizer: optim.Optimizer, device: torch.device,
                   freeze_gat: bool = True) -> float:
    """
    Fine-tuning: Only FC layers are trained (GAT blocks frozen).
    Uses MSE loss against AC power flow labels.
    """
    model.train()
    # Freeze GAT blocks
    if freeze_gat:
        for name, param in model.named_parameters():
            if 'gat_blocks' in name or 'input_proj' in name:
                param.requires_grad_(False)
            else:
                param.requires_grad_(True)

    total_loss = 0.0
    for batch in loader:
        batch = batch_to_device(batch, device)
        H = batch['H']           # (B, n, 3)
        Y = torch.complex(batch['Y_real'], batch['Y_imag'])
        V_real_lbl = batch['V_real_label']
        V_imag_lbl = batch['V_imag_label']

        optimizer.zero_grad()
        V_real_pred, V_imag_pred = model(H, Y)
        loss = mse_loss_supervised(V_real_pred, V_imag_pred, V_real_lbl, V_imag_lbl)

        if torch.isnan(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        total_loss += loss.item()

    # Unfreeze all for next stage
    for param in model.parameters():
        param.requires_grad_(True)

    return total_loss / max(len(loader), 1)


def train_pignn(
    n_networks: int = 300,
    pretrain_epochs: int = 30,
    finetune_epochs: int = 30,
    batch_size: int = 32,
    lr_pretrain: float = 1e-4,
    lr_finetune: float = 5e-4,
    d_model: int = 256,
    d_ff: int = 256,
    n_gat_blocks: int = 2,
    n_heads: int = 4,
    save_path: str = 'pignn_case39.pt',
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ------------------------------------------------------------------ #
    # Generate data if pretrain_samples.npy, finetune_samples.npy, bus_ids.npy not exist
    # ------------------------------------------------------------------ #
    import os 
    if not os.path.exists('dataset'):
        os.makedirs('dataset')
    if not os.path.exists('dataset/pretrain_samples.npy') or \
       not os.path.exists('dataset/finetune_samples.npy'):
        pretrain_samples, finetune_samples = generate_datasets(
            n_networks=n_networks,
            n_pretrain_variations=10,   
            n_finetune_variations=5,
        )
        # save to dataset npy
        np.save('dataset/pretrain_samples.npy', pretrain_samples)
        np.save('dataset/finetune_samples.npy', finetune_samples)
    else:
        pretrain_samples = np.load('dataset/pretrain_samples.npy', allow_pickle=True)
        finetune_samples = np.load('dataset/finetune_samples.npy', allow_pickle=True)
    n_buses = 39
    pretrain_ds = PreTrainingDataset(pretrain_samples)
    finetune_ds = FineTuningDataset(finetune_samples)
    # Split fine-tune: 50% train, 20% val, 30% test
    n_ft = len(finetune_ds)
    n_ft_train = int(0.5 * n_ft)
    n_ft_val = int(0.2 * n_ft)
    n_ft_test = n_ft - n_ft_train - n_ft_val
    ft_train, ft_val, ft_test = random_split(
        finetune_ds, [n_ft_train, n_ft_val, n_ft_test],
        generator=torch.Generator().manual_seed(42)
    )

    pretrain_loader = DataLoader(pretrain_ds, batch_size=batch_size,
                                 shuffle=True, num_workers=0)
    ft_train_loader = DataLoader(ft_train, batch_size=batch_size,
                                 shuffle=True, num_workers=0)
    ft_val_loader = DataLoader(ft_val, batch_size=batch_size,
                               shuffle=False, num_workers=0)
    ft_test_loader = DataLoader(ft_test, batch_size=batch_size,
                                shuffle=False, num_workers=0)

    print(f"\nData splits:")
    print(f"  Pre-train: {len(pretrain_ds)}")
    print(f"  Fine-tune train: {n_ft_train}, val: {n_ft_val}, test: {n_ft_test}")

    # ------------------------------------------------------------------ #
    # Build model
    # ------------------------------------------------------------------ #
    model = PIGNN(
        in_features=3,
        d_model=d_model,
        d_ff=d_ff,
        n_gat_blocks=n_gat_blocks,
        n_heads=n_heads,
        n_buses=n_buses,
    ).to(device)
    
    print(model)
    writer.add_graph(model, (torch.randn(1, n_buses, 3).to(device),
                             torch.randn(1, n_buses, n_buses).to(device)))
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {n_params:,}")

    # ------------------------------------------------------------------ #
    # Stage 1: Pre-training (self-supervised, physics-informed loss)
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("STAGE 1: Pre-training (Physics-Informed Loss)")
    print("="*60)
    optimizer_pre = optim.Adamax(model.parameters(), lr=lr_pretrain)
    scheduler_pre = optim.lr_scheduler.StepLR(optimizer_pre, step_size=10, gamma=0.5)

    best_pretrain_loss = float('inf')
    for epoch in range(pretrain_epochs):
        loss, l1, l2, l3, l4 = pretrain_epoch(model, pretrain_loader, optimizer_pre, device)
        scheduler_pre.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:3d}/{pretrain_epochs}] | "
                  f"Physics Loss: {loss:.6f} | L1: {l1:.6f} | L2: {l2:.6f} | L3: {l3:.6f} | L4: {l4:.6f}")
        if loss < best_pretrain_loss:
            best_pretrain_loss = loss
            torch.save({'model_state': model.state_dict(),
                        'n_buses': n_buses,
                        'stage': 'pretrained'},
                       save_path.replace('.pt', '_pretrained.pt'))

    print(f"\nPre-training complete. Best loss: {best_pretrain_loss:.6f}")

    # ------------------------------------------------------------------ #
    # Stage 2: Fine-tuning (supervised, MSE loss, FC layers only)
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("STAGE 2: Fine-tuning (Supervised MSE Loss, FC layers only)")
    print("="*60)
    optimizer_ft = optim.Adamax(
        [p for n, p in model.named_parameters()
         if 'gat_blocks' not in n and 'input_proj' not in n],
        lr=lr_finetune
    )
    scheduler_ft = optim.lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.5)

    best_val_loss = float('inf')
    for epoch in range(finetune_epochs):
        train_loss = finetune_epoch(model, ft_train_loader, optimizer_ft,
                                    device, freeze_gat=True)
        scheduler_ft.step()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in ft_val_loader:
                batch = batch_to_device(batch, device)
                H = batch['H']
                Y = torch.complex(batch['Y_real'], batch['Y_imag'])
                V_r_pred, V_i_pred = model(H, Y)
                val_loss += mse_loss_supervised(
                    V_r_pred, V_i_pred,
                    batch['V_real_label'], batch['V_imag_label']
                ).item()
        val_loss /= max(len(ft_val_loader), 1)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:3d}/{finetune_epochs}] | "
                  f"Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

        writer.add_scalar('finetune_loss', val_loss, epoch)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state': model.state_dict(),
                'n_buses': n_buses,
                'stage': 'finetuned',
                'd_model': d_model, 'd_ff': d_ff,
                'n_gat_blocks': n_gat_blocks, 'n_heads': n_heads,
            }, save_path)
            print(f"    -> Saved best model (val_loss={val_loss:.6f})")

    print(f"\nFine-tuning complete. Best val loss: {best_val_loss:.6f}")
    print(f"Model saved to: {save_path}")
    return model, ft_test_loader

if __name__ == '__main__':
    model, test_loader = train_pignn(
        n_networks=100,
        pretrain_epochs=300,
        finetune_epochs=50,
        batch_size=128,
    )
    print("\nTraining complete!")