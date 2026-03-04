# main.py
"""
Full pipeline: train PIGNN on case39, then evaluate vs pandapower AC power flow.
"""

from train import train_pignn
from evaluate import evaluate_test_set


if __name__ == '__main__':
    print("=" * 70)
    print("PIGNN Power Flow Solver - IEEE 39-bus System")
    print("Based on: 'Cascading Failure Analysis Based on a")
    print("Physics-Informed Graph Neural Network' (IEEE Trans. Power Syst. 2023)")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    model, test_loader, bus_ids = train_pignn(
        n_networks=300,       # Paper uses 10,000; reduce for quick test
        pretrain_epochs=30,
        finetune_epochs=30,
        batch_size=32,
        lr_pretrain=1e-3,
        lr_finetune=5e-4,
        d_model=64,
        d_ff=128,
        n_gat_blocks=2,
        n_heads=4,
        save_path='pignn_case39.pt',
    )

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)
    results = evaluate_test_set('pignn_case39.pt', n_test=100)