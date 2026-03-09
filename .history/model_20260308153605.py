# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer (GAT) as described in Eqs. (16)-(18).
    Uses admittance (complex-valued adjacency) as edge weights |A_ij|.
    Supports multi-head attention.
    """

    def __init__(self, in_features: int, out_features: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.dropout = dropout

        # One W^k per head: (n_heads, in_features, out_features)
        self.W = nn.Parameter(torch.Tensor(n_heads, in_features, out_features))
        # Attention vector a^k: concat of two halves -> (n_heads, 2*out_features)
        self.a = nn.Parameter(torch.Tensor(n_heads, 2 * out_features))

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

    def forward(self, H: torch.Tensor, A_abs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H      : (batch, n, in_features)  - feature matrix
            A_abs  : (batch, n, n)             - |Y| element-wise absolute admittance
        Returns:
            H_out  : (batch, n, out_features)
        """
        B, n, _ = H.shape
        head_outputs = []

        for k in range(self.n_heads):
            # Wh: (B, n, out_features)
            Wh = torch.matmul(H, self.W[k])  # (B, n, out_f)

            # Attention logits e_ij^k = a^k @ [Wh_i || Wh_j]
            # Efficient: e_ij = (Wh * a1).sum(-1, keepdim=True) + (Wh * a2).sum(-1)
            a1 = self.a[k, :self.out_features]   # (out_f,)
            a2 = self.a[k, self.out_features:]   # (out_f,)

            e_i = (Wh * a1).sum(dim=-1, keepdim=True)  # (B, n, 1)
            e_j = (Wh * a2).sum(dim=-1, keepdim=True)  # (B, n, 1)
            # e_ij: (B, n, n)
            e_ij = self.leaky_relu(e_i + e_j.transpose(1, 2))

            # Mask: only attend where |A_ij| > 0 (neighbors + self)
            mask = (A_abs > 0).float()  # (B, n, n)
            # Add self-connections
            eye = torch.eye(n, device=H.device).unsqueeze(0).expand(B, -1, -1)
            mask = (mask + eye).clamp(0, 1)

            # Softmax over neighbors
            e_ij = e_ij.masked_fill(mask == 0, float('-inf'))
            alpha = F.softmax(e_ij, dim=-1)  # (B, n, n)
            alpha = torch.nan_to_num(alpha, nan=0.0)

            # Weight by |A_ij|, then aggregate: Eq. (16)
            # alpha weighted by admittance magnitude
            alpha_weighted = alpha * A_abs  # (B, n, n)
            # Renormalize
            denom = alpha_weighted.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            alpha_weighted = alpha_weighted / denom

            # Aggregate: (B, n, out_f)
            out = torch.bmm(alpha_weighted, Wh)
            head_outputs.append(out)

        # Average over heads (Eq. 16: 1/K_head * sum)
        H_agg = torch.stack(head_outputs, dim=0).mean(dim=0)  # (B, n, out_f)
        return H_agg


class FeedForwardLayer(nn.Module):
    """Two-layer feed-forward: Linear + ReLU + Linear."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class AddNormLayer(nn.Module):
    """
    Add & Normalize layer (Eq. 19-20).
    Collects all dense inputs (DenseNet-style), sums, then layer-normalizes.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        # Element-wise sum of all inputs (dense connection)
        out = inputs[0]
        for x in inputs[1:]:
            out = out + x
        return self.norm(out)


class GATBlock(nn.Module):
    """
    One GAT Block (Fig. 1):
        GAT Layer -> Add&Norm -> FeedForward -> Add&Norm
    Uses dense (DenseNet-style) skip connections.
    """

    def __init__(self, d_model: int, d_ff: int, n_heads: int = 4):
        super().__init__()
        self.gat = GraphAttentionLayer(d_model, d_model, n_heads=n_heads)
        self.add_norm1 = AddNormLayer(d_model)
        self.ff = FeedForwardLayer(d_model, d_ff)
        self.add_norm2 = AddNormLayer(d_model)

    def forward(self, H: torch.Tensor, A_abs: torch.Tensor,
                prev_outputs: list) -> torch.Tensor:
        """
        Args:
            H           : current input (B, n, d_model)
            A_abs       : (B, n, n)
            prev_outputs: list of all previous block outputs for dense connection
        Returns:
            out: (B, n, d_model)
        """
        gat_out = self.gat(H, A_abs)

        # Dense connection: Add&Norm over current + all previous
        all_inputs_1 = [gat_out, H] + prev_outputs
        norm1_out = self.add_norm1(*all_inputs_1)

        ff_out = self.ff(norm1_out)

        all_inputs_2 = [ff_out, norm1_out] + all_inputs_1
        out = self.add_norm2(*all_inputs_2)
        return out


class PIGNN(nn.Module):
    """
    Physics-Informed Graph Neural Network for AC Power Flow.

    Architecture (Fig. 1):
        Inputs: H (n x 5 feature matrix), A (n x n admittance matrix)
        -> N GAT blocks (cascade, with dense connections)
        -> Reshape (flatten node features)
        -> FC Layer 1 -> FC Layer 2
        -> FC Layer 3 (V_real) | FC Layer 4 (V_imag)
        Outputs: V_real (n,), V_imag (n,)

    Input feature dimension per node = 2:
        [P+jQ real part (or just P for PV), P+jQ imag part (or 0 for PV),
         V (for PV/SL else 0)]
    Per paper Eq.(1): H^(0) = [P_vec, Q_vec, V_vec]
    P, Q, V -> 1 col each = 3 features total
    (We treat real/imag of S as separate features)
    """

    def __init__(
        self,
        in_features: int = 3,    # real(S), imag(S), V
        d_model: int = 256,
        d_ff: int = 256,
        n_gat_blocks: int = 2,
        n_heads: int = 4,
        n_buses: int = 39,       # known at train time for FC layers
    ):
        super().__init__()
        self.n_buses = n_buses
        self.d_model = d_model
        self.n_gat_blocks = n_gat_blocks

        # Input projection to d_model
        self.input_proj = nn.Linear(in_features, d_model)

        # GAT blocks
        self.gat_blocks = nn.ModuleList([
            GATBlock(d_model, d_ff, n_heads=n_heads)
            for _ in range(n_gat_blocks)
        ])

        # FC layers after reshape
        fc_input_dim = n_buses * d_model
        fc_hidden = 256

        self.fc1 = nn.Linear(fc_input_dim, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, fc_hidden)
        # Parallel heads for real and imaginary parts
        self.fc3_real = nn.Linear(fc_hidden, n_buses)
        self.fc4_imag = nn.Linear(fc_hidden, n_buses)

    def forward(self, H: torch.Tensor, A: torch.Tensor):
        """
        Args:
            H : (B, n, in_features)  - feature matrix per Eqs. (1-5)
            A : (B, n, n)            - complex admittance matrix Y

        Returns:
            V_real : (B, n) - real part of predicted voltage
            V_imag : (B, n) - imaginary part of predicted voltage
        """
        # Admittance magnitude for GAT masking/weighting
        A_abs = torch.abs(A)  # (B, n, n)

        # Project input features
        x = F.relu(self.input_proj(H))  # (B, n, d_model)

        # Pass through GAT blocks with dense connections
        prev_outputs = []
        for block in self.gat_blocks:
            x = block(x, A_abs, prev_outputs)
            prev_outputs.append(x)

        # Reshape: (B, n*d_model)
        B = x.shape[0]
        x_flat = x.reshape(B, -1)

        # FC layers
        x_fc = F.relu(self.fc1(x_flat))
        x_fc = F.relu(self.fc2(x_fc))

        V_real = self.fc3_real(x_fc)  # (B, n)
        V_imag = self.fc4_imag(x_fc)  # (B, n)

        return V_real, V_imag