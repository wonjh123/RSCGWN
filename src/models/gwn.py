"""Graph WaveNet backbone with time-varying graphs, as specified in the paper (Sec. 3.4, Fig. 1, eq. 9-13, 18).

Per layer (block x layer = 2 x 4, kernel 2, dilations 1, 2, 4, 8 -> receptive field 31 steps):
  H   = tanh(W_f * X) ⊙ sigmoid(W_g * X)                                        eq. (12), causal dilated conv
  Z_t = Σ_{q=0}^{2} (A_adp^T)^q H_t W_q + Σ_{q=1}^{2} (A_mix,t^T)^q H_t W'_q          eq. (13)
  X  <- BatchNorm(Z + X)  (residual), skip_l = 1x1 conv(H)
Output: ReLU(Σ skip) -> Temporal Conv over the remaining time axis -> ReLU -> 1x1 conv  (one value per node).
With T = 144 the eight layers leave 144 - 30 = 114 time positions for the Temporal Conv (paper Sec. 4.2).
A_adp = softmax(ReLU(E1 E2)) from learned node embeddings (Graph WaveNet).

Graph handling (`fusion`):
  "single"     one graph sequence A_t (DynGWN_g, K = 1) or a fixed graph repeated over t (GWN_g, eq. 18)
  "adjacency"  A_mix,t = Σ_k w_k,t A_k,t, then eq. (13)                                       (RSCGWN, eq. 11)
  "representation"  Σ_k w_k,t Σ_{q=1}^{2} (A_k,t^T)^q H_t W'_{k,q}: one graph convolution per graph,
               outputs combined with the weights (Table 5)
  weights: "learned" = gate w_t = softmax(W2 ReLU(W1 z_t + b1) + b2), z_t = [RV_BTC,t, TailScore_t]
           (eq. 10-11, 2 -> 32 -> K); "equal" = 1/K.
Edge direction: A[i, j] = i -> j, so node j receives Σ_i A[i, j] h_i, i.e. A^T H (eq. 9, 13).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ORDER = 2  # diffusion steps q


def receptive_field(blocks: int, layers: int, kernel_size: int) -> int:
    return 1 + blocks * (kernel_size - 1) * (2 ** layers - 1)


def diffuse(h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """h: (B, C, N, T), A: (B, T, N, N) with A[i, j] = i -> j  ->  (A_t^T h_t): out[.., j, t] = Σ_i A[t, i, j] h[.., i, t]."""
    return torch.einsum("bcit,btij->bcjt", h, A)


def diffuse_static(h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bcit,ij->bcjt", h, A)


class Gate(nn.Module):
    """eq. (11): w_t = softmax(W2 ReLU(W1 z_t + b1) + b2)."""

    def __init__(self, k: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, z):                       # z: (B, T, 2) -> (B, T, K)
        return torch.softmax(self.net(z), dim=-1)


class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes: int, in_dim: int, seq_len: int, n_graphs: int = 1, fusion: str = "single",
                 weighting: str = "learned", blocks: int = 2, layers: int = 4, kernel_size: int = 2,
                 residual_channels: int = 32, dilation_channels: int = 32, skip_channels: int = 256,
                 end_channels: int = 512, dropout: float = 0.3, gate_hidden: int = 32, emb_dim: int = 10):
        super().__init__()
        assert fusion in ("single", "adjacency", "representation")
        assert fusion != "single" or n_graphs == 1
        self.K, self.fusion, self.weighting = n_graphs, fusion, weighting
        self.blocks, self.layers, self.dropout = blocks, layers, dropout
        self.rf = receptive_field(blocks, layers, kernel_size)
        self.seq_len = max(seq_len, self.rf)                                # shorter inputs are left-padded
        self.start_conv = nn.Conv2d(in_dim, residual_channels, 1)
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, emb_dim))
        self.nodevec2 = nn.Parameter(torch.randn(emb_dim, num_nodes))
        self.gate = Gate(n_graphs, gate_hidden) if (n_graphs > 1 and weighting == "learned") else None
        n_graph_mlps = n_graphs if fusion == "representation" else 1
        self.filter_convs, self.gate_convs, self.skip_convs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.adp_mlps, self.graph_mlps, self.bn = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(blocks):
            d = 1
            for _ in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=d))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=d))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, 1))
                # q = 0..2 on A_adp (W_q), q = 1..2 on each graph term (W'_q)
                self.adp_mlps.append(nn.Conv2d((ORDER + 1) * dilation_channels, residual_channels, 1))
                self.graph_mlps.append(nn.ModuleList(
                    [nn.Conv2d(ORDER * dilation_channels, residual_channels, 1, bias=False)
                     for _ in range(n_graph_mlps)]))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                d *= 2
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, (1, self.seq_len - self.rf + 1))
        self.end_conv_2 = nn.Conv2d(end_channels, 1, 1)

    # ------------------------------------------------------------------ graph weights
    def weights(self, z: torch.Tensor | None, B: int, T: int, device) -> torch.Tensor:
        """(B, T, K) per-timestep graph weights."""
        if self.K == 1:
            return torch.ones(B, T, 1, device=device)
        if self.gate is None:
            return torch.full((B, T, self.K), 1.0 / self.K, device=device)
        return self.gate(z)

    def forward(self, x, graphs=None, z=None):
        """x: (B, F, N, T); graphs: (B, T, K, N, N); z: (B, T, 2) gate input. -> (B, 1, N, 1)."""
        B, _, N, T = x.shape
        w = self.weights(z, B, T, x.device)                                  # (B, T, K)
        if self.fusion in ("single", "adjacency"):
            g = (graphs * w[..., None, None]).sum(2, keepdim=True)            # A_mix: (B, T, 1, N, N)
        else:
            g = graphs                                                        # weights applied to outputs
        if T < self.seq_len:                                                 # left zero-padding
            pad = self.seq_len - T
            x = F.pad(x, (pad, 0))
            g = F.pad(g, (0, 0, 0, 0, 0, 0, pad, 0))
            w = F.pad(w, (0, 0, pad, 0))
        adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)
        x = self.start_conv(x)
        skip = 0
        for i in range(self.blocks * self.layers):
            res = x
            h = torch.tanh(self.filter_convs[i](res)) * torch.sigmoid(self.gate_convs[i](res))   # eq. (12)
            s = self.skip_convs[i](h)
            skip = s if isinstance(skip, int) else skip[..., -s.size(3):] + s
            Tl = h.size(3)
            gl = g[:, -Tl:]                                                   # graphs of the output positions
            terms = [h]
            a = h
            for _ in range(ORDER):
                a = diffuse_static(a, adp)
                terms.append(a)
            z_out = self.adp_mlps[i](torch.cat(terms, 1))                     # Σ_q (A_adp^T)^q H W_q
            for k, mlp in enumerate(self.graph_mlps[i]):                     # Σ_q (A^T)^q H W'_q
                Ak = gl[:, :, k]
                terms, a = [], h
                for _ in range(ORDER):
                    a = diffuse(a, Ak)
                    terms.append(a)
                zk = mlp(torch.cat(terms, 1))                                 # (B, C, N, Tl)
                if self.fusion == "representation":
                    zk = zk * w[:, -Tl:, k][:, None, None, :]                 # w_k,t Σ_q (A_k^T)^q H W'_k,q
                z_out = z_out + zk
            z_out = F.dropout(z_out, self.dropout, training=self.training)
            x = self.bn[i](z_out + res[..., -Tl:])
        out = F.relu(self.end_conv_1(F.relu(skip)))
        return self.end_conv_2(out)                                          # (B, 1, N, 1)
