"""Single-asset LSTM baseline (paper eq. 17): each coin sees only its own [r, RV] sequence. hidden 16, 2 layers;
the last hidden state goes to a linear output layer. BTC is evaluated (as in the paper); the other coins
get their own LSTM (separate weights) so that the appendix can report them."""
import torch
import torch.nn as nn


class PerCoinLSTM(nn.Module):
    def __init__(self, num_nodes: int, in_dim: int = 2, hidden: int = 16, layers: int = 2):
        super().__init__()
        self.lstms = nn.ModuleList([nn.LSTM(in_dim, hidden, layers, batch_first=True) for _ in range(num_nodes)])
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(num_nodes)])

    def forward(self, x, graphs=None, z=None):
        # x: (B, in_dim, N, T) -> (B, 1, N, 1), same layout as Dyn-GWN
        outs = []
        for c, (lstm, head) in enumerate(zip(self.lstms, self.heads)):
            h, _ = lstm(x[:, :, c, :].transpose(1, 2))       # (B, T, hidden)
            outs.append(head(h[:, -1]))                        # (B, 1)
        return torch.stack(outs, dim=2).unsqueeze(-1)          # (B, 1, N, 1)
