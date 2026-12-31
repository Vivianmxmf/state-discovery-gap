"""Causal TCN distillation for the RF-63 comparison."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class CausalTCN(nn.Module):
    def __init__(self, obs_dim, state_dim):
        super().__init__()
        layers = []
        channels = obs_dim
        for dilation in (1, 2, 4, 8, 16):
            layers.append(nn.ConstantPad1d((2 * dilation, 0), 0))
            layers.append(nn.Conv1d(channels, 64, kernel_size=3, dilation=dilation))
            layers.append(nn.GELU())
            channels = 64
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(64, state_dim)

    def forward(self, obs):
        """Predict state t+1 from observations through t."""
        features = self.layers(obs.transpose(1, 2)).transpose(1, 2)
        return torch.tanh(self.head(features))

    def states(self, obs):
        """Align predictions with the stored table, starting at zero."""
        return F.pad(self(obs)[:, :-1], (0, 0, 1, 0))


def _loaders(obs, stored, batch_size):
    windows = obs[:, :-1].unfold(1, 64, 4).transpose(2, 3)
    endpoints = TensorDataset(windows.flatten(0, 1), stored[:, 64::4].flatten(0, 1))
    prefixes = TensorDataset(obs[:, :64], stored[:, 1:65])
    return [
        DataLoader(data, batch_size, shuffle=True, drop_last=len(data) >= batch_size)
        for data in (endpoints, prefixes)
    ]


def fit_student(obs, stored, *, epochs=200, finetune_epochs=50, batch_size=4096, device=None):
    """Fit on aligned training items of shape (items, time, features)."""
    if obs.ndim != 3 or stored.ndim != 3 or obs.shape[:2] != stored.shape[:2]:
        raise ValueError("Expected observations and states with matching item and time axes")
    if not len(obs) or obs.size(1) < 65:
        raise ValueError("Training requires at least one item with 65 time steps")
    if min(epochs, finetune_epochs) < 0 or batch_size < 1:
        raise ValueError("Epoch counts must be nonnegative and batch size positive")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CausalTCN(obs.size(2), stored.size(2)).to(device)
    decoder = nn.Linear(stored.size(2), obs.size(2)).to(device)
    loaders = _loaders(obs.detach(), stored.detach(), batch_size)

    for n_epochs, lr, reconstruct in ((epochs, 1e-3, False), (finetune_epochs, 1e-4, True)):
        params = list(model.parameters())
        if reconstruct:
            params.extend(decoder.parameters())
        optimizer = torch.optim.Adam(params, lr=lr)
        for _ in range(n_epochs):
            for loader in loaders:
                for x, target in loader:
                    x, target = x.to(device), target.to(device)
                    optimizer.zero_grad()
                    pred = model(x)
                    if target.ndim == 2:
                        pred, x = pred[:, -1], x[:, -1]
                    loss = F.mse_loss(pred, target)
                    if reconstruct:
                        loss = loss + F.mse_loss(decoder(pred), x)
                    loss.backward()
                    optimizer.step()
    return model.eval()
