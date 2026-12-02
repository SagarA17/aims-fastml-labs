"""Pape's float32 dense VAE and deterministic encoder-only KL score."""

import torch
from torch import nn

from teamtools import register_builder


class DenseVAE(nn.Module):
    def __init__(self, d=57):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, 32), nn.LeakyReLU(),
            nn.Linear(32, 16), nn.LeakyReLU(),
        )
        self.mu_head = nn.Linear(16, 3)
        self.logvar_head = nn.Linear(16, 3)
        self.decoder = nn.Sequential(
            nn.Linear(3, 16), nn.LeakyReLU(),
            nn.Linear(16, 32), nn.LeakyReLU(),
            nn.Linear(32, d),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu_head(h), self.logvar_head(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decoder(z), mu, logvar

    @staticmethod
    def kl_per_event(mu, logvar):
        return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(dim=-1)

    def score_kl(self, x):
        return self.kl_per_event(*self.encode(x))

    def score_reconstruction(self, x):
        mu, _ = self.encode(x)
        return (self.decoder(mu) - x).square().mean(dim=-1)


class LatentKLScore(nn.Module):
    """Deterministic score module; only encoder and latent heads are retained."""

    def __init__(self, vae):
        super().__init__()
        self.encoder = vae.encoder
        self.mu_head = vae.mu_head
        self.logvar_head = vae.logvar_head

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu_head(h), self.logvar_head(h)
        return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(dim=-1, keepdim=True)


register_builder("pape_dense_vae", DenseVAE)
