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


class EncoderKLScore(nn.Module):
    """Reloadable encoder-only inference graph for a selected KL trigger."""

    def __init__(self, d=57):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, 32), nn.LeakyReLU(),
            nn.Linear(32, 16), nn.LeakyReLU(),
        )
        self.mu_head = nn.Linear(16, 3)
        self.logvar_head = nn.Linear(16, 3)

    @classmethod
    def from_vae(cls, vae):
        result = cls(d=vae.encoder[0].in_features)
        result.encoder.load_state_dict(vae.encoder.state_dict())
        result.mu_head.load_state_dict(vae.mu_head.state_dict())
        result.logvar_head.load_state_dict(vae.logvar_head.state_dict())
        return result.eval()

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu_head(h), self.logvar_head(h)
        return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(dim=-1, keepdim=True)


class WeightedDenseVAE(DenseVAE):
    """VAE trained with the team's variance weights; old DenseVAE checkpoints stay valid."""

    def __init__(self, d=57, beta=1e-3):
        super().__init__(d=d)
        self.beta = float(beta)
        self.register_buffer("score_weights", torch.ones(d, dtype=torch.float32))

    def set_score_weights(self, weights):
        weights = torch.as_tensor(weights, dtype=torch.float32)
        if weights.shape != self.score_weights.shape or not torch.isfinite(weights).all():
            raise ValueError("expected one finite reconstruction weight per input feature")
        self.score_weights.copy_(weights)
        return self

    def loss_components(self, x, epsilon=None):
        mu, logvar = self.encode(x)
        if epsilon is None:
            epsilon = torch.randn_like(mu)
        z = mu + torch.exp(0.5 * logvar) * epsilon
        reconstruction = ((self.decoder(z) - x).square() * self.score_weights).mean(dim=-1)
        kl = self.kl_per_event(mu, logvar)
        return (reconstruction + self.beta * kl).mean(), reconstruction.mean(), kl.mean()

    def loss(self, x):
        return self.loss_components(x)[0]

    def score_reconstruction(self, x):
        mu, _ = self.encode(x)
        return ((self.decoder(mu) - x).square() * self.score_weights).mean(dim=-1)


class WeightedReconstructionScore(nn.Module):
    """Part 4 inference graph: deterministic, one weighted score per event."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        return self.vae.score_reconstruction(x).unsqueeze(-1)


class WeightedScoreVAE(nn.Module):
    """Saved Part 4 model: training uses the VAE; forward emits its score."""

    def __init__(self, d=57, beta=1e-3):
        super().__init__()
        self.vae = WeightedDenseVAE(d=d, beta=beta)

    def set_score_weights(self, weights):
        self.vae.set_score_weights(weights)
        return self

    def loss_components(self, x, epsilon=None):
        return self.vae.loss_components(x, epsilon=epsilon)

    def loss(self, x):
        return self.vae.loss(x)

    def score_kl(self, x):
        return self.vae.score_kl(x)

    def forward(self, x):
        return self.vae.score_reconstruction(x).unsqueeze(-1)


register_builder("pape_dense_vae", DenseVAE)
register_builder("pape_dense_vae_weighted", WeightedDenseVAE)
register_builder("pape_weighted_score_vae", WeightedScoreVAE)
register_builder("pape_encoder_kl_score", EncoderKLScore)
