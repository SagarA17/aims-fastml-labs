"""Pape's float32 dense VAE, deterministic encoder-only KL score, and a quantized
reconstruction-score model that IS synthesizable on the FPGA.

Why reconstruction, not KL: hls4ml cannot synthesize `Exp`, and the KL score
0.5*sum(mu^2 + exp(logvar) - 1 - logvar) contains exp(logvar). The reconstruction
score mean((decoder(mu) - x)^2) uses only Linear/ReLU/Sub/Mul/ReduceMean, so it
converts to an FPGA bit-exactly. (It also scores higher on the saved metrics.)
"""

import torch
from torch import nn

from teamtools import register_builder
from common.compress import qat_mlp
import brevitas.nn as qnn
from brevitas.quant import (
    Int8WeightPerTensorFixedPoint,
    Int8ActPerTensorFixedPoint,
    Uint8ActPerTensorFixedPoint,
    Int8BiasPerTensorFixedPointInternalScaling,
)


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
    """Deterministic KL score module (FLOAT only -- contains Exp, not FPGA-synthesizable)."""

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


# ---------------------------------------------------------------- Quantized VAE (FPGA)
class QuantizedVAEReconScore(nn.Module):
    """Quantized VAE whose forward outputs the RECONSTRUCTION ERROR (one score/event).

    Synthesizable on the FPGA: Linear / ReLU / Sub / Mul / ReduceMean only (no Exp).
    Mirrors DenseVAE's encoder + mu_head + decoder, quantized with the same
    FixedPoint quantizers as `qat_mlp` so it maps onto hls4ml ap_fixed types.
    """

    def __init__(self, d=57, bits=8, latent_dim=3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        # encoder: QuantId -> Linear(d,32) -> ReLU -> Linear(32,16) -> ReLU  (act after each Linear, like float)
        self.encoder = qat_mlp([(bits, bits), (bits, bits)], (d, 32, 16))
        self.encoder.add_module("relu_out", qnn.QuantReLU(act_quant=Uint8ActPerTensorFixedPoint, bit_width=bits))
        # mu head: Linear(16, latent)
        self.mu_head = qnn.QuantLinear(16, latent_dim, bias=True,
                                       weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=bits,
                                       bias_quant=Int8BiasPerTensorFixedPointInternalScaling, bias_bit_width=max(12, 2 * bits))
        # decoder: QuantId -> Linear(latent,16) -> ReLU -> Linear(16,32) -> ReLU -> Linear(32,d)
        self.decoder = qat_mlp([(bits, bits), (bits, bits), (bits, bits)], (latent_dim, 16, 32, d))
        # fixed 16-bit quantizer on the residual, fixes the precision of d^2 on the FPGA
        self.dq = qnn.QuantIdentity(act_quant=Int8ActPerTensorFixedPoint, bit_width=16)

    def _reconstruct(self, x):
        xq = self.encoder[0](x)                 # the quantized input the FPGA sees
        h = self.encoder[1:](xq)
        mu = self.mu_head(h)
        return self.decoder(mu), xq

    def forward(self, x):
        recon, xq = self._reconstruct(x)
        d = recon - xq
        return (d * self.dq(d)).mean(dim=-1, keepdim=True)

    def loss(self, x):
        # train against the FLOAT input (same idea as ScoreModel.loss)
        h = self.encoder(x)
        mu = self.mu_head(h)
        return (self.decoder(mu) - x).square().mean()


def make_quant_vae_recon(d=57, bits=8, latent_dim=3, seed=0):
    return QuantizedVAEReconScore(d=d, bits=bits, latent_dim=latent_dim, seed=seed)


register_builder("quant_vae_recon", make_quant_vae_recon)


def transfer_vae_weights(float_vae, quant_model):
    """Copy encoder / mu_head / decoder weights from a float DenseVAE into the quantized model.

    Note: float uses LeakyReLU, quantized uses ReLU, so this is a warm start, not bit-exact.
    Fine-tune a few epochs with `train(model, xtr, epochs=3)` afterwards for best fidelity.
    """
    with torch.no_grad():
        f_enc = [m for m in float_vae.encoder if isinstance(m, nn.Linear)]
        q_enc = [m for m in quant_model.encoder if m.__class__.__name__ == "QuantLinear"]
        for f, q in zip(f_enc, q_enc):
            q.weight.data.copy_(f.weight.data)
            q.bias.data.copy_(f.bias.data)

        quant_model.mu_head.weight.data.copy_(float_vae.mu_head.weight.data)
        quant_model.mu_head.bias.data.copy_(float_vae.mu_head.bias.data)

        f_dec = [m for m in float_vae.decoder if isinstance(m, nn.Linear)]
        q_dec = [m for m in quant_model.decoder if m.__class__.__name__ == "QuantLinear"]
        for f, q in zip(f_dec, q_dec):
            q.weight.data.copy_(f.weight.data)
            q.bias.data.copy_(f.bias.data)
    return quant_model