"""BambooSR inference for the 169-to-1261 PandaX-4T benchmark."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class BambooSR(nn.Module):
    """Load the trained network with load_model(). All coordinates are in mm."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(170, 128), nn.ReLU(), nn.Linear(128, 32))
        self.decoder = nn.Sequential(
            nn.Linear(160, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1),
        )
        self.feature_head = nn.Linear(32, 6)
        self.adapter = nn.Sequential(nn.Linear(38, 32), nn.SiLU(), nn.Linear(32, 128))
        self.register_buffer("fourier", torch.zeros(2, 64))
        self.register_buffer("centers", torch.zeros(169, 2))
        self.register_buffer("valid", torch.zeros(169, dtype=torch.bool))
        self.register_buffer("boundary", torch.zeros(24, 2))
        self.register_buffer("query_mm", torch.zeros(1261, 128, 2))
        self.register_buffer("weights", torch.zeros(1261, 128))

    def encode(self, pe):
        pe = pe * self.valid
        total = pe.sum(-1, keepdim=True)
        condition = torch.cat((pe / total.clamp_min(1e-8), torch.log1p(total) / 10), -1)
        return self.encoder(condition), total

    def optical_context(self, pe, latent):
        observed = pe*self.valid
        fractions = observed/observed.sum(-1, keepdim=True).clamp_min(1e-8)
        p = self.feature_head(latent)
        # The learned offset shifts the charge centroid.
        source = fractions@self.centers+120*p[:, :2].tanh()
        return dict(source=source, height=10+100*F.softplus(p[:, 2:3]),
                    mix=10+100*F.softplus(p[:, 3:4]),
                    spread=10+100*F.softplus(p[:, 4:5]),
                    diffuse=p[:, 5:6].sigmoid())

    def physics_features(self, ctx, query):
        scale = 650.0
        delta = query[None]-ctx['source'][:, None]
        d2 = delta.square().sum(-1)
        height = ctx['height']
        direct = height/(2*math.pi*(d2+height.square()).pow(1.5))
        distance = (self.boundary[None]-ctx['source'][:, None]).square().sum(-1)
        mixing = torch.softmax(-distance/(2*ctx['mix'].square()), -1)
        bd2 = (query[:, None]-self.boundary[None]).square().sum(-1)
        variance = ctx['spread'].square()
        kernels = torch.exp(-bd2[None]/(2*variance[:, :, None]))/(2*math.pi*variance[:, :, None])
        local = (kernels*mixing[:, None]).sum(-1)
        reflected = (1-ctx['diffuse'])*local+ctx['diffuse']/(math.pi*592.5**2)
        direct_log = torch.log1p(direct*scale**2)
        reflect_log = torch.log1p(reflected*scale**2)
        query_gap = (592.5-query.norm(dim=-1))/scale
        source_gap = (592.5-ctx['source'].norm(dim=-1))/scale
        return torch.cat((delta/scale, direct_log[..., None], reflect_log[..., None],
            query_gap[None, :, None].expand(len(delta), -1, -1),
            source_gap[:, None, None].expand(-1, len(query), -1)), -1)

    def density(self, latent, query_mm, context):
        phase = 2*math.pi*(query_mm/650.0)@self.fourier
        coords = torch.cat((phase.sin(), phase.cos()), -1)
        coords = coords[None].expand(len(latent), -1, -1)
        z = latent[:, None].expand(-1, len(query_mm), -1)
        hidden = self.decoder[0](torch.cat((coords, z), -1))
        extra = self.physics_features(context, query_mm)
        hidden = hidden + self.adapter(torch.cat((z, extra), -1))
        return F.softplus(self.decoder[1:](hidden)).squeeze(-1)

    @torch.inference_mode()
    def forward(self, pe, channel_chunk=64):
        """Convert [batch, 169] channel charges into [batch, 1261] counts."""
        pe = torch.as_tensor(pe, dtype=self.centers.dtype, device=self.centers.device)
        if pe.ndim != 2 or pe.shape[1] != 169 or not len(pe):
            raise ValueError("Expected a nonempty [batch, 169] array in benchmark order")
        if not torch.isfinite(pe).all() or (pe < 0).any():
            raise ValueError("Expected finite nonnegative channel charges")
        if not isinstance(channel_chunk, int) or channel_chunk < 1:
            raise ValueError("channel_chunk must be a positive integer")
        latent, total = self.encode(pe)
        context = self.optical_context(pe, latent)
        chunks = []
        for start in range(0, len(self.weights), channel_chunk):
            idx = slice(start, start + channel_chunk)
            density = self.density(latent, self.query_mm[idx].reshape(-1, 2), context)
            w = self.weights[idx]
            chunks.append((density.reshape(len(pe), *w.shape) * w).sum(-1) * total)
        return torch.cat(chunks, dim=1)


def load_model(path=None, device="cpu"):
    """Load pretrained weights and the default integration geometry."""
    if path is None:
        path = Path(__file__).with_name("bamboosr.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = BambooSR()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
