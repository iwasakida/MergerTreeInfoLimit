"""High-Capacity 256x256 Latent Conditional Flow Matching (on 32x32x4 SD-VAE latents)
conditioned on (log M*, log SFR, log sSFR, axis_ratio b/a)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VAE_SCALE = 0.18215


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = (1.0 + gamma[:, :, None, None]) * self.norm2(h) + beta[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, ch: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.n_heads, c // self.n_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        out = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class LatentUNet32(nn.Module):
    """High-capacity 32x32x4 Latent U-Net (128->256->512) with Self-Attention at 16x16 & 8x8."""

    def __init__(self, latent_ch: int = 4, cond_in_dim: int = 4, base_dim: int = 128):
        super().__init__()
        d1, d2, d3 = base_dim, base_dim * 2, base_dim * 4  # 128, 256, 512
        cond_dim = base_dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim + 1, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.in_conv = nn.Conv2d(latent_ch, d1, 3, padding=1)

        # Down: 32 -> 16 -> 8
        self.d1a = ResBlock(d1, d1, cond_dim)
        self.d1b = ResBlock(d1, d1, cond_dim)
        self.p1 = nn.Conv2d(d1, d1, 3, stride=2, padding=1)

        self.d2a = ResBlock(d1, d2, cond_dim)
        self.d2_attn = SelfAttention2d(d2, n_heads=8)
        self.d2b = ResBlock(d2, d2, cond_dim)
        self.p2 = nn.Conv2d(d2, d2, 3, stride=2, padding=1)

        # Bottleneck (8x8)
        self.mid1 = ResBlock(d2, d3, cond_dim)
        self.mid_attn1 = SelfAttention2d(d3, n_heads=8)
        self.mid2 = ResBlock(d3, d3, cond_dim)
        self.mid_attn2 = SelfAttention2d(d3, n_heads=8)
        self.mid3 = ResBlock(d3, d2, cond_dim)

        # Up: 8 -> 16 -> 32
        self.u2a = ResBlock(d2 + d2, d2, cond_dim)
        self.u2_attn = SelfAttention2d(d2, n_heads=8)
        self.u2b = ResBlock(d2, d1, cond_dim)

        self.u1a = ResBlock(d1 + d1, d1, cond_dim)
        self.u1b = ResBlock(d1, d1, cond_dim)

        self.out_norm = nn.GroupNorm(32, d1)
        self.out_conv = nn.Conv2d(d1, latent_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        c = self.time_mlp(t) + self.cond_mlp(torch.cat([cond_vec * cond_mask, cond_mask], dim=-1))

        h1 = self.d1b(self.d1a(self.in_conv(z), c), c)  # 32x32, 128
        h2 = self.d2b(self.d2_attn(self.d2a(self.p1(h1), c)), c)  # 16x16, 256

        m = self.mid1(self.p2(h2), c)  # 8x8, 512
        m = self.mid_attn2(self.mid2(self.mid_attn1(m), c))
        m = self.mid3(m, c)  # 8x8, 256

        u2 = F.interpolate(m, scale_factor=2, mode="nearest")
        u2 = self.u2b(self.u2_attn(self.u2a(torch.cat([u2, h2], dim=1), c)), c)  # 16x16, 128

        u1 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.u1b(self.u1a(torch.cat([u1, h1], dim=1), c), c)  # 32x32, 128

        return self.out_conv(F.silu(self.out_norm(u1)))


class LatentFlowMatching256(nn.Module):
    """Conditional Rectified Flow in 32x32x4 SD-VAE latent space -> 256x256 RGB galaxies."""

    def __init__(self, unet: LatentUNet32):
        super().__init__()
        self.unet = unet

    def training_loss(self, z0: torch.Tensor, cond_vec: torch.Tensor, p_uncond: float = 0.12) -> torch.Tensor:
        b = z0.shape[0]
        device = z0.device
        t = torch.sigmoid(torch.randn((b,), device=device) * 0.8)
        eps = torch.randn_like(z0)
        tv = t.view(b, 1, 1, 1)
        zt = (1.0 - tv) * z0 + tv * eps
        cond_mask = (torch.rand((b, 1), device=device) >= p_uncond).float()
        v_pred = self.unet(zt, t, cond_vec, cond_mask)
        return F.mse_loss(v_pred, eps - z0)

    @torch.no_grad()
    def sample_latents(
        self,
        cond_vec: torch.Tensor,
        n_steps: int = 50,
        cfg_scale: float = 2.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        device = cond_vec.device
        b = cond_vec.shape[0]
        if seed is not None:
            g = torch.Generator(device=device).manual_seed(seed)
            z = torch.randn((b, 4, 32, 32), device=device, generator=g)
        else:
            z = torch.randn((b, 4, 32, 32), device=device)
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
        ones = torch.ones((b, 1), device=device)
        zeros = torch.zeros((b, 1), device=device)

        def vel(zin, tv):
            tb = torch.full((b,), tv, device=device, dtype=torch.float32)
            vc = self.unet(zin, tb, cond_vec, ones)
            if cfg_scale != 1.0:
                vu = self.unet(zin, tb, cond_vec, zeros)
                return vu + cfg_scale * (vc - vu)
            return vc

        for i in range(n_steps):
            t0, t1 = float(ts[i].item()), float(ts[i + 1].item())
            dt = t1 - t0
            v1 = vel(z, t0)
            if i < n_steps - 1:
                v2 = vel(z + dt * v1, t1)
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z + dt * v1
        return z
