"""Conditional 2D U-Net Diffusion Model (DDPM/DDIM + CFG) for Real Galaxy Images conditioned on (M*, SFR)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = (1.0 + gamma[:, :, None, None]) * self.norm2(h) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, ch: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.n_heads, c // self.n_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, d, HW)
        q = q.transpose(-2, -1)  # (B, heads, HW, d)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)  # (B, heads, HW, d)
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class ConditionalGalaxyUNet(nn.Module):
    """64x64 Conditional U-Net conditioned on (log M*, log SFR, log sSFR) + timestep."""

    def __init__(self, cond_in_dim: int = 3, base_dim: int = 48):
        super().__init__()
        d1, d2, d3 = base_dim, base_dim * 2, base_dim * 4
        cond_dim = base_dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim + 1, cond_dim),  # +1 for is_cond flag (CFG)
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.in_conv = nn.Conv2d(3, d1, 3, padding=1)

        # Down: 64 -> 32 -> 16 -> 8
        self.down1_a = ResBlock(d1, d1, cond_dim)
        self.down1_b = ResBlock(d1, d1, cond_dim)
        self.pool1 = nn.Conv2d(d1, d1, 3, stride=2, padding=1)

        self.down2_a = ResBlock(d1, d2, cond_dim)
        self.down2_b = ResBlock(d2, d2, cond_dim)
        self.pool2 = nn.Conv2d(d2, d2, 3, stride=2, padding=1)

        self.down3_a = ResBlock(d2, d3, cond_dim)
        self.down3_attn = SelfAttention2d(d3)
        self.down3_b = ResBlock(d3, d3, cond_dim)
        self.pool3 = nn.Conv2d(d3, d3, 3, stride=2, padding=1)

        # Bottleneck (8x8)
        self.mid1 = ResBlock(d3, d3, cond_dim)
        self.mid_attn = SelfAttention2d(d3)
        self.mid2 = ResBlock(d3, d3, cond_dim)

        # Up: 8 -> 16 -> 32 -> 64
        self.up3_a = ResBlock(d3 + d3, d3, cond_dim)
        self.up3_attn = SelfAttention2d(d3)
        self.up3_b = ResBlock(d3, d2, cond_dim)

        self.up2_a = ResBlock(d2 + d2, d2, cond_dim)
        self.up2_b = ResBlock(d2, d1, cond_dim)

        self.up1_a = ResBlock(d1 + d1, d1, cond_dim)
        self.up1_b = ResBlock(d1, d1, cond_dim)

        self.out_norm = nn.GroupNorm(8, d1)
        self.out_conv = nn.Conv2d(d1, 3, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond_vec: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        # cond_mask: (B, 1) float, 1.0 = conditioned, 0.0 = unconditional (CFG)
        c_in = torch.cat([cond_vec * cond_mask, cond_mask], dim=-1)
        c = self.time_mlp(t) + self.cond_mlp(c_in)

        h0 = self.in_conv(x)
        h1 = self.down1_b(self.down1_a(h0, c), c)  # 64
        h2 = self.down2_b(self.down2_a(self.pool1(h1), c), c)  # 32
        h3 = self.down3_b(self.down3_attn(self.down3_a(self.pool2(h2), c)), c)  # 16

        m = self.mid2(self.mid_attn(self.mid1(self.pool3(h3), c)), c)  # 8

        u3 = F.interpolate(m, scale_factor=2, mode="nearest")
        u3 = self.up3_b(self.up3_attn(self.up3_a(torch.cat([u3, h3], dim=1), c)), c)  # 16

        u2 = F.interpolate(u3, scale_factor=2, mode="nearest")
        u2 = self.up2_b(self.up2_a(torch.cat([u2, h2], dim=1), c), c)  # 32

        u1 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.up1_b(self.up1_a(torch.cat([u1, h1], dim=1), c), c)  # 64

        return self.out_conv(F.silu(self.out_norm(u1)))


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999).float()


class ConditionalGalaxyDiffusion(nn.Module):
    """DDPM training + fast DDIM Classifier-Free Guidance sampling."""

    def __init__(self, unet: ConditionalGalaxyUNet, timesteps: int = 400):
        super().__init__()
        self.unet = unet
        self.timesteps = timesteps
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def training_loss(
        self,
        x0: torch.Tensor,
        cond_vec: torch.Tensor,
        p_uncond: float = 0.12,
    ) -> torch.Tensor:
        b = x0.shape[0]
        device = x0.device
        t = torch.randint(0, self.timesteps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)

        a_t = self.sqrt_alphas_cumprod[t].view(b, 1, 1, 1)
        s_t = self.sqrt_one_minus_alphas_cumprod[t].view(b, 1, 1, 1)
        xt = a_t * x0 + s_t * noise

        cond_mask = (torch.rand((b, 1), device=device) >= p_uncond).float()
        pred_noise = self.unet(xt, t, cond_vec, cond_mask)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample_ddim(
        self,
        cond_vec: torch.Tensor,
        n_steps: int = 50,
        cfg_scale: float = 2.5,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Sample RGB galaxy images in [0, 1] of shape (B, 3, 64, 64)."""
        self.eval()
        device = cond_vec.device
        b = cond_vec.shape[0]
        if seed is not None:
            g = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn((b, 3, 64, 64), device=device, generator=g)
        else:
            x = torch.randn((b, 3, 64, 64), device=device)

        times = torch.linspace(self.timesteps - 1, 0, n_steps + 1, device=device).long()
        ones = torch.ones((b, 1), device=device)
        zeros = torch.zeros((b, 1), device=device)

        for i in range(n_steps):
            t_cur = times[i]
            t_next = times[i + 1]
            t_batch = torch.full((b,), int(t_cur.item()), device=device, dtype=torch.long)

            eps_c = self.unet(x, t_batch, cond_vec, ones)
            if cfg_scale != 1.0:
                eps_u = self.unet(x, t_batch, cond_vec, zeros)
                eps = eps_u + cfg_scale * (eps_c - eps_u)
            else:
                eps = eps_c

            ab_cur = self.alphas_cumprod[t_cur]
            ab_next = self.alphas_cumprod[t_next] if i < n_steps - 1 else torch.tensor(1.0, device=device)

            x0_pred = (x - torch.sqrt(1.0 - ab_cur) * eps) / torch.sqrt(ab_cur).clamp(min=1e-5)
            x0_pred = x0_pred.clamp(-1.0, 1.0)
            x = torch.sqrt(ab_next) * x0_pred + torch.sqrt(1.0 - ab_next) * eps

        return ((x.clamp(-1.0, 1.0) + 1.0) * 0.5)
