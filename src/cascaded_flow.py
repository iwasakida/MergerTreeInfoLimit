"""Two-Stage Cascaded Conditional Flow Matching (Stage 1: 64x64 Base + Stage 2: 64->128 Super-Res)
for photorealistic real-galaxy generation conditioned on (log M*, log SFR, log sSFR)."""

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
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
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
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        out = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class BaseUNet64(nn.Module):
    """High-capacity 64x64 Conditional U-Net (64->128->256->256) with Self-Attention at 16x16 & 8x8."""

    def __init__(self, cond_in_dim: int = 3, base_dim: int = 64):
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
            nn.Linear(cond_in_dim + 1, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.in_conv = nn.Conv2d(3, d1, 3, padding=1)

        # Down: 64 -> 32 -> 16 -> 8
        self.d1a = ResBlock(d1, d1, cond_dim)
        self.d1b = ResBlock(d1, d1, cond_dim)
        self.p1 = nn.Conv2d(d1, d1, 3, stride=2, padding=1)

        self.d2a = ResBlock(d1, d2, cond_dim)
        self.d2b = ResBlock(d2, d2, cond_dim)
        self.p2 = nn.Conv2d(d2, d2, 3, stride=2, padding=1)

        self.d3a = ResBlock(d2, d3, cond_dim)
        self.d3_attn = SelfAttention2d(d3, n_heads=4)
        self.d3b = ResBlock(d3, d3, cond_dim)
        self.p3 = nn.Conv2d(d3, d3, 3, stride=2, padding=1)

        # Bottleneck (8x8)
        self.mid1 = ResBlock(d3, d3, cond_dim)
        self.mid_attn = SelfAttention2d(d3, n_heads=4)
        self.mid2 = ResBlock(d3, d3, cond_dim)

        # Up: 8 -> 16 -> 32 -> 64
        self.u3a = ResBlock(d3 + d3, d3, cond_dim)
        self.u3_attn = SelfAttention2d(d3, n_heads=4)
        self.u3b = ResBlock(d3, d2, cond_dim)

        self.u2a = ResBlock(d2 + d2, d2, cond_dim)
        self.u2b = ResBlock(d2, d1, cond_dim)

        self.u1a = ResBlock(d1 + d1, d1, cond_dim)
        self.u1b = ResBlock(d1, d1, cond_dim)

        self.out_norm = nn.GroupNorm(8, d1)
        self.out_conv = nn.Conv2d(d1, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        c = self.time_mlp(t) + self.cond_mlp(torch.cat([cond_vec * cond_mask, cond_mask], dim=-1))
        h1 = self.d1b(self.d1a(self.in_conv(x), c), c)  # 64
        h2 = self.d2b(self.d2a(self.p1(h1), c), c)  # 32
        h3 = self.d3b(self.d3_attn(self.d3a(self.p2(h2), c)), c)  # 16
        m = self.mid2(self.mid_attn(self.mid1(self.p3(h3), c)), c)  # 8

        u3 = F.interpolate(m, scale_factor=2, mode="nearest")
        u3 = self.u3b(self.u3_attn(self.u3a(torch.cat([u3, h3], dim=1), c)), c)
        u2 = F.interpolate(u3, scale_factor=2, mode="nearest")
        u2 = self.u2b(self.u2a(torch.cat([u2, h2], dim=1), c), c)
        u1 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.u1b(self.u1a(torch.cat([u1, h1], dim=1), c), c)
        return self.out_conv(F.silu(self.out_norm(u1)))


class SuperResUNet128(nn.Module):
    """64->128 Conditional Super-Resolution U-Net (6ch input: [x_t, upsampled_x64])."""

    def __init__(self, cond_in_dim: int = 3, base_dim: int = 40):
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
            nn.Linear(cond_in_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.in_conv = nn.Conv2d(6, d1, 3, padding=1)

        # Down: 128 -> 64 -> 32 -> 16
        self.d1a = ResBlock(d1, d1, cond_dim)
        self.d1b = ResBlock(d1, d1, cond_dim)
        self.p1 = nn.Conv2d(d1, d1, 3, stride=2, padding=1)

        self.d2a = ResBlock(d1, d2, cond_dim)
        self.d2b = ResBlock(d2, d2, cond_dim)
        self.p2 = nn.Conv2d(d2, d2, 3, stride=2, padding=1)

        self.d3a = ResBlock(d2, d3, cond_dim)
        self.d3b = ResBlock(d3, d3, cond_dim)
        self.p3 = nn.Conv2d(d3, d3, 3, stride=2, padding=1)

        # Bottleneck (16x16)
        self.mid1 = ResBlock(d3, d3, cond_dim)
        self.mid_attn = SelfAttention2d(d3, n_heads=4)
        self.mid2 = ResBlock(d3, d3, cond_dim)

        # Up: 16 -> 32 -> 64 -> 128
        self.u3a = ResBlock(d3 + d3, d3, cond_dim)
        self.u3b = ResBlock(d3, d2, cond_dim)

        self.u2a = ResBlock(d2 + d2, d2, cond_dim)
        self.u2b = ResBlock(d2, d1, cond_dim)

        self.u1a = ResBlock(d1 + d1, d1, cond_dim)
        self.u1b = ResBlock(d1, d1, cond_dim)

        self.out_norm = nn.GroupNorm(8, d1)
        self.out_conv = nn.Conv2d(d1, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_t: torch.Tensor, x_lr_up: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        c = self.time_mlp(t) + self.cond_mlp(cond_vec)
        h1 = self.d1b(self.d1a(self.in_conv(torch.cat([x_t, x_lr_up], dim=1)), c), c)  # 128
        h2 = self.d2b(self.d2a(self.p1(h1), c), c)  # 64
        h3 = self.d3b(self.d3a(self.p2(h2), c), c)  # 32
        m = self.mid2(self.mid_attn(self.mid1(self.p3(h3), c)), c)  # 16

        u3 = F.interpolate(m, scale_factor=2, mode="nearest")
        u3 = self.u3b(self.u3a(torch.cat([u3, h3], dim=1), c), c)
        u2 = F.interpolate(u3, scale_factor=2, mode="nearest")
        u2 = self.u2b(self.u2a(torch.cat([u2, h2], dim=1), c), c)
        u1 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.u1b(self.u1a(torch.cat([u1, h1], dim=1), c), c)
        return self.out_conv(F.silu(self.out_norm(u1)))


class BaseFlow64(nn.Module):
    def __init__(self, unet: BaseUNet64):
        super().__init__()
        self.unet = unet

    def training_loss(self, x0: torch.Tensor, cond_vec: torch.Tensor, p_uncond: float = 0.12) -> torch.Tensor:
        b = x0.shape[0]
        device = x0.device
        t = torch.sigmoid(torch.randn((b,), device=device) * 0.8)
        eps = torch.randn_like(x0)
        tv = t.view(b, 1, 1, 1)
        xt = (1.0 - tv) * x0 + tv * eps
        cond_mask = (torch.rand((b, 1), device=device) >= p_uncond).float()
        v_pred = self.unet(xt, t, cond_vec, cond_mask)
        return F.mse_loss(v_pred, eps - x0)

    @torch.no_grad()
    def sample(self, cond_vec: torch.Tensor, n_steps: int = 50, cfg_scale: float = 2.0, seed: int | None = None) -> torch.Tensor:
        self.eval()
        device = cond_vec.device
        b = cond_vec.shape[0]
        if seed is not None:
            g = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn((b, 3, 64, 64), device=device, generator=g)
        else:
            x = torch.randn((b, 3, 64, 64), device=device)
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
        ones = torch.ones((b, 1), device=device)
        zeros = torch.zeros((b, 1), device=device)

        def vel(xin, tv):
            tb = torch.full((b,), tv, device=device, dtype=torch.float32)
            vc = self.unet(xin, tb, cond_vec, ones)
            if cfg_scale != 1.0:
                vu = self.unet(xin, tb, cond_vec, zeros)
                return vu + cfg_scale * (vc - vu)
            return vc

        for i in range(n_steps):
            t0, t1 = float(ts[i].item()), float(ts[i + 1].item())
            dt = t1 - t0
            v1 = vel(x, t0)
            if i < n_steps - 1:
                v2 = vel(x + dt * v1, t1)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return x.clamp(-1.0, 1.0)


class SuperResFlow128(nn.Module):
    def __init__(self, unet: SuperResUNet128):
        super().__init__()
        self.unet = unet

    def training_loss(self, x_hr: torch.Tensor, x_lr: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        b = x_hr.shape[0]
        device = x_hr.device
        # Conditioning noise augmentation on x_lr for robustness to Stage-1 generations
        noise_lvl = torch.rand((b, 1, 1, 1), device=device) * 0.03
        x_lr_aug = (x_lr + noise_lvl * torch.randn_like(x_lr)).clamp(-1.0, 1.0)
        x_lr_up = F.interpolate(x_lr_aug, size=(128, 128), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)

        t = torch.sigmoid(torch.randn((b,), device=device) * 0.8)
        eps = torch.randn_like(x_hr)
        tv = t.view(b, 1, 1, 1)
        xt = (1.0 - tv) * x_hr + tv * eps
        v_pred = self.unet(xt, x_lr_up, t, cond_vec)
        flow_loss = F.mse_loss(v_pred, eps - x_hr)

        # High-frequency spatial gradient loss on implied x0_pred = xt - t * v_pred
        # Directly preserves sharp spiral arms, dust lanes, and HII knots instead of blurring!
        x0_pred = (xt - tv * v_pred).clamp(-1.0, 1.0)
        dx_pred = x0_pred[:, :, :, 1:] - x0_pred[:, :, :, :-1]
        dy_pred = x0_pred[:, :, 1:, :] - x0_pred[:, :, :-1, :]
        dx_true = x_hr[:, :, :, 1:] - x_hr[:, :, :, :-1]
        dy_true = x_hr[:, :, 1:, :] - x_hr[:, :, :-1, :]
        # Weight gradient loss stronger at low/mid noise (1 - t)
        w_grad = (1.0 - tv).detach()
        grad_loss = (
            (w_grad * (dx_pred - dx_true).abs()).mean()
            + (w_grad * (dy_pred - dy_true).abs()).mean()
        )
        return flow_loss + 0.25 * grad_loss

    @torch.no_grad()
    def sample(self, x_lr: torch.Tensor, cond_vec: torch.Tensor, n_steps: int = 35, seed: int | None = None) -> torch.Tensor:
        self.eval()
        device = cond_vec.device
        b = cond_vec.shape[0]
        x_lr_up = F.interpolate(x_lr, size=(128, 128), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        if seed is not None:
            g = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn((b, 3, 128, 128), device=device, generator=g)
        else:
            x = torch.randn((b, 3, 128, 128), device=device)
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)

        for i in range(n_steps):
            t0, t1 = float(ts[i].item()), float(ts[i + 1].item())
            dt = t1 - t0
            tb0 = torch.full((b,), t0, device=device, dtype=torch.float32)
            v1 = self.unet(x, x_lr_up, tb0, cond_vec)
            if i < n_steps - 1:
                tb1 = torch.full((b,), t1, device=device, dtype=torch.float32)
                v2 = self.unet(x + dt * v1, x_lr_up, tb1, cond_vec)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1
        return ((x.clamp(-1.0, 1.0) + 1.0) * 0.5)
