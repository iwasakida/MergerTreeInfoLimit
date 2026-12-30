"""Zero-VAE 256x256 Pixel-Space Conditional Flow Matching (Simple Diffusion / PixelFlow architecture).
Uses lossless 4x4 PixelUnshuffle ((3,256,256) <-> (48,64,64)), SD3/Simple-Diffusion shifted
timestep schedule (shift=3.0), multi-scale pixel gradient loss, and 5D physical conditioning
[log M*, log SFR, log sSFR, b/a, concentration R90/R50]."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.latent_flow_256 import ResBlock, SelfAttention2d, SinusoidalPosEmb


class PixelFlowUNet256(nn.Module):
    """Zero-VAE 256x256 Pixel-Space Flow U-Net via lossless 4x4 PixelUnshuffle (64x64x48)."""

    def __init__(self, cond_in_dim: int = 5, base_dim: int = 96):
        super().__init__()
        d1, d2, d3, d4 = base_dim, base_dim * 2, base_dim * 3, base_dim * 4  # 96, 192, 288, 384
        cd = base_dim * 4

        self.unshuffle = nn.PixelUnshuffle(4)  # (B, 3, 256, 256) -> (B, 48, 64, 64)
        self.shuffle = nn.PixelShuffle(4)      # (B, 48, 64, 64)  -> (B, 3, 256, 256)

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_dim),
            nn.Linear(base_dim, cd),
            nn.SiLU(),
            nn.Linear(cd, cd),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim + 1, cd),
            nn.SiLU(),
            nn.Linear(cd, cd),
            nn.SiLU(),
            nn.Linear(cd, cd),
        )

        self.in_conv = nn.Conv2d(48, d1, 3, padding=1)

        # Down: 64 -> 32 -> 16 -> 8
        self.d1a = ResBlock(d1, d1, cd)
        self.d1b = ResBlock(d1, d1, cd)
        self.p1 = nn.Conv2d(d1, d1, 3, stride=2, padding=1)

        self.d2a = ResBlock(d1, d2, cd)
        self.d2b = ResBlock(d2, d2, cd)
        self.p2 = nn.Conv2d(d2, d2, 3, stride=2, padding=1)

        self.d3a = ResBlock(d2, d3, cd)
        self.d3_attn = SelfAttention2d(d3, n_heads=8)
        self.d3b = ResBlock(d3, d3, cd)
        self.p3 = nn.Conv2d(d3, d3, 3, stride=2, padding=1)

        # Bottleneck (8x8)
        self.mid1 = ResBlock(d3, d4, cd)
        self.mid_attn1 = SelfAttention2d(d4, n_heads=8)
        self.mid2 = ResBlock(d4, d4, cd)
        self.mid_attn2 = SelfAttention2d(d4, n_heads=8)
        self.mid3 = ResBlock(d4, d3, cd)

        # Up: 8 -> 16 -> 32 -> 64
        self.u3a = ResBlock(d3 + d3, d3, cd)
        self.u3_attn = SelfAttention2d(d3, n_heads=8)
        self.u3b = ResBlock(d3, d2, cd)

        self.u2a = ResBlock(d2 + d2, d2, cd)
        self.u2b = ResBlock(d2, d1, cd)

        self.u1a = ResBlock(d1 + d1, d1, cd)
        self.u1b = ResBlock(d1, d1, cd)

        self.out_norm = nn.GroupNorm(32, d1)
        self.out_conv = nn.Conv2d(d1, 48, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(t) + self.cond_mlp(torch.cat([cond_vec * cond_mask, cond_mask], dim=-1))

        h1 = self.d1b(self.d1a(self.in_conv(self.unshuffle(x)), emb), emb)  # 64x64
        h2 = self.d2b(self.d2a(self.p1(h1), emb), emb)                       # 32x32
        h3 = self.d3b(self.d3_attn(self.d3a(self.p2(h2), emb)), emb)         # 16x16

        m = self.mid1(self.p3(h3), emb)                                      # 8x8
        m = self.mid_attn2(self.mid2(self.mid_attn1(m), emb))
        m = self.mid3(m, emb)

        u3 = F.interpolate(m, scale_factor=2, mode="nearest")
        u3 = self.u3b(self.u3_attn(self.u3a(torch.cat([u3, h3], dim=1), emb)), emb)  # 16x16

        u2 = F.interpolate(u3, scale_factor=2, mode="nearest")
        u2 = self.u2b(self.u2a(torch.cat([u2, h2], dim=1), emb), emb)                # 32x32

        u1 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.u1b(self.u1a(torch.cat([u1, h1], dim=1), emb), emb)                # 64x64

        return self.shuffle(self.out_conv(F.silu(self.out_norm(u1))))


class ZeroVAEPixelFlow256(nn.Module):
    """Zero-VAE 256x256 Pixel-Space Conditional Flow Matching with shifted schedule + Sobel edge loss."""

    def __init__(self, unet: PixelFlowUNet256, time_shift: float = 3.0):
        super().__init__()
        self.unet = unet
        self.time_shift = time_shift

    def shift_t(self, u: torch.Tensor) -> torch.Tensor:
        s = self.time_shift
        return (s * u) / (1.0 + (s - 1.0) * u)

    def training_loss(self, x0: torch.Tensor, cond_vec: torch.Tensor, p_uncond: float = 0.12) -> torch.Tensor:
        b = x0.shape[0]
        device = x0.device
        # Shifted logit-normal timestep schedule (Simple Diffusion / SD3 for high-res pixel space)
        u = torch.sigmoid(torch.randn((b,), device=device) * 0.9)
        t = self.shift_t(u)
        eps = torch.randn_like(x0)
        tv = t.view(b, 1, 1, 1)
        xt = (1.0 - tv) * x0 + tv * eps
        cond_mask = (torch.rand((b, 1), device=device) >= p_uncond).float()

        v_pred = self.unet(xt, t, cond_vec, cond_mask)
        v_target = eps - x0
        loss_vel = F.mse_loss(v_pred, v_target)

        # Direct pixel-space spatial-gradient (edge/arm sharpness) loss on predicted clean image x0_hat!
        x0_hat = xt - tv * v_pred
        w = ((1.0 - t) ** 2).view(b, 1, 1, 1)
        gx_hat = x0_hat[:, :, :, 1:] - x0_hat[:, :, :, :-1]
        gx_gt = x0[:, :, :, 1:] - x0[:, :, :, :-1]
        gy_hat = x0_hat[:, :, 1:, :] - x0_hat[:, :, :-1, :]
        gy_gt = x0[:, :, 1:, :] - x0[:, :, :-1, :]
        loss_grad = (w * (gx_hat - gx_gt).abs()).mean() + (w * (gy_hat - gy_gt).abs()).mean()
        return loss_vel + 0.18 * loss_grad

    @torch.no_grad()
    def sample(
        self,
        cond_vec: torch.Tensor,
        n_steps: int = 60,
        cfg_scale: float = 2.4,
        seed: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        device = cond_vec.device
        b = cond_vec.shape[0]
        if seed is not None:
            g = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn((b, 3, 256, 256), device=device, generator=g)
        else:
            x = torch.randn((b, 3, 256, 256), device=device)

        u_grid = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
        ts = self.shift_t(u_grid)
        ones = torch.ones((b, 1), device=device)
        zeros = torch.zeros((b, 1), device=device)

        def vel(xin: torch.Tensor, tv: float) -> torch.Tensor:
            tb = torch.full((b,), tv, device=device, dtype=torch.float32)
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=(device.type == "mps")):
                vc = self.unet(xin, tb, cond_vec, ones).float()
                if cfg_scale != 1.0:
                    vu = self.unet(xin, tb, cond_vec, zeros).float()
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
        return ((x.clamp(-1.0, 1.0) + 1.0) * 0.5)
