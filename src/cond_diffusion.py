"""High-Resolution (128x128) Conditional Flow Matching (Rectified Flow + SD3 Logit-Normal + CFG)
for Real Galaxy Images conditioned on (log M*, log SFR, log sSFR)."""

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
        # t in [0, 1] -> scale by 1000 for rich frequency coverage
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
        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class ConditionalGalaxyUNet(nn.Module):
    """128x128 4-stage Conditional U-Net (48->96->144->192) with FiLM + Self-Attention."""

    def __init__(self, cond_in_dim: int = 3, base_dim: int = 48):
        super().__init__()
        d1, d2, d3, d4 = base_dim, base_dim * 2, base_dim * 3, base_dim * 4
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

        # Down: 128 -> 64 -> 32 -> 16 -> 8
        self.down1_a = ResBlock(d1, d1, cond_dim)
        self.down1_b = ResBlock(d1, d1, cond_dim)
        self.pool1 = nn.Conv2d(d1, d1, 3, stride=2, padding=1)

        self.down2_a = ResBlock(d1, d2, cond_dim)
        self.down2_b = ResBlock(d2, d2, cond_dim)
        self.pool2 = nn.Conv2d(d2, d2, 3, stride=2, padding=1)

        self.down3_a = ResBlock(d2, d3, cond_dim)
        self.down3_b = ResBlock(d3, d3, cond_dim)
        self.pool3 = nn.Conv2d(d3, d3, 3, stride=2, padding=1)

        self.down4_a = ResBlock(d3, d4, cond_dim)
        self.down4_attn = SelfAttention2d(d4)
        self.down4_b = ResBlock(d4, d4, cond_dim)
        self.pool4 = nn.Conv2d(d4, d4, 3, stride=2, padding=1)

        # Bottleneck (8x8)
        self.mid1 = ResBlock(d4, d4, cond_dim)
        self.mid_attn = SelfAttention2d(d4)
        self.mid2 = ResBlock(d4, d4, cond_dim)

        # Up: 8 -> 16 -> 32 -> 64 -> 128
        self.up4_a = ResBlock(d4 + d4, d4, cond_dim)
        self.up4_attn = SelfAttention2d(d4)
        self.up4_b = ResBlock(d4, d3, cond_dim)

        self.up3_a = ResBlock(d3 + d3, d3, cond_dim)
        self.up3_b = ResBlock(d3, d2, cond_dim)

        self.up2_a = ResBlock(d2 + d2, d2, cond_dim)
        self.up2_b = ResBlock(d2, d1, cond_dim)

        self.up1_a = ResBlock(d1 + d1, d1, cond_dim)
        self.up1_b = ResBlock(d1, d1, cond_dim)

        self.out_norm = nn.GroupNorm(8, d1)
        self.out_conv = nn.Conv2d(d1, 3, 3, padding=1)
        # Zero-init output conv for rock-solid initial flow velocity
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond_vec: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        c_in = torch.cat([cond_vec * cond_mask, cond_mask], dim=-1)
        c = self.time_mlp(t) + self.cond_mlp(c_in)

        h0 = self.in_conv(x)
        h1 = self.down1_b(self.down1_a(h0, c), c)  # 128
        h2 = self.down2_b(self.down2_a(self.pool1(h1), c), c)  # 64
        h3 = self.down3_b(self.down3_a(self.pool2(h2), c), c)  # 32
        h4 = self.down4_b(self.down4_attn(self.down4_a(self.pool3(h3), c)), c)  # 16

        m = self.mid2(self.mid_attn(self.mid1(self.pool4(h4), c)), c)  # 8

        u4 = F.interpolate(m, scale_factor=2, mode="nearest")
        u4 = self.up4_b(self.up4_attn(self.up4_a(torch.cat([u4, h4], dim=1), c)), c)  # 16

        u3 = F.interpolate(u4, scale_factor=2, mode="nearest")
        u3 = self.up3_b(self.up3_a(torch.cat([u3, h3], dim=1), c), c)  # 32

        u2 = F.interpolate(u3, scale_factor=2, mode="nearest")
        u2 = self.up2_b(self.up2_a(torch.cat([u2, h2], dim=1), c), c)  # 64

        u1 = F.interpolate(u2, scale_factor=2, mode="nearest")
        u1 = self.up1_b(self.up1_a(torch.cat([u1, h1], dim=1), c), c)  # 128

        return self.out_conv(F.silu(self.out_norm(u1)))


class ConditionalGalaxyDiffusion(nn.Module):
    """Rectified Flow / Conditional Flow Matching (x_t = (1-t)*x0 + t*eps, velocity v = eps - x0).
    Numerically rock-solid in FP32, sharp high-frequency convergence, fast ODE CFG sampling.
    """

    def __init__(self, unet: ConditionalGalaxyUNet, img_size: int = 128, timesteps: int = 1000):
        super().__init__()
        self.unet = unet
        self.img_size = img_size
        self.timesteps = timesteps

    def training_loss(
        self,
        x0: torch.Tensor,
        cond_vec: torch.Tensor,
        p_uncond: float = 0.12,
    ) -> torch.Tensor:
        b = x0.shape[0]
        device = x0.device
        # SD3-style logit-normal timestep sampling (focuses capacity on mid-noise structure + detail)
        t = torch.sigmoid(torch.randn((b,), device=device) * 0.8)
        eps = torch.randn_like(x0)

        t_view = t.view(b, 1, 1, 1)
        xt = (1.0 - t_view) * x0 + t_view * eps
        v_target = eps - x0

        cond_mask = (torch.rand((b, 1), device=device) >= p_uncond).float()
        v_pred = self.unet(xt, t, cond_vec, cond_mask)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample_ddim(
        self,
        cond_vec: torch.Tensor,
        n_steps: int = 60,
        cfg_scale: float = 2.2,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Integrate rectified flow ODE from t=1 (noise) -> t=0 (galaxy) via midpoint/Heun method."""
        self.eval()
        device = cond_vec.device
        b = cond_vec.shape[0]
        sz = self.img_size
        if seed is not None:
            g = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn((b, 3, sz, sz), device=device, generator=g)
        else:
            x = torch.randn((b, 3, sz, sz), device=device)

        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
        ones = torch.ones((b, 1), device=device)
        zeros = torch.zeros((b, 1), device=device)

        def vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            tb = torch.full((b,), t_val, device=device, dtype=torch.float32)
            vc = self.unet(x_in, tb, cond_vec, ones)
            if cfg_scale != 1.0:
                vu = self.unet(x_in, tb, cond_vec, zeros)
                return vu + cfg_scale * (vc - vu)
            return vc

        for i in range(n_steps):
            t_cur = float(ts[i].item())
            t_next = float(ts[i + 1].item())
            dt = t_next - t_cur  # negative
            v1 = vel(x, t_cur)
            # Heun 2nd-order step for ultra-crisp ODE integration
            if i < n_steps - 1:
                x_mid = x + dt * v1
                v2 = vel(x_mid, t_next)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1

        return ((x.clamp(-1.0, 1.0) + 1.0) * 0.5)
