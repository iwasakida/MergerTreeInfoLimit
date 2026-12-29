"""Conditional Autoregressive Tree-GNN v2:
- Continuous Multi-Redshift Conditioning (0 <= z_obs <= 3) with smooth Fourier + cosmic-age encoding
  and physical cosmic-horizon masking (z > z_obs, cosmic_age >= 0.5 Gyr)
- Both-Galaxies Wet/Dry Merger Representation: predicts (log10 mu, f_gas_pair) where f_gas_pair is
  the combined pre-merger gas fraction of both primary and secondary galaxies
- Single-Observable & Full-Ladder Ablation Configurations
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_STEPS = 15
MAX_MERGERS_PER_STEP = 2
N_MPB_FEATS = 4  # dlog_mstar, f_gas, log_ssfr, log_zstar
NODE_IN_DIM = 8  # [mpb_4, t_lb_norm, t_frac_age, is_mpb, log_mu_norm]
N_EDGE_TYPES = 4  # 0: mpb_prog->desc, 1: mpb_desc->prog, 2: merger->mpb, 3: mpb->merger
MIN_COSMIC_AGE_GYR = 0.50

# Observable ablation configurations for v2 extensions:
# - L0_Prior: same-z_obs baseline prior
# - L0_MstarOnly: isolates the marginal value of SFR when compared with L1_Basic
# - L1_Basic: basic observables (z_obs, M_*, SFR via sSFR)
# - L1_plus_*: single-observable ablations on top of L1_Basic (Z, R_e, Env, Color, f_gas)
# - L2_Phys / L3_PhysEnv: cross-simulation compatible physical tiers (TNG, SIMBA, Astrid, Illustris-1)
# - L2_PopStruct / L3_Env: full optical+physical tiers (TNG, Illustris-1)
OBS_LEVELS_V2: dict[str, list[str]] = {
    "L0_Prior": ["z_obs"],
    "L0_MstarOnly": ["z_obs", "log_mstar"],
    "L1_Basic": ["z_obs", "log_mstar", "log_ssfr"],
    "L1_plus_Z": ["z_obs", "log_mstar", "log_ssfr", "log_zstar"],
    "L1_plus_Re": ["z_obs", "log_mstar", "log_ssfr", "log_re_kpc"],
    "L1_plus_Env": [
        "z_obs",
        "log_mstar",
        "log_ssfr",
        "is_central",
        "log_m200",
        "r_over_r200",
        "log_rho5",
    ],
    "L1_plus_Color": [
        "z_obs",
        "log_mstar",
        "log_ssfr",
        "color_gr",
        "color_ub",
        "color_ri",
    ],
    "L1_plus_fgas": ["z_obs", "log_mstar", "log_ssfr", "f_gas"],
    "L2_Phys": [
        "z_obs",
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "f_gas",
    ],
    "L3_PhysEnv": [
        "z_obs",
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "f_gas",
        "is_central",
        "log_m200",
        "r_over_r200",
        "log_rho5",
    ],
    "L2_PopStruct": [
        "z_obs",
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "color_gr",
        "color_ub",
        "color_ri",
        "f_gas",
    ],
    "L3_Env": [
        "z_obs",
        "log_mstar",
        "log_ssfr",
        "log_zstar",
        "log_re_kpc",
        "color_gr",
        "color_ub",
        "color_ri",
        "f_gas",
        "is_central",
        "log_m200",
        "r_over_r200",
        "log_rho5",
    ],
}


def encode_continuous_z(z_obs: torch.Tensor, age_obs_gyr: torch.Tensor) -> torch.Tensor:
    """Smooth continuous redshift + cosmic-age representation for 0 <= z_obs <= 3 interpolation.

    Returns shape (B, 8):
      [z/3, log1p(z)/log(4), age/13.8, 1/(1+z), sin(pi*z/3), cos(pi*z/3), sin(2*pi*z/3), cos(2*pi*z/3)]
    """
    z = z_obs.clamp(0.0, 5.0)
    age = age_obs_gyr.clamp(0.5, 14.0)
    z_norm = z / 3.0
    log1p_z = torch.log1p(z) / math.log(4.0)
    age_norm = age / 13.8
    scale_a = 1.0 / (1.0 + z)
    ang1 = math.pi * z_norm
    ang2 = 2.0 * math.pi * z_norm
    return torch.stack(
        [
            z_norm,
            log1p_z,
            age_norm,
            scale_a,
            torch.sin(ang1),
            torch.cos(ang1),
            torch.sin(ang2),
            torch.cos(ang2),
        ],
        dim=-1,
    )


def build_tree_graph_tensors_v2(
    mpb_features: torch.Tensor,
    n_mergers: torch.Tensor,
    merger_log_mu: torch.Tensor,
    merger_fgas_pair: torch.Tensor,
    t_grid: torch.Tensor,
    age_obs_gyr: torch.Tensor,
    up_to_step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build batched directed tree graph G_{<= up_to_step} with relative cosmic-age fraction."""
    bsz = mpb_features.shape[0]
    device = mpb_features.device
    n_mpb = up_to_step + 1
    n_m_slots = up_to_step * MAX_MERGERS_PER_STEP
    n_nodes = n_mpb + n_m_slots

    node_x = torch.zeros((bsz, n_nodes, NODE_IN_DIM), dtype=torch.float32, device=device)
    node_mask = torch.zeros((bsz, n_nodes), dtype=torch.bool, device=device)
    adj = torch.zeros((bsz, N_EDGE_TYPES, n_nodes, n_nodes), dtype=torch.float32, device=device)

    t_norm = t_grid[:n_mpb] / 7.0  # (n_mpb,)
    # Fractional lookback relative to cosmic age at z_obs: t_lb / age_obs (clamped to [0, 1])
    t_frac = (t_grid[:n_mpb].unsqueeze(0) / age_obs_gyr.unsqueeze(1).clamp(min=0.5)).clamp(0.0, 1.0)

    if n_mpb > 1:
        node_x[:, 1:n_mpb, :4] = mpb_features[:, 1:n_mpb, :]
    node_x[:, :n_mpb, 4] = t_norm.unsqueeze(0)
    node_x[:, :n_mpb, 5] = t_frac
    node_x[:, :n_mpb, 6] = 1.0  # is_mpb
    node_mask[:, :n_mpb] = True

    for s in range(1, n_mpb):
        adj[:, 0, s, s - 1] = 1.0
        adj[:, 1, s - 1, s] = 1.0

    for s in range(1, n_mpb):
        for m in range(MAX_MERGERS_PER_STEP):
            idx = n_mpb + (s - 1) * MAX_MERGERS_PER_STEP + m
            present = n_mergers[:, s] > m
            node_mask[:, idx] = present
            node_x[:, idx, 1] = merger_fgas_pair[:, s, m]
            node_x[:, idx, 4] = t_norm[s]
            node_x[:, idx, 5] = t_frac[:, s]
            node_x[:, idx, 6] = 0.0  # merger branch node
            node_x[:, idx, 7] = (merger_log_mu[:, s, m] + 0.65) / 0.65
            pf = present.float()
            adj[:, 2, idx, s] = pf
            adj[:, 3, s, idx] = pf

    return node_x, node_mask, adj


class TypedTreeGNNLayer(nn.Module):
    """Residual typed-edge message-passing GNN layer with FiLM conditioning."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.edge_lins = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(N_EDGE_TYPES)]
        )
        self.self_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.film = nn.Linear(cond_dim, 2 * hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        node_mask: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        agg = self.self_lin(h)
        for e in range(N_EDGE_TYPES):
            deg = adj[:, e].sum(dim=1, keepdim=True).clamp(min=1.0)
            msg = torch.bmm(adj[:, e].transpose(1, 2), self.edge_lins[e](h))
            agg = agg + msg / deg.transpose(1, 2)

        h = self.norm(h + self.dropout(F.silu(agg)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = (1.0 + gamma.unsqueeze(1)) * h + beta.unsqueeze(1)
        h = self.norm2(h + self.dropout(self.ffn(h)))
        h = h * node_mask.unsqueeze(-1).float()
        return h


class MDNHead(nn.Module):
    """Diagonal Gaussian Mixture Density Network head."""

    def __init__(self, in_dim: int, out_dim: int, n_components: int = 5, min_std: float = 0.03):
        super().__init__()
        self.out_dim = out_dim
        self.n_components = n_components
        self.min_std = min_std
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, n_components * (1 + 2 * out_dim)),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(x)
        bsz = x.shape[0]
        k = self.n_components
        d = self.out_dim
        logits = raw[:, :k]
        means = raw[:, k : k + k * d].view(bsz, k, d)
        log_stds = raw[:, k + k * d :].view(bsz, k, d)
        stds = F.softplus(log_stds) + self.min_std
        return logits, means, stds

    def nll(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, means, stds = self.forward(x)
        log_pi = F.log_softmax(logits, dim=-1)
        diff = (target.unsqueeze(1) - means) / stds
        log_gauss = -0.5 * (
            diff.pow(2) + 2.0 * torch.log(stds) + math.log(2.0 * math.pi)
        ).sum(dim=-1)
        return -torch.logsumexp(log_pi + log_gauss, dim=-1)

    @torch.no_grad()
    def sample(self, x: torch.Tensor) -> torch.Tensor:
        logits, means, stds = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        comp = torch.multinomial(probs, num_samples=1).squeeze(-1)
        idx = torch.arange(x.shape[0], device=x.device)
        mu = means[idx, comp]
        sd = stds[idx, comp]
        return mu + sd * torch.randn_like(mu)


class ConditionalTreeGNNv2(nn.Module):
    """Multi-Redshift Continuous-z Conditional Autoregressive Tree-GNN with Pair Wet/Dry Head."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 160,
        n_gnn_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Input to obs_encoder is [standardized_obs (obs_dim), smooth_z_embed (8)]
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim + 8, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.node_in = nn.Linear(NODE_IN_DIM, hidden_dim)
        self.gnn_layers = nn.ModuleList(
            [TypedTreeGNNLayer(hidden_dim, hidden_dim, dropout=dropout) for _ in range(n_gnn_layers)]
        )

        # Step context: [t_next_norm, t_next_frac_age] -> dim 2
        mpb_in_dim = hidden_dim * 3 + 2
        self.mpb_head = MDNHead(mpb_in_dim, out_dim=N_MPB_FEATS, n_components=5, min_std=0.03)

        mcount_in_dim = hidden_dim * 3 + N_MPB_FEATS + 2
        self.merger_count_head = nn.Sequential(
            nn.Linear(mcount_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, MAX_MERGERS_PER_STEP + 1),
        )

        # Merger branch features: (log10(mu), f_gas_pair) -> 2D MDN with 4 components
        mfeat_in_dim = mcount_in_dim + 1
        self.merger_feat_head = MDNHead(mfeat_in_dim, out_dim=2, n_components=4, min_std=0.035)

    def encode_obs(self, obs_x: torch.Tensor, z_obs: torch.Tensor, age_obs_gyr: torch.Tensor) -> torch.Tensor:
        z_emb = encode_continuous_z(z_obs, age_obs_gyr)
        return self.obs_encoder(torch.cat([obs_x, z_emb], dim=-1))

    def encode_partial_tree(
        self,
        node_x: torch.Tensor,
        node_mask: torch.Tensor,
        adj: torch.Tensor,
        cond: torch.Tensor,
        frontier_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.node_in(node_x) * node_mask.unsqueeze(-1).float()
        for layer in self.gnn_layers:
            h = layer(h, adj, node_mask, cond)
        frontier_h = h[:, frontier_idx, :]
        mask_f = node_mask.unsqueeze(-1).float()
        global_h = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return frontier_h, global_h

    def compute_loss(
        self,
        obs_x: torch.Tensor,
        z_obs: torch.Tensor,
        age_obs_gyr: torch.Tensor,
        mpb_features: torch.Tensor,
        n_mergers: torch.Tensor,
        merger_log_mu: torch.Tensor,
        merger_fgas_pair: torch.Tensor,
        valid_mask: torch.Tensor,
        t_grid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cond = self.encode_obs(obs_x, z_obs, age_obs_gyr)
        bsz = obs_x.shape[0]
        device = obs_x.device

        mpb_nll_sum = torch.tensor(0.0, device=device)
        mpb_count = torch.tensor(0.0, device=device)
        mcount_ce_sum = torch.tensor(0.0, device=device)
        mfeat_nll_sum = torch.tensor(0.0, device=device)
        mfeat_count = torch.tensor(0.0, device=device)

        for k in range(N_STEPS - 1):
            step_valid = valid_mask[:, k + 1]
            if not step_valid.any():
                continue

            node_x, node_mask, adj = build_tree_graph_tensors_v2(
                mpb_features, n_mergers, merger_log_mu, merger_fgas_pair, t_grid, age_obs_gyr, up_to_step=k
            )
            frontier_h, global_h = self.encode_partial_tree(node_x, node_mask, adj, cond, frontier_idx=k)
            t_next_norm = torch.full((bsz, 1), float(t_grid[k + 1]) / 7.0, device=device)
            t_next_frac = (float(t_grid[k + 1]) / age_obs_gyr.clamp(min=0.5)).clamp(0.0, 1.0).unsqueeze(-1)
            t_ctx = torch.cat([t_next_norm, t_next_frac], dim=-1)

            mpb_in = torch.cat([frontier_h, global_h, cond, t_ctx], dim=-1)
            delta_target = mpb_features[:, 1, :] if k == 0 else (mpb_features[:, k + 1, :] - mpb_features[:, k, :])
            nll_k = self.mpb_head.nll(mpb_in, delta_target)
            sv = step_valid.float()
            mpb_nll_sum = mpb_nll_sum + (nll_k * sv).sum()
            mpb_count = mpb_count + sv.sum()

            mc_in = torch.cat([frontier_h, global_h, cond, mpb_features[:, k + 1, :], t_ctx], dim=-1)
            mc_logits = self.merger_count_head(mc_in)
            mc_target = n_mergers[:, k + 1].clamp(0, MAX_MERGERS_PER_STEP)
            ce_k = F.cross_entropy(mc_logits, mc_target, reduction="none")
            mcount_ce_sum = mcount_ce_sum + (ce_k * sv).sum()

            for m in range(MAX_MERGERS_PER_STEP):
                m_valid = step_valid & (n_mergers[:, k + 1] > m)
                if not m_valid.any():
                    continue
                rank_t = torch.full((bsz, 1), float(m), device=device)
                mf_in = torch.cat([mc_in, rank_t], dim=-1)
                mf_target = torch.stack(
                    [merger_log_mu[:, k + 1, m], merger_fgas_pair[:, k + 1, m]], dim=-1
                )
                mf_nll = self.merger_feat_head.nll(mf_in, mf_target)
                mv = m_valid.float()
                mfeat_nll_sum = mfeat_nll_sum + (mf_nll * mv).sum()
                mfeat_count = mfeat_count + mv.sum()

        loss_mpb = mpb_nll_sum / mpb_count.clamp(min=1.0)
        loss_mcount = mcount_ce_sum / mpb_count.clamp(min=1.0)
        loss_mfeat = mfeat_nll_sum / mfeat_count.clamp(min=1.0)
        total = loss_mpb + 1.5 * loss_mcount + 0.6 * loss_mfeat
        return {
            "loss": total,
            "loss_mpb": loss_mpb,
            "loss_mcount": loss_mcount,
            "loss_mfeat": loss_mfeat,
        }

    @torch.no_grad()
    def sample_trees(
        self,
        obs_x: torch.Tensor,
        z_obs: torch.Tensor,
        age_obs_gyr: torch.Tensor,
        t_grid: torch.Tensor,
        mpb_mean: torch.Tensor,
        mpb_std: torch.Tensor,
        n_samples: int = 64,
    ) -> dict[str, torch.Tensor]:
        """Autoregressively sample S posterior baryonic merger trees per galaxy (z > z_obs only)."""
        self.eval()
        bsz = obs_x.shape[0]
        device = obs_x.device
        total_b = bsz * n_samples

        obs_rep = obs_x.unsqueeze(1).expand(bsz, n_samples, -1).reshape(total_b, -1)
        z_rep = z_obs.unsqueeze(1).expand(bsz, n_samples).reshape(total_b)
        age_rep = age_obs_gyr.unsqueeze(1).expand(bsz, n_samples).reshape(total_b)
        cond = self.encode_obs(obs_rep, z_rep, age_rep)

        mpb_gen = torch.zeros((total_b, N_STEPS, N_MPB_FEATS), dtype=torch.float32, device=device)
        n_mergers_gen = torch.zeros((total_b, N_STEPS), dtype=torch.long, device=device)
        log_mu_gen = torch.zeros((total_b, N_STEPS, MAX_MERGERS_PER_STEP), dtype=torch.float32, device=device)
        fgas_pair_gen = torch.zeros((total_b, N_STEPS, MAX_MERGERS_PER_STEP), dtype=torch.float32, device=device)

        lo_phys = torch.tensor([-3.5, 0.0, -13.0, -2.5], device=device)
        hi_phys = torch.tensor([0.5, 1.0, -7.0, 1.0], device=device)
        lo_std = (lo_phys - mpb_mean) / mpb_std
        hi_std = (hi_phys - mpb_mean) / mpb_std

        for k in range(N_STEPS - 1):
            # Physical cosmic-age mask: only evolve steps where age_obs - t_lb >= MIN_COSMIC_AGE_GYR
            step_phys_valid = (age_rep - float(t_grid[k + 1])) >= MIN_COSMIC_AGE_GYR
            if not step_phys_valid.any():
                break

            node_x, node_mask, adj = build_tree_graph_tensors_v2(
                mpb_gen, n_mergers_gen, log_mu_gen, fgas_pair_gen, t_grid, age_rep, up_to_step=k
            )
            frontier_h, global_h = self.encode_partial_tree(node_x, node_mask, adj, cond, frontier_idx=k)
            t_next_norm = torch.full((total_b, 1), float(t_grid[k + 1]) / 7.0, device=device)
            t_next_frac = (float(t_grid[k + 1]) / age_rep.clamp(min=0.5)).clamp(0.0, 1.0).unsqueeze(-1)
            t_ctx = torch.cat([t_next_norm, t_next_frac], dim=-1)

            mpb_in = torch.cat([frontier_h, global_h, cond, t_ctx], dim=-1)
            delta = self.mpb_head.sample(mpb_in)
            next_mpb = delta if k == 0 else (mpb_gen[:, k, :] + delta)
            next_mpb = torch.clamp(next_mpb, min=lo_std, max=hi_std)
            mpb_gen[:, k + 1, :] = torch.where(step_phys_valid.unsqueeze(-1), next_mpb, mpb_gen[:, k, :])

            mc_in = torch.cat([frontier_h, global_h, cond, next_mpb, t_ctx], dim=-1)
            mc_probs = F.softmax(self.merger_count_head(mc_in), dim=-1)
            nm = torch.multinomial(mc_probs, num_samples=1).squeeze(-1)
            nm = torch.where(step_phys_valid, nm, torch.zeros_like(nm))
            n_mergers_gen[:, k + 1] = nm

            for m in range(MAX_MERGERS_PER_STEP):
                rank_t = torch.full((total_b, 1), float(m), device=device)
                mf_in = torch.cat([mc_in, rank_t], dim=-1)
                mf = self.merger_feat_head.sample(mf_in)
                present = (nm > m).float()
                log_mu_gen[:, k + 1, m] = mf[:, 0].clamp(math.log10(0.05), 0.0) * present
                fgas_pair_gen[:, k + 1, m] = mf[:, 1].clamp(0.0, 1.0) * present

        mpb_phys = mpb_gen * mpb_std.view(1, 1, -1) + mpb_mean.view(1, 1, -1)
        mpb_phys[:, 0, 0] = 0.0

        return {
            "mpb_features": mpb_phys.view(bsz, n_samples, N_STEPS, N_MPB_FEATS),
            "n_mergers": n_mergers_gen.view(bsz, n_samples, N_STEPS),
            "merger_log_mu": log_mu_gen.view(bsz, n_samples, N_STEPS, MAX_MERGERS_PER_STEP),
            "merger_fgas_pair": fgas_pair_gen.view(bsz, n_samples, N_STEPS, MAX_MERGERS_PER_STEP),
        }
