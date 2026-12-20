#!/usr/bin/env python3
"""Unified SADL-MDO Components (DFPT-Free, Metadata-Free, 60-Epoch Ready).

Modules:
  1. ContentAdaptiveLoRAFiLM (~0.20M total across ViT blocks 8-11):
     Zero-initialized, bounded (0.5 * tanh) image-content-driven low-rank channel
     recalibration using per-image token mean+std statistics (ZERO modality/camera labels).
  2. TrainOnlyStripeAuxHead (0 inference params/overhead):
     3 horizontal body stripes (Top 0:5, Mid 5:11, Bot 11:16 of 16x8 patches) with
     BNNeck + Linear classifier to prevent aerial top-down background shortcuts.
  3. UnifiedPureMixedMDO (~83K params, native 1280D, zero DFPT):
     - K=1 (SQ): exact Pure State rho = |psi><psi|, strictly identical to cosine retrieval.
     - K>=2 (HoMQ-2 / HeMQ-3 / HeMQ-6): Mixed-State Density Operator rho = sum_i pi_i |psi_i><psi_i|
       with lightweight visual quality + intra-group consensus gating, differentiable Rényi-2
       Von Neumann entropy S_2(rho), and scale-invariant Truncated Rényi-Born measurement.
"""
import math
import types
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentAdaptiveLoRAFiLM(nn.Module):
    """Per-image content-driven low-rank channel FiLM adapter (strictly identity at init)."""

    def __init__(self, dim: int = 768, rank: int = 16, max_scale: float = 0.5):
        super().__init__()
        self.dim = dim
        self.max_scale = float(max_scale)
        self.stat_ln = nn.LayerNorm(dim * 2)
        self.down = nn.Linear(dim * 2, rank)
        self.act = nn.GELU()
        self.up = nn.Linear(rank, dim * 2)
        # Strict zero-init on output projection => exact identity at Step 0
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x_lnd: torch.Tensor) -> torch.Tensor:
        # x_lnd: [L, N, D]
        x32 = x_lnd.float()
        mu = x32.mean(dim=0)                                        # [N, D]
        std = torch.sqrt(x32.var(dim=0, unbiased=False) + 1e-5)     # [N, D]
        stats = torch.cat([mu, std], dim=-1)                        # [N, 2D]
        h = self.up(self.act(self.down(self.stat_ln(stats))))       # [N, 2D]
        dg, db = h.chunk(2, dim=-1)
        gamma = self.max_scale * torch.tanh(dg).to(x_lnd.dtype)     # [N, D]
        beta = self.max_scale * torch.tanh(db).to(x_lnd.dtype)      # [N, D]
        return x_lnd * (1.0 + gamma.unsqueeze(0)) + beta.unsqueeze(0)


def drop_path_lnd(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    mask = x.new_empty((1, x.shape[1], 1)).bernoulli_(keep_prob)
    return x * mask.div_(keep_prob)


def attach_droppath_and_film(
    model,
    drop_path_rate: float = 0.10,
    film_start_block: int = 8,
    film_rank: int = 16,
) -> nn.ModuleList:
    """Attach linear DropPath to all 12 ViT blocks and ContentAdaptiveLoRAFiLM to blocks [film_start_block..11].

    Returns the nn.ModuleList of FiLM adapters (kept outside CLIP state_dict for clean checkpointing).
    """
    blocks = model.image_encoder.transformer.resblocks
    n_blocks = len(blocks)
    dpr = [drop_path_rate * i / max(1, n_blocks - 1) for i in range(n_blocks)]
    adapters = nn.ModuleList()

    for idx, (blk, p) in enumerate(zip(blocks, dpr)):
        blk._dp_prob = float(p)
        if idx >= film_start_block:
            adapter = ContentAdaptiveLoRAFiLM(dim=blk.attn.embed_dim, rank=film_rank)
            adapters.append(adapter)
            object.__setattr__(blk, '_film_adapter', adapter)
        else:
            object.__setattr__(blk, '_film_adapter', None)

        def _unified_forward(self, x: torch.Tensor):
            x = x + drop_path_lnd(self.attention(self.ln_1(x)), self._dp_prob, self.training)
            x = x + drop_path_lnd(self.mlp(self.ln_2(x)), self._dp_prob, self.training)
            if self._film_adapter is not None:
                x = self._film_adapter(x)
            return x

        blk.forward = types.MethodType(_unified_forward, blk)

    return adapters


class TrainOnlyStripeAuxHead(nn.Module):
    """Train-only 3 horizontal body stripes on 16x8 ViT patch grid (0 inference params)."""

    def __init__(self, dim: int = 768, num_classes: int = 500, h_grid: int = 16, w_grid: int = 8):
        super().__init__()
        self.h_grid = h_grid
        self.w_grid = w_grid
        self.splits = ((0, 5), (5, 11), (11, 16))
        self.bns = nn.ModuleList([nn.BatchNorm1d(dim) for _ in self.splits])
        for bn in self.bns:
            bn.bias.requires_grad_(False)
        self.classifiers = nn.ModuleList([nn.Linear(dim, num_classes, bias=False) for _ in self.splits])
        for clf in self.classifiers:
            nn.init.normal_(clf.weight, std=0.001)

    def forward(self, patch_vis: torch.Tensor):
        """patch_vis: [N, 128, 768] -> list of 3 logit tensors [N, num_classes]."""
        N, L, D = patch_vis.shape
        assert L == self.h_grid * self.w_grid, f'Expected {self.h_grid*self.w_grid} patches, got {L}'
        grid = patch_vis.view(N, self.h_grid, self.w_grid, D)
        logits = []
        for (h0, h1), bn, clf in zip(self.splits, self.bns, self.classifiers):
            feat = grid[:, h0:h1, :, :].mean(dim=(1, 2))  # [N, D], signed-feature safe
            logits.append(clf(bn(feat)))
        return logits


def compute_renyi2_vne(states: torch.Tensor, weights: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth differentiable normalized Rényi-2 Von Neumann Entropy S_2(rho)/log(K) in [0, 1]."""
    K = states.shape[1]
    if K <= 1:
        return states.new_zeros((states.shape[0],), dtype=torch.float32)
    with torch.amp.autocast('cuda', enabled=False):
        e = F.normalize(states.float(), dim=-1)
        w = weights.float().clamp_min(0.0)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(eps)
        gram_sq = torch.bmm(e, e.transpose(1, 2)).pow(2)
        purity = (gram_sq * w.unsqueeze(2) * w.unsqueeze(1)).sum(dim=(1, 2)).clamp(eps, 1.0)
        s2 = -torch.log(purity)
        return (s2 / math.log(float(K))).clamp(0.0, 1.0)


def score_renyi_born(
    q_pure: torch.Tensor,
    ev_states: torch.Tensor,
    ev_weights: torch.Tensor,
    lam: torch.Tensor,
    born_p: torch.Tensor,
    gf: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Scale-invariant High-Order Truncated Rényi-Born Measurement Similarity (exact K=1 -> s_pure)."""
    with torch.amp.autocast('cuda', enabled=False):
        qn = F.normalize(q_pure.float(), dim=-1)
        en = F.normalize(ev_states.float(), dim=-1)
        gn = F.normalize(gf.float(), dim=-1)
        pi = ev_weights.float().clamp_min(0.0)
        pi = pi / pi.sum(dim=-1, keepdim=True).clamp_min(eps)
        lm = lam.float().unsqueeze(-1)                         # [B, 1]
        p = born_p.float().clamp(2.0, 16.0).unsqueeze(-1)      # [B, 1]

        s_pure = qn @ gn.t()                                   # [B, N_g]
        K = en.shape[1]
        if K == 1:
            return s_pure

        ovs = [(en[:, m] @ gn.t()).clamp_min(0.0) for m in range(K)]
        ov_stack = torch.stack(ovs, dim=1)                     # [B, K, N_g]
        ov_max = ov_stack.max(dim=1).values                    # [B, N_g]
        pos_mask = (ov_stack > 0.0).to(ov_stack.dtype)
        scaled = ov_stack / ov_max.unsqueeze(1).clamp_min(eps)
        safe_scaled = scaled.clamp_min(eps)
        weighted_pow = (pi.unsqueeze(-1) * pos_mask * torch.pow(safe_scaled, p.unsqueeze(1))).sum(dim=1)
        s_born = ov_max * torch.pow(weighted_pow.clamp_min(eps), 1.0 / p)
        return (1.0 - lm) * s_pure + lm * s_born


class UnifiedPureMixedMDO(nn.Module):
    """DFPT-Free Pure/Mixed-State Density Operator (~83K params, native 1280D).

    - K=1: Pure state -> exact cosine similarity, zero distortion to SQ.
    - K>=2: Quality + intra-group consensus weights pi_i -> mixed-state density operator
      rho = sum_i pi_i |psi_i><psi_i|, entropy-adaptive mixing lambda(S_2), and Rényi-Born scoring.
    """

    def __init__(self, feat_dim: int = 1280, hidden_dim: int = 64, lam_max: float = 0.55):
        super().__init__()
        self.feat_dim = feat_dim
        self.lam_max = float(lam_max)
        # Intrinsic visual quality scorer (~82K params, zero-init final layer)
        self.qual_net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.qual_net[-1].weight)
        nn.init.zeros_(self.qual_net[-1].bias)

        # Learnable gate temperatures & Rényi-Born parameters (4 scalars)
        self.beta_qual = nn.Parameter(torch.tensor(0.5))
        self.beta_cons = nn.Parameter(torch.tensor(2.0))
        # Entropy-driven lambda: lam = lam_max * sigmoid(a * S_2 + b), starts around ~0.25 at S_2=0.5
        self.lam_slope = nn.Parameter(torch.tensor(2.0))
        self.lam_bias = nn.Parameter(torch.tensor(-1.2))
        # Learnable Born exponent p in [4.0, 14.0] via 4 + 10*sigmoid(p_logit), init ~8.0
        self.p_logit = nn.Parameter(torch.tensor(-0.4))

    def get_born_p(self) -> torch.Tensor:
        return 4.0 + 10.0 * torch.sigmoid(self.p_logit)

    def build_state(self, states: torch.Tensor):
        """states: [B, K, D] (will be L2-normalized).

        Returns dict with q_pure [B, D], ev_states [B, K, D], weights [B, K],
        s2 [B], lam [B], born_p [B].
        """
        with torch.amp.autocast('cuda', enabled=False):
            B, K, D = states.shape
            en = F.normalize(states.float(), dim=-1)
            if K == 1:
                w = en.new_ones((B, 1))
                s2 = en.new_zeros((B,))
                lam = en.new_zeros((B,))
                p = self.get_born_p().expand(B)
                return {
                    'q_pure': en[:, 0],
                    'ev_states': en,
                    'weights': w,
                    's2': s2,
                    'lam': lam,
                    'born_p': p,
                }

            # Intrinsic quality logit per member
            u_qual = self.qual_net(en).squeeze(-1)                              # [B, K]
            # Parameter-free intra-group consensus score (mean cosine to other K-1 members)
            gram = torch.bmm(en, en.transpose(1, 2))                            # [B, K, K]
            u_cons = (gram.sum(dim=-1) - 1.0) / float(K - 1)                    # [B, K]

            logits = self.beta_qual * u_qual + self.beta_cons * u_cons
            w = torch.softmax(logits, dim=-1)                                   # [B, K]

            q_pure = F.normalize((w.unsqueeze(-1) * en).sum(dim=1), dim=-1)     # [B, D]
            s2 = compute_renyi2_vne(en, w)                                      # [B] in [0, 1]
            lam = self.lam_max * torch.sigmoid(self.lam_slope * s2 + self.lam_bias)
            p = self.get_born_p().expand(B)
            return {
                'q_pure': q_pure,
                'ev_states': en,
                'weights': w,
                's2': s2,
                'lam': lam,
                'born_p': p,
            }

    def score(self, state_dict: dict, gallery_feats: torch.Tensor) -> torch.Tensor:
        return score_renyi_born(
            state_dict['q_pure'],
            state_dict['ev_states'],
            state_dict['weights'],
            state_dict['lam'],
            state_dict['born_p'],
            gallery_feats,
        )


def compute_unified_mdo_batch_loss(
    mdo: UnifiedPureMixedMDO,
    feats_1280: torch.Tensor,
    labels: torch.Tensor,
    modalities: torch.Tensor,
    tau: float = 0.05,
    vne_floor: float = 0.25,
    vne_weight: float = 0.05,
):
    """Construct K=2, K=3, K=6 multi-query sets from PKM batch (16 IDs x 12 imgs) and
    compute multi-positive Born set-contrastive loss + cross-spectrum Rényi-2 vNE floor.

    Gallery vectors are detached so MDO shapes query subspace & quality weights cleanly
    without double-counting gallery gradients.
    """
    with torch.amp.autocast('cuda', enabled=False):
        psi = F.normalize(feats_1280.float(), dim=-1)         # [N, 1280]
        psi_g = psi.detach()                                   # [N, 1280]
        N = psi.shape[0]
        uniq_pids = torch.unique(labels)

        sets_by_k = {2: [], 3: [], 6: []}
        pids_by_k = {2: [], 3: [], 6: []}
        qidx_by_k = {2: [], 3: [], 6: []}

        for pid in uniq_pids:
            idx = (labels == pid).nonzero(as_tuple=True)[0]
            if idx.numel() < 6:
                continue
            m_pid = modalities[idx]
            idx_rgb = idx[m_pid == 1]
            idx_nir = idx[m_pid == 2]
            idx_tir = idx[m_pid == 3]

            # 1) K=2 set (random pair from available images of this ID)
            perm = idx[torch.randperm(idx.numel(), device=idx.device)]
            q2 = perm[:2]
            sets_by_k[2].append(psi[q2])
            pids_by_k[2].append(pid)
            qidx_by_k[2].append(q2)

            # 2) K=3 cross-spectrum set (1 RGB + 1 NIR + 1 TIR if available, else random 3)
            if idx_rgb.numel() >= 1 and idx_nir.numel() >= 1 and idx_tir.numel() >= 1:
                q3 = torch.stack([
                    idx_rgb[torch.randint(idx_rgb.numel(), (1,), device=idx.device)[0]],
                    idx_nir[torch.randint(idx_nir.numel(), (1,), device=idx.device)[0]],
                    idx_tir[torch.randint(idx_tir.numel(), (1,), device=idx.device)[0]],
                ])
            else:
                q3 = perm[:3]
            sets_by_k[3].append(psi[q3])
            pids_by_k[3].append(pid)
            qidx_by_k[3].append(q3)

            # 3) K=6 multi-spectrum set (2 RGB + 2 NIR + 2 TIR if available, else random 6)
            if idx_rgb.numel() >= 2 and idx_nir.numel() >= 2 and idx_tir.numel() >= 2:
                q6 = torch.cat([
                    idx_rgb[torch.randperm(idx_rgb.numel(), device=idx.device)[:2]],
                    idx_nir[torch.randperm(idx_nir.numel(), device=idx.device)[:2]],
                    idx_tir[torch.randperm(idx_tir.numel(), device=idx.device)[:2]],
                ])
            else:
                q6 = perm[:6]
            sets_by_k[6].append(psi[q6])
            pids_by_k[6].append(pid)
            qidx_by_k[6].append(q6)

        total_set_loss = psi.new_zeros(())
        total_vne_loss = psi.new_zeros(())
        n_k = 0
        s2_logs = {}
        lam_logs = {}

        for k in (2, 3, 6):
            if not sets_by_k[k]:
                continue
            states_k = torch.stack(sets_by_k[k], dim=0)       # [B, k, 1280]
            pids_k = torch.stack(pids_by_k[k], dim=0)         # [B]
            qidx_k = torch.stack(qidx_by_k[k], dim=0)         # [B, k]
            B = states_k.shape[0]

            st = mdo.build_state(states_k)
            scores = mdo.score(st, psi_g)                     # [B, N]
            logits = scores / float(tau)

            # Mask out the exact query images themselves from the gallery pool
            self_mask = torch.zeros((B, N), device=psi.device, dtype=torch.bool)
            self_mask.scatter_(1, qidx_k, True)

            pos_mask = (pids_k.unsqueeze(1) == labels.unsqueeze(0)) & (~self_mask)
            valid_mask = ~self_mask

            neg_inf = torch.finfo(logits.dtype).min / 4.0
            logits_valid = logits.masked_fill(~valid_mask, neg_inf)
            log_probs = F.log_softmax(logits_valid, dim=1)

            pos_cnt = pos_mask.sum(dim=1)
            has_pos = pos_cnt > 0
            if has_pos.any():
                # Multi-positive SupCon loss over held-out same-ID images in batch
                l_k = -(log_probs.masked_fill(~pos_mask, 0.0).sum(dim=1)[has_pos] / pos_cnt[has_pos].float()).mean()
                total_set_loss = total_set_loss + l_k
                n_k += 1

            # Encourage non-degenerate mixed-state entropy on cross-spectrum sets (K=3, 6)
            if k in (3, 6) and vne_weight > 0.0:
                total_vne_loss = total_vne_loss + F.relu(float(vne_floor) - st['s2']).mean()

            s2_logs[f's2_k{k}'] = float(st['s2'].detach().mean().item())
            lam_logs[f'lam_k{k}'] = float(st['lam'].detach().mean().item())

        if n_k > 0:
            total_set_loss = total_set_loss / float(n_k)
        total_vne_loss = 0.5 * total_vne_loss

        loss = total_set_loss + float(vne_weight) * total_vne_loss
        stats = {
            'mdo_set': float(total_set_loss.detach().item()),
            'mdo_vne': float(total_vne_loss.detach().item()),
            'born_p': float(mdo.get_born_p().detach().item()),
            **s2_logs,
            **lam_logs,
        }
        return loss, stats
