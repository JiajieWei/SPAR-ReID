#!/usr/bin/env python3
"""CoAF-CLIP v1: Collaborative Alignment-Fusion Module for Heterogeneous Multi-Query ReID.

Components:
  1. SSCF (Alignment-Free Semantic-Slot Complementary Fusion):
     Maps misaligned spatial patch tokens (128 tokens) into M=8 view/time-invariant semantic slots
     and performs slot-wise cross-query complementary aggregation via zero-init residual projection.
  2. A2F (Alignment-to-Fusion Quality Gating & Anti-Negative-Transfer):
     Predicts per-query alignment reliability supervised online by frozen Stage-1 CLIP text anchors,
     combined with intra-group cosine consensus to suppress noisy/weak queries without touching gallery.
  3. F2A (Fusion-to-Alignment Online Privileged Distillation):
     Distills multi-scenario fused representations (stop-grad) back into constituent single-query features
     to improve both P1 single-query and single-image gallery alignment.
"""
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


def forward_backbone_with_patches(model, x, cfg, cam_label=None, view_label=None):
    """Zero-intrusion forward on CLIP-ReID ViT-B/16 exposing both CLS and 128 spatial patch tokens."""
    if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW and cam_label is not None and view_label is not None:
        cv_embed = model.sie_coe * model.cv_embed[cam_label * model.view_num + view_label]
    elif cfg.MODEL.SIE_CAMERA and cam_label is not None:
        cv_embed = model.sie_coe * model.cv_embed[cam_label]
    elif cfg.MODEL.SIE_VIEW and view_label is not None:
        cv_embed = model.sie_coe * model.cv_embed[view_label]
    else:
        cv_embed = None

    image_features_last, image_features, image_features_proj = model.image_encoder(x, cv_embed)

    img_feature_last = image_features_last[:, 0]
    img_feature = image_features[:, 0]
    img_feature_proj = image_features_proj[:, 0]

    patch_vis = image_features[:, 1:]        # [B, 128, 768]
    patch_proj = image_features_proj[:, 1:]  # [B, 128, 512]

    feat = model.bottleneck(img_feature)
    feat_proj = model.bottleneck_proj(img_feature_proj)

    if model.training:
        cls_score = model.classifier(feat)
        cls_score_proj = model.classifier_proj(feat_proj)
        return {
            'scores': [cls_score, cls_score_proj],
            'features': [img_feature_last, img_feature, img_feature_proj],
            'z_vis': img_feature,
            'z_proj': img_feature_proj,
            'patch_vis': patch_vis,
            'patch_proj': patch_proj,
        }
    else:
        if model.neck_feat == 'after':
            z_vis_out, z_proj_out = feat, feat_proj
        else:
            z_vis_out, z_proj_out = img_feature, img_feature_proj
        return {
            'z_vis': z_vis_out,
            'z_proj': z_proj_out,
            'z_cat': torch.cat([z_vis_out, z_proj_out], dim=1),
            'patch_vis': patch_vis,
            'patch_proj': patch_proj,
        }


class CoAFModule(nn.Module):
    def __init__(self, vis_dim=768, proj_dim=512, num_slots=8, slot_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.vis_dim = vis_dim
        self.proj_dim = proj_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim

        # 1. Per-image patch-to-slot projection (alignment-free semantic parts)
        self.patch_vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, slot_dim),
        )
        self.patch_proj_proj = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, slot_dim),
        )
        self.patch_ln = nn.LayerNorm(slot_dim)

        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.02)
        self.slot_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slot_v = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slot_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slot_ln = nn.LayerNorm(slot_dim)
        self.slot_ffn = nn.Sequential(
            nn.Linear(slot_dim, slot_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(slot_dim * 2, slot_dim),
        )
        self.slot_ffn_ln = nn.LayerNorm(slot_dim)

        # Per-slot reliability score from slot feature + attention sharpness
        self.slot_conf_head = nn.Sequential(
            nn.Linear(slot_dim + 2, slot_dim // 2),
            nn.GELU(),
            nn.Linear(slot_dim // 2, 1),
        )

        # 2. A2F Alignment Quality Head (predicts alignment margin without gallery/labels at test time)
        self.vis_ln = nn.LayerNorm(vis_dim)
        self.proj_ln = nn.LayerNorm(proj_dim)
        self.quality_head = nn.Sequential(
            nn.Linear(vis_dim + proj_dim + slot_dim + 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Learnable positive gating strengths for A2F (quality + intra-group consensus)
        self.raw_beta_q = nn.Parameter(torch.tensor(0.0))  # softplus(0) ~ 0.69
        self.raw_beta_c = nn.Parameter(torch.tensor(0.0))

        # 3. SSCF Cross-Slot Complementary Interaction & Zero-Init Residual Output
        self.slot_self_attn = nn.MultiheadAttention(slot_dim, num_heads, dropout=dropout, batch_first=True)
        self.slot_sa_ln = nn.LayerNorm(slot_dim)
        self.slot_pool_attn = nn.Linear(slot_dim, 1)

        self.res_vis_head = nn.Sequential(
            nn.LayerNorm(slot_dim * 2),
            nn.Linear(slot_dim * 2, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, vis_dim),
        )
        self.res_proj_head = nn.Sequential(
            nn.LayerNorm(slot_dim * 2),
            nn.Linear(slot_dim * 2, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, proj_dim),
        )
        # Zero-init final residual projections for smooth startup from pretrained CLIP-ReID space
        nn.init.zeros_(self.res_vis_head[-1].weight)
        nn.init.zeros_(self.res_vis_head[-1].bias)
        nn.init.zeros_(self.res_proj_head[-1].weight)
        nn.init.zeros_(self.res_proj_head[-1].bias)

        self.gamma_vis = nn.Parameter(torch.tensor(0.2))
        self.gamma_proj = nn.Parameter(torch.tensor(0.2))

    def extract_per_image(self, z_vis, z_proj, patch_vis, patch_proj):
        """Extract alignment-free semantic slots and A2F quality prediction for each single image."""
        B = z_vis.shape[0]
        # [B, 128, slot_dim]
        v_tok = self.patch_ln(self.patch_vis_proj(patch_vis) + self.patch_proj_proj(patch_proj))

        q = self.slot_q(self.slot_queries.expand(B, -1, -1))  # [B, M, D]
        k = self.slot_k(v_tok)                                # [B, L, D]
        v = self.slot_v(v_tok)                                # [B, L, D]

        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.slot_dim)  # [B, M, L]
        attn = F.softmax(attn_logits, dim=-1)
        slots = self.slot_ln(self.slot_queries.expand(B, -1, -1) + torch.matmul(attn, v))
        slots = self.slot_ffn_ln(slots + self.slot_ffn(slots))  # [B, M, D]

        # Attention sharpness statistics (max prob & normalized neg-entropy)
        attn_max = attn.max(dim=-1, keepdim=True).values  # [B, M, 1]
        ent = -(attn * torch.log(attn.clamp_min(1e-6))).sum(dim=-1, keepdim=True) / math.log(attn.shape[-1])
        sharp = 1.0 - ent  # [B, M, 1]
        slot_stats = torch.cat([attn_max, sharp], dim=-1)  # [B, M, 2]

        slot_conf = self.slot_conf_head(torch.cat([slots, slot_stats], dim=-1)).squeeze(-1)  # [B, M]

        # Global A2F quality score
        q_in = torch.cat([
            self.vis_ln(z_vis),
            self.proj_ln(z_proj),
            slots.mean(dim=1),
            slot_stats.mean(dim=1),
        ], dim=-1)
        q_score = self.quality_head(q_in).squeeze(-1)  # [B]
        return slots, slot_conf, q_score

    def fuse_groups(self, z_vis_g, z_proj_g, slots_g, slot_conf_g, q_score_g):
        """Fuse batches of K-query groups into unified (z_fus_vis, z_fus_proj).
        Inputs:
          z_vis_g:     [G, K, 768]
          z_proj_g:    [G, K, 512]
          slots_g:     [G, K, M, D]
          slot_conf_g: [G, K, M]
          q_score_g:   [G, K]
        """
        G, K, _ = z_vis_g.shape
        if K == 1:
            return z_vis_g[:, 0], z_proj_g[:, 0], torch.ones(G, 1, device=z_vis_g.device, dtype=z_vis_g.dtype)

        # Normalize concatenated global features to compute intra-group consensus
        z_cat = torch.cat([z_vis_g, z_proj_g], dim=-1)
        z_norm = F.normalize(z_cat, dim=-1)
        sim_mat = torch.bmm(z_norm, z_norm.transpose(1, 2))  # [G, K, K]
        # Exclude self similarity
        consensus = (sim_mat.sum(dim=-1) - 1.0) / float(K - 1)  # [G, K]

        beta_q = F.softplus(self.raw_beta_q)
        beta_c = F.softplus(self.raw_beta_c)
        gate_logits = beta_q * q_score_g + beta_c * consensus  # [G, K]
        alpha = F.softmax(gate_logits, dim=1)                  # [G, K]

        # Consistency base (stays strictly anchored in single-image space)
        z_base_vis = torch.einsum('gk,gkd->gd', alpha, z_vis_g)
        z_base_proj = torch.einsum('gk,gkd->gd', alpha, z_proj_g)

        # SSCF: Slot-wise cross-query complementary aggregation
        # Weight each query per slot using slot_conf + 0.5 * q_score
        slot_logits = slot_conf_g + 0.5 * q_score_g.unsqueeze(-1)  # [G, K, M]
        slot_w = F.softmax(slot_logits, dim=1)                     # [G, K, M]
        # Weighted slot consensus + cross-query slot max (captures unique complementary cues)
        fused_slots_mean = torch.einsum('gkm,gkmd->gmd', slot_w, slots_g)   # [G, M, D]
        fused_slots_max = slots_g.max(dim=1).values                         # [G, M, D]
        fused_slots = fused_slots_mean + 0.25 * (fused_slots_max - fused_slots_mean)

        # Cross-slot interaction (part synergy)
        sa_out, _ = self.slot_self_attn(fused_slots, fused_slots, fused_slots, need_weights=False)
        fused_slots = self.slot_sa_ln(fused_slots + sa_out)  # [G, M, D]

        # Attention pooling + std/dispersion summary over slots
        pw = F.softmax(self.slot_pool_attn(fused_slots), dim=1)  # [G, M, 1]
        pooled_mean = (pw * fused_slots).sum(dim=1)              # [G, D]
        pooled_max = fused_slots.max(dim=1).values               # [G, D]
        comp_vec = torch.cat([pooled_mean, pooled_max], dim=-1)  # [G, 2D]

        delta_vis = self.res_vis_head(comp_vec)
        delta_proj = self.res_proj_head(comp_vec)

        z_fus_vis = z_base_vis + self.gamma_vis * delta_vis
        z_fus_proj = z_base_proj + self.gamma_proj * delta_proj
        return z_fus_vis, z_fus_proj, alpha


def build_inbatch_heterogeneous_groups(targets, cams, views, mods, rng):
    """Construct P2 (2-Q cross-view/cam), P3 (3-Q cross-mod), and P4 (6-Q full) groups inside a PKM batch.
    Returns dict: {k: {'idx': LongTensor[G, k], 'pids': LongTensor[G]}} for k in (2, 3, 6).
    """
    t_cpu = targets.detach().cpu().tolist()
    c_cpu = cams.detach().cpu().tolist()
    v_cpu = views.detach().cpu().tolist()
    m_cpu = mods.detach().cpu().tolist()

    by_pid = {}
    for i, p in enumerate(t_cpu):
        by_pid.setdefault(p, []).append(i)

    groups_idx = {2: [], 3: [], 6: []}
    groups_pid = {2: [], 3: [], 6: []}

    for pid, idxs in by_pid.items():
        # Organize by modality -> list of indices
        by_mod = {1: [], 2: [], 3: []}
        by_cam_mod = {}
        by_view_mod = {}
        for i in idxs:
            m = m_cpu[i]
            by_mod[m].append(i)
            by_cam_mod.setdefault((c_cpu[i], m), []).append(i)
            by_view_mod.setdefault((v_cpu[i], m), []).append(i)

        # --- 2-Q (Cross-View Same-Modality; fallback Cross-Camera Same-Modality) ---
        for m in (1, 2, 3):
            pool = by_mod[m]
            if len(pool) < 2:
                continue
            g_list = [i for i in pool if v_cpu[i] == 0]
            a_list = [i for i in pool if v_cpu[i] == 1]
            if g_list and a_list:
                pair = [rng.choice(g_list), rng.choice(a_list)]
            else:
                # Different camera if possible
                by_c = {}
                for i in pool:
                    by_c.setdefault(c_cpu[i], []).append(i)
                if len(by_c) >= 2:
                    c1, c2 = rng.sample(list(by_c.keys()), 2)
                    pair = [rng.choice(by_c[c1]), rng.choice(by_c[c2])]
                else:
                    pair = rng.sample(pool, 2)
            groups_idx[2].append(pair)
            groups_pid[2].append(pid)

        # --- 3-Q (Same-Cam / Same-View Cross-Modality, up to 2 groups per PID) ---
        # Find cameras that have all 3 modalities in this batch
        cams_in_pid = sorted({c_cpu[i] for i in idxs})
        full_cams = [c for c in cams_in_pid if all((c, m) in by_cam_mod for m in (1, 2, 3))]
        rng.shuffle(full_cams)
        made_3q = 0
        for c in full_cams[:2]:
            trip = [rng.choice(by_cam_mod[(c, 1)]), rng.choice(by_cam_mod[(c, 2)]), rng.choice(by_cam_mod[(c, 3)])]
            groups_idx[3].append(trip)
            groups_pid[3].append(pid)
            made_3q += 1
        while made_3q < 2:
            # Fallback: same view if possible, else random 1 per modality
            chosen_v = rng.choice([0, 1]) if all((v, m) in by_view_mod for v in (0, 1) for m in (1, 2, 3)) else 0
            if all((chosen_v, m) in by_view_mod for m in (1, 2, 3)):
                trip = [rng.choice(by_view_mod[(chosen_v, m)]) for m in (1, 2, 3)]
            elif all(by_mod[m] for m in (1, 2, 3)):
                trip = [rng.choice(by_mod[m]) for m in (1, 2, 3)]
            else:
                break
            groups_idx[3].append(trip)
            groups_pid[3].append(pid)
            made_3q += 1

        # --- 6-Q (Full 2-View x 3-Modality; fallback 2-Cam x 3-Modality) ---
        if all((0, m) in by_view_mod and (1, m) in by_view_mod for m in (1, 2, 3)):
            six = [rng.choice(by_view_mod[(0, m)]) for m in (1, 2, 3)] + \
                  [rng.choice(by_view_mod[(1, m)]) for m in (1, 2, 3)]
            groups_idx[6].append(six)
            groups_pid[6].append(pid)
        elif len(full_cams) >= 2:
            c1, c2 = full_cams[0], full_cams[1]
            six = [rng.choice(by_cam_mod[(c1, m)]) for m in (1, 2, 3)] + \
                  [rng.choice(by_cam_mod[(c2, m)]) for m in (1, 2, 3)]
            groups_idx[6].append(six)
            groups_pid[6].append(pid)
        elif all(len(by_mod[m]) >= 2 for m in (1, 2, 3)):
            six = []
            for m in (1, 2, 3):
                six.extend(rng.sample(by_mod[m], 2))
            groups_idx[6].append(six)
            groups_pid[6].append(pid)

    device = targets.device
    out = {}
    for k in (2, 3, 6):
        if groups_idx[k]:
            out[k] = {
                'idx': torch.tensor(groups_idx[k], dtype=torch.long, device=device),
                'pids': torch.tensor(groups_pid[k], dtype=torch.long, device=device),
            }
    return out


def compute_cross_space_triplet_loss(q_feats, q_pids, q_member_idxs, g_feats, g_pids, g_cams, margin=0.3):
    """Strict 0-same-camera hard-mining triplet loss between fused queries (anchor) and single-image gallery.
    Excludes ALL gallery images sharing ANY camera with any query member in the group.
    Groups without a physically disjoint gallery camera (e.g., 2-cam IDs in 2Q/6Q) are skipped (no same-cam shortcut)."""
    q_n = F.normalize(q_feats, dim=1)
    g_n = F.normalize(g_feats, dim=1)
    dist = torch.cdist(q_n, g_n, p=2.0)  # [G, B]

    same_pid = q_pids.unsqueeze(1).eq(g_pids.unsqueeze(0))  # [G, B]
    q_cams = g_cams[q_member_idxs]                          # [G, K]
    same_cam = (g_cams.unsqueeze(0).unsqueeze(1) == q_cams.unsqueeze(2)).any(dim=1)  # [G, B]

    valid_pos = same_pid & (~same_cam)
    has_pos = valid_pos.any(dim=1)  # [G]
    if not has_pos.any():
        return q_feats.new_tensor(0.0)

    neg_mask = ~same_pid
    dist_pos = dist[has_pos].masked_fill(~valid_pos[has_pos], -1e4).max(dim=1).values
    dist_neg = dist[has_pos].masked_fill(~neg_mask[has_pos], 1e4).min(dim=1).values
    return F.relu(dist_pos - dist_neg + margin).mean()


class ScenarioAwarePKMBatchSampler(torch.utils.data.Sampler):
    """Camera/View-synchronized PKM batch sampler preserving exact 192-img (P=16, K=4, M=3) layout.

    Guarantees per PID in every batch:
      - 3-camera PIDs (2G+1A & 3G+0A): all 3 cameras appear in every modality -> 100% full 6-scene
        (for 2G+1A) AND 100% reserved 3rd disjoint gallery camera for cross-camera triplet.
      - 2-camera PIDs (1G+1A & 2G+0A): both cameras appear (2 frames each) in every modality ->
        100% cross-view 2Q/6Q coverage and 100% disjoint-camera gallery for 3Q.
    """
    def __init__(self, records, num_modalities=3, per_modality=64, instances=4, seed=1234):
        assert instances == 4 and per_modality % instances == 0
        self.p = per_modality // instances
        self.k = instances
        self.m = num_modalities
        self.seed = seed
        self.epoch = 0

        self.by_pid_mod = {}
        self.by_pid_cam_mod = {}
        self.pid_cams = {}
        for i, r in enumerate(records):
            self.by_pid_mod.setdefault(r.pid, {1: [], 2: [], 3: []})[r.modality].append(i)
            self.by_pid_cam_mod.setdefault(r.pid, {}).setdefault(r.cam, {1: [], 2: [], 3: []})[r.modality].append(i)
        for pid, cdict in self.by_pid_cam_mod.items():
            # Keep cameras that have all 3 modalities (all WHU-MARS train cameras do; fallback to any cam)
            full_c = sorted([c for c, md in cdict.items() if all(len(md[m]) > 0 for m in range(1, self.m + 1))])
            self.pid_cams[pid] = full_c if full_c else sorted(cdict.keys())
        self._plan = None

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._plan = None

    def _sample_from_pool(self, pool, n, rng):
        if len(pool) >= n:
            return rng.sample(pool, n)
        q, rem = divmod(n, len(pool))
        return pool * q + rng.sample(pool, rem)

    def _batches(self):
        if self._plan is not None:
            return self._plan
        rng = random.Random(self.seed + self.epoch)
        groups = {}
        for pid in sorted(self.by_pid_mod):
            mods = self.by_pid_mod[pid]
            need = max(self.k, max(len(v) for v in mods.values()))
            need -= need % self.k
            n_blocks = need // self.k
            cams = self.pid_cams[pid]
            cdict = self.by_pid_cam_mod[pid]

            groups[pid] = {m: [] for m in range(1, self.m + 1)}
            for _ in range(n_blocks):
                if len(cams) >= 3:
                    chosen3 = rng.sample(cams, 3) if len(cams) > 3 else list(cams)
                    rng.shuffle(chosen3)
                    # [c0:1, c1:1, c2:2] synchronized across all 3 modalities
                    alloc = [(chosen3[0], 1), (chosen3[1], 1), (chosen3[2], 2)]
                elif len(cams) == 2:
                    alloc = [(cams[0], 2), (cams[1], 2)]
                else:
                    alloc = [(cams[0], 4)]

                for mid in range(1, self.m + 1):
                    blk = []
                    for c, cnt in alloc:
                        pool = cdict[c][mid] if len(cdict[c][mid]) > 0 else mods[mid]
                        blk.extend(self._sample_from_pool(pool, cnt, rng))
                    rng.shuffle(blk)
                    groups[pid][mid].append(blk)

        available = sorted(groups)
        plan = []
        while len(available) >= self.p:
            chosen = rng.sample(available, self.p)
            batch = []
            for mid in range(1, self.m + 1):
                for pid in chosen:
                    batch.extend(groups[pid][mid].pop())
            plan.append(batch)
            for pid in chosen:
                if not groups[pid][1]:
                    available.remove(pid)
        self._plan = plan
        return plan

    def __len__(self):
        return len(self._batches())

    def __iter__(self):
        return iter(self._batches())
