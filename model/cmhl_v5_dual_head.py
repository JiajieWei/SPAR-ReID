# -*- coding: utf-8 -*-
"""
CMHL-v5 Dual-Branch Explicit Foreground-Context Retrieval Module.

Core design goals:
1. Break the alpha ~= 0.033 residual ceiling of CMHL-v4 on WHU-MARS-1000 by
   giving multi-scale MS-SCA + VNDT foreground features an independent
   local embedding branch (FCPB) with its own BNNeck, classifier, and metric
   supervision (no i2t conflict with Stage-1 CLIP prompts).
2. Preserve full AMP FP16 numerical stability (all pooling/softmax/metric ops
   computed in FP32 with safe clamping).
3. Support both explicit integration AND non-invasive forward-hook wrapping
   around existing CLIP-ReID / CMHL-v4 models.
4. Provide norm-preserving dual-branch concatenation with zero-cost eval gamma
   sweep, plus buffer-safe EMA synchronization.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_b_n_d(tensor: torch.Tensor, batch_size: Optional[int] = None) -> torch.Tensor:
    """Convert OpenAI CLIP (L, B, D) tensors to (B, L, D) safely."""
    if tensor.dim() != 3:
        return tensor
    if batch_size is not None:
        if tensor.shape[0] != batch_size and tensor.shape[1] == batch_size:
            return tensor.permute(1, 0, 2).contiguous()
    return tensor


def _strip_cls_token(tokens_bnd: torch.Tensor, has_cls: bool = True) -> torch.Tensor:
    """Remove leading CLS token if present: (B, 1+N, D) -> (B, N, D)."""
    if has_cls and tokens_bnd.dim() == 3 and tokens_bnd.shape[1] > 1:
        return tokens_bnd[:, 1:, :]
    return tokens_bnd


class SoftForegroundAttentivePool(nn.Module):
    """
    Foreground-guided attentive pooling for signed ViT patch tokens.

    Combines:
      1) Log-biased attentive pooling: Softmax(scorer(P)/tau + log(m_tilde))
      2) Foreground-weighted spatial mean pooling
    with a learnable sigmoid mixing gate. Completely safe on negative ViT features
    and prevents Thermal early-epoch dead gradients via fg_floor (eta=0.20).
    """

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 192,
        fg_floor: float = 0.20,
        attn_temp: float = 1.0,
    ):
        super().__init__()
        self.fg_floor = float(fg_floor)
        self.attn_temp = float(attn_temp)
        self.attn_scorer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.pool_mix_logit = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        patch_tokens: torch.Tensor,
        fg_prob: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, N, D = patch_tokens.shape
        x_fp32 = patch_tokens.float()

        if fg_prob is None:
            m_tilde = torch.ones((B, N), device=x_fp32.device, dtype=torch.float32)
        else:
            m = fg_prob.float()
            if m.dim() == 3:
                m = m.squeeze(-1)
            if m.shape[1] == N + 1:
                m = m[:, 1:]
            elif m.shape[1] != N:
                m = F.interpolate(
                    m.unsqueeze(1), size=N, mode="linear", align_corners=False
                ).squeeze(1)
            m = m.clamp(0.0, 1.0)
            m_tilde = self.fg_floor + (1.0 - self.fg_floor) * m

        logits = self.attn_scorer(patch_tokens).float().squeeze(-1) / max(self.attn_temp, 1e-3)
        logits = logits + torch.log(m_tilde.clamp(min=1e-4))
        attn_w = F.softmax(logits, dim=-1)
        h_attn = torch.bmm(attn_w.unsqueeze(1), x_fp32).squeeze(1)

        m_norm = m_tilde / (m_tilde.sum(dim=-1, keepdim=True) + 1e-6)
        h_mean = torch.bmm(m_norm.unsqueeze(1), x_fp32).squeeze(1)

        mix = torch.sigmoid(self.pool_mix_logit.float())
        pooled = mix * h_attn + (1.0 - mix) * h_mean

        ent = -(attn_w * torch.log(attn_w.clamp(min=1e-6))).sum(dim=-1).mean() / math.log(max(N, 2))
        stats = {
            "pool_mix": mix.detach().squeeze(),
            "attn_ent": ent.detach(),
            "fg_mean": m_tilde.mean().detach(),
        }
        return pooled.to(patch_tokens.dtype), stats


class MultiScaleForegroundContextHead(nn.Module):
    """
    Independent Local Foreground-Context Branch (FCPB) for CMHL-v5.

    Aggregates patch tokens from multi-scale ViT layers (default [6, 9, 12]),
    applies SoftForegroundAttentivePool guided by VNDT foreground scores, and
    projects into a dedicated 512-d ReID space with Dropout + BNNeck + Classifier.
    """

    def __init__(
        self,
        in_dim: int = 768,
        local_dim: int = 512,
        num_classes: int = 500,
        num_layers: int = 3,
        fg_floor: float = 0.20,
        feat_drop: float = 0.15,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.local_dim = int(local_dim)
        self.num_classes = int(num_classes)
        self.num_layers = int(num_layers)

        self.layer_norms = nn.ModuleList([nn.LayerNorm(self.in_dim) for _ in range(self.num_layers)])
        init_logits = (
            torch.linspace(-0.5, 0.5, steps=self.num_layers)
            if self.num_layers > 1
            else torch.zeros(1)
        )
        self.layer_logits = nn.Parameter(init_logits)

        self.pool = SoftForegroundAttentivePool(
            embed_dim=self.in_dim,
            hidden_dim=min(256, max(64, self.in_dim // 4)),
            fg_floor=fg_floor,
            attn_temp=1.0,
        )

        self.proj = nn.Sequential(
            nn.Linear(self.in_dim, self.local_dim),
            nn.LayerNorm(self.local_dim),
            nn.GELU(),
            nn.Dropout(p=feat_drop),
            nn.Linear(self.local_dim, self.local_dim),
        )

        self.bnneck = nn.BatchNorm1d(self.local_dim)
        self.bnneck.bias.requires_grad_(False)
        self.bnneck.apply(self._weights_init_kaiming)

        self.classifier = nn.Linear(self.local_dim, self.num_classes, bias=False)
        self.classifier.apply(self._weights_init_classifier)

    @staticmethod
    def _weights_init_kaiming(m: nn.Module) -> None:
        classname = m.__class__.__name__
        if classname.find("Linear") != -1:
            nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif classname.find("BatchNorm") != -1:
            if m.affine:
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    @staticmethod
    def _weights_init_classifier(m: nn.Module) -> None:
        classname = m.__class__.__name__
        if classname.find("Linear") != -1:
            nn.init.normal_(m.weight, std=0.001)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(
        self,
        layer_patch_list: Sequence[torch.Tensor],
        fg_prob: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        strip_cls: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if len(layer_patch_list) == 0:
            raise ValueError("layer_patch_list cannot be empty.")

        K = len(layer_patch_list)
        if K == self.num_layers:
            layer_w = F.softmax(self.layer_logits.float(), dim=0)
            fused = None
            for idx, (ln, feat) in enumerate(zip(self.layer_norms, layer_patch_list)):
                f_bnd = _ensure_b_n_d(feat, batch_size=batch_size)
                if strip_cls:
                    f_bnd = _strip_cls_token(f_bnd, has_cls=True)
                term = layer_w[idx].to(f_bnd.dtype) * ln(f_bnd)
                fused = term if fused is None else (fused + term)
        else:
            f_bnd = _ensure_b_n_d(layer_patch_list[-1], batch_size=batch_size)
            if strip_cls:
                f_bnd = _strip_cls_token(f_bnd, has_cls=True)
            fused = self.layer_norms[-1](f_bnd)
            layer_w = torch.ones(1, device=f_bnd.device)

        pooled, pool_stats = self.pool(fused, fg_prob=fg_prob)
        feat_pre = self.proj(pooled)
        feat_bn = self.bnneck(feat_pre)
        logits = self.classifier(feat_bn)

        out = {
            "feat_pre": feat_pre,
            "feat_bn": feat_bn,
            "logits": logits,
            "layer_w": layer_w.detach(),
        }
        out.update(pool_stats)
        return out


class DualBranchLocalCriterion(nn.Module):
    """
    AMP-safe visual metric + ID supervision for the Local Branch.
    Matches the strongest CMHL-v4 default recipe:
        w_id=0.25, w_con=0.40 (asym_gamma=1.5), w_proto=0.30, w_unif=0.03
    Excludes i2t loss so local features focus on cross-modal structural
    and foreground alignment without fighting Stage-1 text prompts.
    """

    def __init__(
        self,
        num_classes: int = 500,
        label_smooth: float = 0.1,
        w_id: float = 0.25,
        w_con: float = 0.40,
        w_proto: float = 0.30,
        w_unif: float = 0.03,
        con_temp: float = 0.07,
        asym_gamma: float = 1.5,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.label_smooth = float(label_smooth)
        self.w_id = float(w_id)
        self.w_con = float(w_con)
        self.w_proto = float(w_proto)
        self.w_unif = float(w_unif)
        self.con_temp = float(con_temp)
        self.asym_gamma = float(asym_gamma)

    def _id_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_f = logits.float()
        log_probs = F.log_softmax(logits_f, dim=-1)
        nll = -log_probs.gather(dim=-1, index=labels.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = ((1.0 - self.label_smooth) * nll + self.label_smooth * smooth_loss).mean()
        acc = (logits_f.argmax(dim=-1) == labels).float().mean()
        return loss, acc.detach()

    def _asym_supcon_loss(self, feats: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.normalize(feats.float(), p=2, dim=-1, eps=1e-6)
        B = z.size(0)
        sim = torch.matmul(z, z.t())
        eye = torch.eye(B, device=z.device, dtype=torch.bool)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        neg_mask = labels.unsqueeze(0) != labels.unsqueeze(1)

        neg_sim = sim[neg_mask].mean().detach() if neg_mask.any() else torch.tensor(0.0, device=z.device)

        logits = (sim / self.con_temp).masked_fill(eye, -1e4)
        log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

        pos_prob = torch.exp(log_prob.clamp(max=0.0))
        asym_w = ((1.0 - pos_prob).clamp(min=1e-4) ** self.asym_gamma).detach()
        weighted_mask = pos_mask.float() * asym_w
        denom = weighted_mask.sum(dim=-1).clamp(min=1e-6)
        valid = pos_mask.any(dim=-1)

        if valid.any():
            loss = -(weighted_mask * log_prob).sum(dim=-1)[valid].div(denom[valid]).mean()
        else:
            loss = torch.tensor(0.0, device=z.device)
        return loss, neg_sim

    def _proto_loss(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(feats.float(), p=2, dim=-1, eps=1e-6)
        uniq_ids, inv_idx = torch.unique(labels, return_inverse=True)
        K = uniq_ids.size(0)
        centroids = torch.zeros((K, z.size(1)), device=z.device, dtype=torch.float32)
        centroids.index_add_(0, inv_idx, z)
        counts = torch.bincount(inv_idx, minlength=K).float().clamp(min=1.0).unsqueeze(1)
        centroids = F.normalize(centroids / counts, p=2, dim=-1, eps=1e-6)
        sample_centroids = centroids[inv_idx]
        return (1.0 - (z * sample_centroids).sum(dim=-1)).mean()

    def _uniformity_loss(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Shifted hyperspherical uniformity loss matching CMHL-v4's positive scale:
            L_unif = log(mean_{i != j}(exp(2 * cos_sim(z_i, z_j))))
                   = log(mean_{i != j}(exp(-||z_i - z_j||^2))) + 2.0
        """
        z = F.normalize(feats.float(), p=2, dim=-1, eps=1e-6)
        B = z.size(0)
        if B <= 1:
            return torch.tensor(0.0, device=z.device)
        sim = torch.matmul(z, z.t())
        eye = torch.eye(B, device=z.device, dtype=torch.bool)
        off_diag = sim[~eye]
        return torch.logsumexp(2.0 * off_diag, dim=0) - math.log(off_diag.numel())

    def forward(
        self,
        local_out: Dict[str, torch.Tensor],
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        feat_pre = local_out["feat_pre"]
        logits = local_out["logits"]

        l_id, loc_id_acc = self._id_loss(logits, labels)
        l_con, loc_neg_sim = self._asym_supcon_loss(feat_pre, labels)
        l_proto = self._proto_loss(feat_pre, labels)
        l_unif = self._uniformity_loss(feat_pre)

        total_loc = (
            self.w_id * l_id
            + self.w_con * l_con
            + self.w_proto * l_proto
            + self.w_unif * l_unif
        )
        metrics = {
            "loc_loss": float(total_loc.detach().item()),
            "loc_id": float(l_id.detach().item()),
            "loc_con": float(l_con.detach().item()),
            "loc_proto": float(l_proto.detach().item()),
            "loc_unif": float(l_unif.detach().item()),
            "loc_id_acc": float(loc_id_acc.item()),
            "loc_neg_sim": float(loc_neg_sim.item()),
        }
        return total_loc, metrics


def fuse_dual_embeddings(
    f_global: torch.Tensor,
    f_local: torch.Tensor,
    gamma: float = 0.25,
) -> torch.Tensor:
    """
    Norm-preserving concatenation:
        f_eval = [sqrt(1 - gamma) * norm(f_global), sqrt(gamma) * norm(f_local)]
    Guaranteed ||f_eval||_2 = 1 and exact cosine similarity decomposition:
        <f_eval_q, f_eval_g> = (1 - gamma) * cos_g + gamma * cos_l.
    """
    gamma = float(max(0.0, min(1.0, gamma)))
    g_norm = F.normalize(f_global.float(), p=2, dim=-1, eps=1e-6)
    l_norm = F.normalize(f_local.float(), p=2, dim=-1, eps=1e-6)
    if gamma <= 1e-6:
        return g_norm
    if gamma >= 1.0 - 1e-6:
        return l_norm
    return torch.cat(
        [math.sqrt(1.0 - gamma) * g_norm, math.sqrt(gamma) * l_norm],
        dim=-1,
    )


@torch.no_grad()
def update_ema_with_buffers(
    ema_model: nn.Module,
    online_model: nn.Module,
    decay: float = 0.999,
) -> None:
    """
    Update EMA parameters AND sync BatchNorm buffers (running_mean/running_var).
    Critical when adding local_head.bnneck so EMA evaluation never uses stale BN stats.
    """
    for p_ema, p_on in zip(ema_model.parameters(), online_model.parameters()):
        if p_ema.dtype.is_floating_point:
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)
        else:
            p_ema.data.copy_(p_on.data)
    for b_ema, b_on in zip(ema_model.buffers(), online_model.buffers()):
        b_ema.data.copy_(b_on.data)


def split_cmhl_v5_param_groups(
    model: nn.Module,
    base_lr: float = 5e-6,
    module_lr: float = 5e-5,
    weight_decay: float = 1e-4,
    weight_decay_bias: float = 1e-4,
    bias_lr_factor: float = 2.0,
    extra_keywords: Sequence[str] = (
        "local_head",
        "sca",
        "vndt",
        "visual_adapter",
        "ms_sca",
    ),
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Build Adam/AdamW param groups ensuring local_head + V4 modules get module_lr (5e-5)
    while backbone gets base_lr (5e-6).
    """
    param_groups: List[Dict[str, Any]] = []
    total_params = 0
    extra_params = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        numel = param.numel()
        total_params += numel
        is_extra = any(k in name.lower() for k in extra_keywords)
        if is_extra:
            extra_params += numel
            lr = module_lr
        else:
            lr = base_lr

        wd = weight_decay
        if "bias" in name:
            lr = lr * bias_lr_factor
            wd = weight_decay_bias

        param_groups.append({"params": [param], "lr": lr, "weight_decay": wd})

    return param_groups, total_params, extra_params


class CMHLv5HookedDualWrapper(nn.Module):
    """
    Non-invasive Forward-Hook Wrapper for any existing CLIP-ReID / CMHL-v4 model.
    Captures ViT resblocks at `layers` (1-indexed, default [6, 9, 12]) and optional
    VNDT foreground probabilities without rewriting the CLIP backbone.
    """

    def __init__(
        self,
        base_model: nn.Module,
        layers: Sequence[int] = (6, 9, 12),
        in_dim: int = 768,
        local_dim: int = 512,
        num_classes: int = 500,
        fg_floor: float = 0.20,
        feat_drop: float = 0.15,
        eval_gamma: float = 0.25,
        resblocks_attr_candidates: Sequence[str] = (
            "image_encoder.transformer.resblocks",
            "base.image_encoder.transformer.resblocks",
            "model.image_encoder.transformer.resblocks",
            "visual.transformer.resblocks",
            "backbone.transformer.resblocks",
            "transformer.resblocks",
            "blocks",
        ),
        fg_attr_candidates: Sequence[str] = (
            "last_fg_prob",
            "fg_prob",
            "_last_fg_prob",
            "vndt_fg_prob",
        ),
    ):
        super().__init__()
        self.base_model = base_model
        self.layers = tuple(int(l) for l in layers)
        self.eval_gamma = float(eval_gamma)
        self.fg_attr_candidates = tuple(fg_attr_candidates)

        self.local_head = MultiScaleForegroundContextHead(
            in_dim=in_dim,
            local_dim=local_dim,
            num_classes=num_classes,
            num_layers=len(self.layers),
            fg_floor=fg_floor,
            feat_drop=feat_drop,
        )

        self._hook_handles: List[Any] = []
        self._captured_layers: Dict[int, torch.Tensor] = {}
        self._last_local_out: Optional[Dict[str, torch.Tensor]] = None
        self._resblocks_path: str = ""

        self._register_vit_hooks(resblocks_attr_candidates)

    def _resolve_module_by_path(self, root: nn.Module, path: str) -> Optional[nn.Module]:
        cur: Any = root
        for part in path.split("."):
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
        return cur if isinstance(cur, nn.Module) else None

    def _find_resblocks(self, candidates: Sequence[str]) -> Tuple[str, nn.ModuleList]:
        for path in candidates:
            mod = self._resolve_module_by_path(self.base_model, path)
            if mod is not None and isinstance(mod, (nn.ModuleList, nn.Sequential)) and len(mod) >= max(self.layers):
                return path, mod
        for name, mod in self.base_model.named_modules():
            if isinstance(mod, (nn.ModuleList, nn.Sequential)) and len(mod) >= max(self.layers):
                if any(k in name.lower() for k in ("resblocks", "blocks", "layers")):
                    return name, mod
        raise RuntimeError(
            f"Could not locate ViT resblocks with >= {max(self.layers)} blocks. "
            "Pass explicit `resblocks_attr_candidates` matching your model."
        )

    def _register_vit_hooks(self, candidates: Sequence[str]) -> None:
        self.remove_hooks()
        path, blocks = self._find_resblocks(candidates)
        self._resblocks_path = path

        for layer_idx in self.layers:
            block = blocks[layer_idx - 1]

            def _make_hook(l_idx: int) -> Callable:
                def _hook(_module: nn.Module, _inp: Any, output: Any) -> None:
                    tensor = output[0] if isinstance(output, (tuple, list)) else output
                    if torch.is_tensor(tensor) and tensor.dim() == 3:
                        self._captured_layers[l_idx] = tensor
                return _hook

            self._hook_handles.append(block.register_forward_hook(_make_hook(layer_idx)))

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def _extract_fg_prob_from_base(self) -> Optional[torch.Tensor]:
        for attr in self.fg_attr_candidates:
            val = getattr(self.base_model, attr, None)
            if torch.is_tensor(val):
                return val
        for mod in self.base_model.modules():
            for attr in self.fg_attr_candidates:
                val = getattr(mod, attr, None)
                if torch.is_tensor(val):
                    return val
        return None

    def _run_local_head(
        self,
        batch_size: int,
        fg_prob: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ordered = [self._captured_layers[l] for l in self.layers if l in self._captured_layers]
        if len(ordered) == 0:
            raise RuntimeError(
                f"No ViT block outputs captured from `{self._resblocks_path}` for layers {self.layers}."
            )
        if fg_prob is None:
            fg_prob = self._extract_fg_prob_from_base()
        return self.local_head(
            ordered,
            fg_prob=fg_prob,
            batch_size=batch_size,
            strip_cls=True,
        )

    def pop_last_local_out(self) -> Optional[Dict[str, torch.Tensor]]:
        out = self._last_local_out
        self._last_local_out = None
        return out

    @staticmethod
    def _extract_eval_global_feat(base_out: Any) -> torch.Tensor:
        if torch.is_tensor(base_out):
            return base_out
        if isinstance(base_out, dict):
            for key in ("feat_eval", "feat", "global_feat", "feat_bn", "image_features"):
                if key in base_out and torch.is_tensor(base_out[key]):
                    return base_out[key]
        if isinstance(base_out, (tuple, list)):
            for item in base_out:
                if torch.is_tensor(item) and item.dim() == 2:
                    return item
        raise TypeError(f"Cannot extract 2D eval global feature from base_out type={type(base_out)}")

    def forward(
        self,
        x: torch.Tensor,
        *args: Any,
        fg_prob: Optional[torch.Tensor] = None,
        return_dual_eval: bool = False,
        **kwargs: Any,
    ) -> Any:
        self._captured_layers.clear()
        self._last_local_out = None

        base_out = self.base_model(x, *args, **kwargs)
        batch_size = x.shape[0]
        local_out = self._run_local_head(batch_size=batch_size, fg_prob=fg_prob)
        self._last_local_out = local_out
        self._captured_layers.clear()

        if self.training:
            return base_out

        f_global = self._extract_eval_global_feat(base_out)
        f_local = local_out["feat_bn"]
        if return_dual_eval:
            return f_global, f_local
        return fuse_dual_embeddings(f_global, f_local, gamma=self.eval_gamma)

    @torch.no_grad()
    def forward_eval_dual(
        self,
        x: torch.Tensor,
        *args: Any,
        fg_prob: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        was_training = self.training
        self.eval()
        try:
            f_global, f_local = self.forward(
                x, *args, fg_prob=fg_prob, return_dual_eval=True, **kwargs
            )
        finally:
            if was_training:
                self.train()
        return f_global, f_local

    def __deepcopy__(self, memo: Dict[int, Any]) -> "CMHLv5HookedDualWrapper":
        """Ensure deepcopy (for EMA) cleanly re-registers hooks on the copied base_model."""
        self.remove_hooks()
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k in ("_hook_handles", "_captured_layers", "_last_local_out"):
                setattr(result, k, [] if k == "_hook_handles" else ({} if k == "_captured_layers" else None))
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        self._register_vit_hooks((self._resblocks_path,))
        result._register_vit_hooks((result._resblocks_path,))
        return result
