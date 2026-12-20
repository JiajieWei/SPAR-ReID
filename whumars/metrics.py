"""Chunked AS-ReID evaluation with the parent project's all-same-camera exclusion."""
import numpy as np
import torch
from torch.nn.functional import normalize


def evaluate_features(qf, gf, q_pids, g_pids, q_cams, g_cams, max_rank=50, chunk_size=64, feat_norm=True):
    qf, gf = qf.detach().cpu().float(), gf.detach().cpu().float()
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    if feat_norm:
        qf, gf = normalize(qf, dim=1), normalize(gf, dim=1)
    qp, gp, qc, gc = map(np.asarray, (q_pids, g_pids, q_cams, g_cams))
    if len(qp) != len(qf) or len(gp) != len(gf) or len(qc) != len(qf) or len(gc) != len(gf):
        raise ValueError('Feature/metadata lengths do not match')
    cmc_sum, ap_sum, inp_sum, legacy_sum, valid, raw_valid = np.zeros(max_rank), 0., 0., 0., 0, 0
    gnorm = gf.square().sum(1)
    for start in range(0, len(qf), chunk_size):
        block = qf[start:start+chunk_size]
        distances = (block.square().sum(1, keepdim=True) + gnorm[None, :] - 2 * block @ gf.T).numpy()
        for offset, order in enumerate(np.argsort(distances, axis=1)):
            i = start + offset
            raw = gp[order] == qp[i]
            raw_positions = np.flatnonzero(raw)
            if len(raw_positions):
                legacy_sum += len(raw_positions) / (raw_positions[-1] + 1)
                raw_valid += 1
            match = raw[gc[order] != qc[i]]
            positions = np.flatnonzero(match)
            if not len(positions):
                continue
            valid += 1
            ap_sum += np.mean(np.arange(1, len(positions)+1) / (positions + 1))
            inp_sum += len(positions) / (positions[-1] + 1)
            curve = np.minimum(1, np.cumsum(match)).astype(float)
            take = min(max_rank, len(curve))
            cmc_sum[:take] += curve[:take]
            cmc_sum[take:] += curve[-1]
    # A missing modality/view sub-protocol can legitimately have no valid query.
    if not valid:
        return {'mAP': None, 'mINP': None, 'mINP_legacy_raw': None,
                'Rank-1': None, 'Rank-5': None, 'Rank-10': None,
                'valid_queries': 0, 'total_queries': len(qp), 'gallery_images': len(gp)}
    cmc = cmc_sum / valid
    return {'mAP': ap_sum / valid, 'mINP': inp_sum / valid, 'mINP_legacy_raw': legacy_sum / raw_valid if raw_valid else 0.,
            **{f'Rank-{k}': float(cmc[min(k, max_rank)-1]) for k in [1, 5, 10]},
            'valid_queries': valid, 'total_queries': len(qp), 'gallery_images': len(gp)}


def evaluate_protocols(features, dataset, chunk_size=64, feat_norm=True):
    n = len(dataset.query)
    qf, gf = features[:n], features[n:]
    qp, gp = [r.pid for r in dataset.query], [r.pid for r in dataset.gallery]
    qc, gc = [r.cam for r in dataset.query], [r.cam for r in dataset.gallery]
    qm, gm = np.array([r.modality for r in dataset.query]), np.array([r.modality for r in dataset.gallery])
    qv, gv = np.array([r.view for r in dataset.query]), np.array([r.view for r in dataset.gallery])
    def run(qmask, gmask):
        qi, gi = np.flatnonzero(qmask), np.flatnonzero(gmask)
        return evaluate_features(qf[qi], gf[gi], np.asarray(qp)[qi], np.asarray(gp)[gi],
                                 np.asarray(qc)[qi], np.asarray(gc)[gi], chunk_size=chunk_size, feat_norm=feat_norm)
    result = {'AS-ReID': run(np.ones(n, bool), np.ones(len(gp), bool))}
    for a, source in enumerate(dataset.modalities, 1):
        for b, target in enumerate(dataset.modalities, 1):
            result[f'{source}->{target}'] = run(qm == a, gm == b)
    result['G2A'] = run(qv == 0, gv == 1)
    result['A2G'] = run(qv == 1, gv == 0)
    return result
