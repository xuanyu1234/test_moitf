
import numpy as np
import torch
import torch.nn.functional as F

@torch.no_grad()
def client_collect_motif_class_stats(model, data, num_classes):
    """
    Collect per-(motif, class) stats on validation nodes:
      - n_{m,c}
      - sum_z_{m,c} (d,)
      - sum_sq_{m,c} (scalar, sum of ||z||^2)
      - coverage_m (scalar): motif degree among val nodes
    Returns dict with keys: 'n','sum','sum_sq','coverage'
    """
    model.eval()
    logits, motif_embeds = model(data.g, data.x)  # list of 13 tensors [N, d]
    y = data.y
    val_mask = data.train_idx if isinstance(data.train_idx, torch.Tensor) else torch.as_tensor(data.train_idx)
    val_mask = val_mask.bool().cpu().numpy()
    N = y.size(0)
    motif_embeds = motif_embeds.reshape(N,13,-1)
    M = 13
    d = motif_embeds.size(-1)
    stats = {
        'n': np.zeros((M, num_classes), dtype=np.int64),
        'sum': np.zeros((M, num_classes, d), dtype=np.float32),
        'sum_sq': np.zeros((M, num_classes), dtype=np.float32),
        'coverage': np.zeros((M,), dtype=np.float32),
    }

    # coverage via motif adjacency degrees if available
    if hasattr(data, 'motif_mats') and isinstance(data.raw_motif_mats, list) and len(data.raw_motif_mats)==M:
        for m in range(M):
            if m < 8:
                mat = data.raw_motif_mats[m]
                # rows = mat.indices()[0].cpu().numpy()
                # deg = np.bincount(rows, minlength=N)

                stats['coverage'][m] = int(mat.sum()/ 6)  #float(deg[val_mask].sum())
            else:
                mat = data.motif_mats[m]
                stats['coverage'][m] = int(mat.sum() / 2)  # float(deg[val_mask].sum())
    else:
        for m in range(M):
            Zm_val = motif_embeds[m][val_mask]
            stats['coverage'][m] = float((Zm_val.norm(dim=1) > 0).sum().item())

    y_np = y.cpu().numpy()
    for m in range(M):
        Zm = motif_embeds[0:N,0].detach().cpu().numpy()
        Zm_val = Zm[val_mask]
        y_val = y_np[val_mask]
        for c in range(num_classes):
            mask_c = (y_val == c)
            if not np.any(mask_c):
                continue
            Zc = Zm_val[mask_c]
            n_c = Zc.shape[0]
            stats['n'][m, c] = n_c
            stats['sum'][m, c, :] = Zc.sum(axis=0)
            stats['sum_sq'][m, c] = float((Zc * Zc).sum())
    return stats

def server_build_global_prototypes(all_client_stats):
    """Return mu_star[m,c,d] and n_all[m,c]."""
    M, C, d = all_client_stats[0]['sum'].shape
    sum_all = np.zeros((M, C, d), dtype=np.float32)
    n_all = np.zeros((M, C), dtype=np.int64)
    for st in all_client_stats:
        sum_all += st['sum']
        n_all += st['n']
    mu_star = np.zeros_like(sum_all, dtype=np.float32)
    for m in range(M):
        for c in range(C):
            n = n_all[m, c]
            mu_star[m, c, :] = sum_all[m, c, :] / n if n > 0 else 0.0
    return mu_star, n_all

def server_compute_within_scatter_about_global(all_client_stats, mu_star):
    """Return list over clients of SW_k[m,c] computed about global mu_star[m,c]."""
    K = len(all_client_stats)
    M, C, d = all_client_stats[0]['sum'].shape
    sw_list = []
    for k in range(K):
        st = all_client_stats[k]
        sw = np.zeros((M, C), dtype=np.float32)
        for m in range(M):
            for c in range(C):
                n = st['n'][m, c]
                if n == 0:
                    sw[m, c] = 0.0
                    continue
                sum_sq = st['sum_sq'][m, c]
                sum_z = st['sum'][m, c, :]
                mu = mu_star[m, c, :]
                sw[m, c] = float(sum_sq - 2.0 * np.dot(mu, sum_z) + n * np.dot(mu, mu))
        sw_list.append(sw)
    return sw_list

def server_build_weights(all_client_stats, sw_list, fisher_km, coverage_km, temperature=1.0, eps=1e-8):
    """
    Build per-motif client weights w_km (softmax across clients per motif)
    using inverse within-scatter (class-proportion weighted) × log(1+coverage) × Fisher.
    Also return overall client weights w_k for shared layers.
    """
    K = len(all_client_stats)
    M, C = sw_list[0].shape
    scores = np.zeros((K, M), dtype=np.float32)
    for m in range(M):
        for k in range(K):
            n_c = all_client_stats[k]['n'][m]
            n_tot = max(1, int(n_c.sum()))
            weights_c = n_c / (n_tot + eps)
            inv_scatter_c = 1.0 / (sw_list[k][m] / (n_c + (n_c==0)) + eps)
            inv_scatter_c[(n_c==0)] = 0.0
            inv_sw = float((weights_c * inv_scatter_c).sum())
            base = inv_sw * np.log1p(coverage_km[k, m]) * max(1e-6, float(fisher_km[k, m]))
            if coverage_km[k, m] <= 0:
                base = 0.0
            scores[k, m] = base
    s = scores / max(eps, temperature)
    s = np.exp(s - s.max(axis=0, keepdims=True))
    w_km = s / (s.sum(axis=0, keepdims=True) + eps)

    return w_km.astype(np.float32)
