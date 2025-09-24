from __future__ import annotations
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any

from src.model.base import Net
from src.metrics import client_collect_motif_class_stats


def _count_nodes(mask):
    if isinstance(mask, torch.Tensor):
        return int(mask.sum().item()) if mask.dtype == torch.bool else int(mask.numel())
    else:
        return int(len(mask))


class Client:
    def __init__(self, dataset, rel_type, motif_mats, args, output_dim, id):
        super().__init__()
        self.args = args
        self.client_id = id
        self.dataset = dataset.to(args.device)
        self.motif_mats = motif_mats
        self.device = args.device

        self.masks = {
            "train": dataset.train_idx,
            "val": dataset.val_idx,
            "test": dataset.test_idx,
        }
        self.train_num_nodes = _count_nodes(self.masks["train"])
        self.val_num_nodes = _count_nodes(self.masks["val"])
        self.test_num_nodes = _count_nodes(self.masks["test"])

        compress_dims = list(map(int, args.compress_dims.split(',')))
        layer_dropout = list(map(float, args.layer_dropout.split(',')))
        self.Net = Net(dataset,
                       args.hidden_dim1, compress_dims, rel_type, args.dataset_s,
                       dataset.motif_mats, args.mw_initializer,
                       args.att_act, args.motif_dropout, args.att_dropout,
                       args.hidden_dim2, args.kernel_initializer,
                       args.bias_initializer, layer_dropout, output_dim).to(self.device)

        self.W = {k: v for k, v in self.Net.named_parameters()}
        self.dW = {k: torch.zeros_like(v) for k, v in self.W.items()}
        self.opt = torch.optim.Adam(self.Net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # alignment / teacher storage
        self.mu_star: torch.Tensor | None = None  # [M,C,d]
        self.align_w_m: torch.Tensor | None = None  # [M]
        self.mu_out: torch.Tensor | None = None  # [M,C,d]
        self.var_out: torch.Tensor | None = None  # [M,C] or None
        self.mu_out_pairwise: Dict[int, torch.Tensor] = {}  # nb -> [M,C,d]
        self.var_out_pairwise: Dict[int, torch.Tensor | None] = {}
        self.edge_msgs: Dict[int, Dict[str, torch.Tensor]] | None = None  # nb -> {'recv_local_idx','mu_edge','n_edge'}

        self.local_motif_counts: np.ndarray | None = None
        self.global_motif_counts: np.ndarray | None = None

        # boundary/iso masks fallback
        N = self.dataset.x.size(0)
        if not hasattr(self.dataset, "boundary_mask"):
            self.dataset.boundary_mask = torch.zeros(N, dtype=torch.bool, device=self.device)
        if not hasattr(self.dataset, "iso_mask"):
            try:
                import dgl
                deg_local = dgl.to_homogeneous(self.dataset.g).in_degrees().to(self.device)
                if hasattr(self.dataset, "deg_global"):
                    deg_global = self.dataset.deg_global.to(self.device)
                    self.dataset.iso_mask = (deg_local == 0) & (deg_global > 0)
                else:
                    self.dataset.iso_mask = torch.zeros(N, dtype=torch.bool, device=self.device)
            except Exception:
                self.dataset.iso_mask = torch.zeros(N, dtype=torch.bool, device=self.device)

    # ---------- helpers ----------
    def _infer_M_d(self, feat: torch.Tensor):
        D = feat.size(1)
        if getattr(self, "motif_mats", None) is not None:
            M = len(self.motif_mats)
        else:
            # fallback: common 13 motifs
            M = getattr(self.args, "num_motifs", 13)
        d = D // M
        return M, d

    # ---------- set inputs from server ----------
    def set_alignment_targets(self, mu_star_np, align_w_m_np):
        self.mu_star = torch.tensor(mu_star_np, dtype=torch.float32,
                                    device=self.device) if mu_star_np is not None else None
        self.align_w_m = torch.tensor(align_w_m_np, dtype=torch.float32,
                                      device=self.device) if align_w_m_np is not None else None

    def set_boundary_messages_pairwise(self, mu_out_dict_np, var_out_dict_np=None):
        self.mu_out_pairwise = {int(k): torch.tensor(v, dtype=torch.float32, device=self.device)
                                for k, v in (mu_out_dict_np or {}).items()}
        if var_out_dict_np is None:
            self.var_out_pairwise = {int(k): None for k in self.mu_out_pairwise.keys()}
        else:
            self.var_out_pairwise = {
                int(k): (torch.tensor(v, dtype=torch.float32, device=self.device) if v is not None else None)
                for k, v in var_out_dict_np.items()
            }

    def set_boundary_message(self, mu_out_np, var_out_np=None):
        self.mu_out = torch.tensor(mu_out_np, dtype=torch.float32,
                                   device=self.device) if mu_out_np is not None else None
        self.var_out = torch.tensor(var_out_np, dtype=torch.float32,
                                    device=self.device) if var_out_np is not None else None

    def set_edge_messages(self, edge_msg_dict_np: Dict[int, Dict[str, np.ndarray]] | None):
        if not edge_msg_dict_np:
            self.edge_msgs = None
            return
        self.edge_msgs = {}
        for nb, pack in edge_msg_dict_np.items():
            self.edge_msgs[int(nb)] = {
                 'recv_local_idx': torch.tensor(pack['recv_local_idx'], dtype=torch.long, device=self.device),
                'mu_edge': torch.tensor(pack['mu_edge'], dtype=torch.float32, device=self.device),
                'n_edge': torch.tensor(pack['n_edge'], dtype=torch.float32, device=self.device),
                ### === 新增：解析预测的类别索引 === ###
                'pred_c': torch.tensor(pack['pred_c'], dtype=torch.long, device=self.device),
                'sender_motif_counts': torch.tensor(pack['sender_motif_counts'], dtype=torch.float32,
                                                    device=self.device)
            }

    # ---------- export stats/messages to server ----------
    @torch.no_grad()
    def export_stats_for_server(self, num_classes):
        return client_collect_motif_class_stats(self.Net, self.dataset, num_classes)

    @torch.no_grad()
    def export_boundary_stats_pairwise(self, num_classes):
        """Return dict[receiver_id] -> {'n':[M,C], 'sum':[M,C,d], 'sum_sq':[M,C]} for boundary nodes."""
        self.Net.eval()
        logits, feat = self.Net(self.dataset.g, self.dataset.x)
        N, D = feat.shape
        M, d = self._infer_M_d(feat)
        motif_embeds = feat.view(N, M, d)  # [N,M,d]
        C = int(num_classes)
        y_np = self.dataset.y.cpu().numpy()

        payload = {}
        for nb in getattr(self.dataset, "neighbor_clients", []):
            bmask = self.dataset.boundary_mask_per_neighbor[nb].cpu().numpy().astype(bool)
            n = np.zeros((M, C), dtype=np.int64)
            s = np.zeros((M, C, d), dtype=np.float32)
            ssq = np.zeros((M, C), dtype=np.float32)
            yb = y_np[bmask]
            Z = motif_embeds.detach().cpu().numpy()
            Zb = Z[bmask]  # [Nb,M,d]
            for m in range(M):
                Zm = Zb[:, m, :]
                for c in range(C):
                    idx = (yb == c)
                    if not np.any(idx): continue
                    Zc = Zm[idx]
                    n[m, c] = int(Zc.shape[0])
                    s[m, c] = Zc.sum(axis=0)
                    ssq[m, c] = float((Zc * Zc).sum())
            payload[int(nb)] = {'n': n, 'sum': s, 'sum_sq': ssq}
        return payload

    # =================================================================================
    # == MODIFIED FUNCTION ==
    # 以下函数已根据您的要求修改
    # =================================================================================
    @torch.no_grad()
    def export_edge_messages(self) -> Dict[int, Dict[str, Any]]:
        """
        为每个接收端 l，导出：(recv_local_idx, mu_edge, n_edge)
        mu_edge: [R,M,d]  —— 这是“对端接收节点 r 在 sender 侧的真实跨端邻居”
                           所对应的“最近的本地原型”的均值。
        n_edge : [R]
        """
        self.Net.eval()

        C = self.args.output_dim

        payload = self.export_stats_for_server(C)
        n_local = payload['n'].astype(np.float64)
        s_local = payload['sum'].astype(np.float64)

        # 2. 获取节点特征
        # 计算本地原型 (均值)
        n_safe = np.maximum(n_local, 1.0)
        mu_local_np = s_local / n_safe[..., None]
        MU_local = torch.tensor(mu_local_np, dtype=torch.float32, device=self.device)

        self.local_motif_counts = n_local.sum(axis=1)  # shape [M]

        # 2. 获取节点特征 (注意：仍然需要运行一次模型来获取最新的节点特征'feat')
        logits, feat = self.Net(self.dataset.g, self.dataset.x)
        N, D = feat.size()
        M, d = self._infer_M_d(feat)
        Z = feat.view(N, M, d)
        Zn = F.normalize(Z, p=2, dim=-1)
        # 检查并归一化本地原型

        if MU_local.size(0) != M:
            MU_local = MU_local[:M] if MU_local.size(0) > M else torch.cat([MU_local, torch.zeros(M - MU_local.size(0), *MU_local.shape[1:], device=self.device, dtype=MU_local.dtype)], dim=0)
        MU_local_n = F.normalize(MU_local, p=2, dim=-1)

        # 3. 为跨端邻居匹配最近的本地原型
        out = {}
        mapping = getattr(self.dataset, 'cross_edges_per_neighbor', {})
        for l_id, pack in (mapping or {}).items():
            idx_l_tensor = pack['recv_local_idx'].to(self.device)
            lists = pack['send_local_lists']
            R = len(lists)

            mu_edge = torch.zeros((R, M, d), dtype=torch.float32, device=self.device)
            n_edge = torch.zeros((R,), dtype=torch.int64, device=self.device)

            ### === 新增：用于存储预测的邻居类别索引 === ###
            pred_neighbor_c_indices = torch.zeros((R, M), dtype=torch.int64, device=self.device)

            for r_idx, send_list in enumerate(lists):
                if not send_list:
                    continue

                neighbor_indices = torch.tensor(send_list, dtype=torch.long, device=self.device)
                neighbor_feats_zn = Zn[neighbor_indices]

                # 计算邻居的平均特征 (mu_edge)，这一步是为发送原始特征，保持不变
                # 注意：这里我们用的是原始特征的平均值，而不是最近原型的平均值
                current_mu_edge = neighbor_feats_zn.mean(axis=0)  # [M, d]
                mu_edge[r_idx] = current_mu_edge
                n_edge[r_idx] = len(send_list)

                ### === 新增：发送端进行分类 === ###
                # 拿这个邻居平均特征，去和本地原型比较，找到最近的类别
                current_mu_edge_n = F.normalize(current_mu_edge, p=2, dim=-1)  # [M, d]

                # 比较相似性: [M, d] vs [M, C, d] -> [M, C]
                sims_mc = (current_mu_edge_n.unsqueeze(1) * MU_local_n).sum(dim=-1)

                # 找到每个模体最相似的本地类别索引
                pred_neighbor_c_indices[r_idx] = sims_mc.argmax(dim=1)  # [M]

            out[int(l_id)] = {
                'recv_local_idx': pack['recv_local_idx'].cpu().numpy(),
                'mu_edge': mu_edge.cpu().numpy(),
                'n_edge': n_edge.cpu().numpy(),
                ### === 新增：将预测的类别索引也打包发送 === ###
                'pred_c': pred_neighbor_c_indices.cpu().numpy(),
                'sender_motif_counts': self.local_motif_counts
            }
        return out

    # ---------- alignment loss ----------
    def compute_alignment_loss(self, motif_embeds, probs=None):
        """
        最近中心/Top-K 最近中心 的“cos hinge” 对齐（仅训练∧非边界∧度>thr）。
        motif_embeds: [N, M*d] 或 [N,M,d]
        """
        if self.mu_star is None or self.align_w_m is None:
            return torch.tensor(0.0, device=self.device)

        train_mask = self.masks["train"].to(self.device)
        boundary = getattr(self.dataset, "boundary_mask", torch.zeros_like(train_mask)).to(self.device)
        iso = getattr(self.dataset, "iso_mask", torch.zeros_like(train_mask)).to(self.device)

        # degree 过滤
        deg_local = getattr(self.dataset, "deg_local", None)
        if deg_local is None:
            try:
                import dgl
                deg_local = dgl.to_homogeneous(self.dataset.g).in_degrees().to(self.device)
            except Exception:
                deg_local = torch.zeros_like(train_mask, dtype=torch.long, device=self.device)

        deg_thr = int(getattr(self.args, "align_min_degree", 3))
        align_mask = train_mask & (~(boundary | iso)) & (deg_local > deg_thr)
        if align_mask.sum() == 0:
            return torch.tensor(0.0, device=self.device)

        Z = motif_embeds[align_mask]
        if Z.dim() == 2:
            M, d = self._infer_M_d(Z)
            Z = Z.view(-1, M, d)
        N_al, M, d = Z.shape

        Z = F.normalize(Z, p=2, dim=-1)
        MU = torch.as_tensor(self.mu_star, device=self.device, dtype=Z.dtype)
        if MU.size(0) != M:
            MU = MU[:M] if MU.size(0) > M else torch.cat(
                [MU, torch.zeros(M - MU.size(0), *MU.shape[1:], device=self.device, dtype=MU.dtype)], dim=0)
        MU = F.normalize(MU, p=2, dim=-1)

        aw = self.align_w_m.to(self.device).float()
        if aw.numel() != M:
            aw = aw[:M] if aw.numel() > M else torch.cat([aw, torch.ones(M - aw.numel(), device=self.device)], 0)
        aw = (aw / aw.mean().clamp(min=1e-8)).clamp(max=float(getattr(self.args, "align_w_cap", 2.0)))

        topk = int(getattr(self.args, 'align_nearest_topk', 1))
        tau = float(getattr(self.args, 'align_nearest_tau', 0.1))
        S = torch.einsum('nmd,mcd->nmc', Z, MU)  # [N_al,M,C_mu]

        if topk <= 1:
            idx = S.argmax(dim=2)  # [N_al,M]
            MU_exp = MU.unsqueeze(0).expand(N_al, -1, -1, -1)
            idx_exp = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, d)
            T = MU_exp.gather(2, idx_exp).squeeze(2)  # [N_al,M,d]
        else:
            K = min(topk, MU.size(1))
            vals, inds = S.topk(k=K, dim=2)
            Wk = F.softmax(vals / max(tau, 1e-6), dim=2)  # [N_al,M,K]
            MU_exp = MU.unsqueeze(0).expand(N_al, -1, -1, -1)
            inds_ex = inds.unsqueeze(-1).expand(-1, -1, -1, d)
            Csel = MU_exp.gather(2, inds_ex)  # [N_al,M,K,d]
            T = (Wk.unsqueeze(-1) * Csel).sum(dim=2)  # [N_al,M,d]

        T = F.normalize(T, p=2, dim=-1)
        sims = (Z * T).sum(dim=-1).clamp(-1.0, 1.0)  # [N_al,M]
        cos_thresh = float(getattr(self.args, "align_cos_thresh", 0.95))
        loss_nm = F.relu(cos_thresh - sims)  # [N_al,M]
        loss = (loss_nm.mean(dim=0) * aw).mean()
        return loss

    # ---------- ghost routing helpers ----------
    def _nearest_centers_ghost(self, Zn, MU, aw, topk=1, tau=0.1, var_mc=None, add_noise=False, var_cap=1.0):
        """
        Zn: [N,M,d] (normalized)
        MU: [M,C,d] (normalized)
        aw: [M]
        return: [N,M,d]
        """
        S = torch.einsum('nmd,mcd->nmc', Zn, MU)  # [N,M,C]
        if topk <= 1:
            idx = S.argmax(dim=2)  # [N,M]
            MU_exp = MU.unsqueeze(0).expand(Zn.size(0), -1, -1, -1)  # [N,M,C,d]
            idx_exp = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, Zn.size(-1))
            T = MU_exp.gather(2, idx_exp).squeeze(2)  # [N,M,d]
        else:
            K = min(topk, MU.size(1))
            vals, inds = S.topk(k=K, dim=2)  # [N,M,K]
            Wk = F.softmax(vals / max(tau, 1e-6), dim=2)  # [N,M,K]
            MU_exp = MU.unsqueeze(0).expand(Zn.size(0), -1, -1, -1)  # [N,M,C,d]
            inds_ex = inds.unsqueeze(-1).expand(-1, -1, -1, Zn.size(-1))  # [N,M,K,d]
            Csel = MU_exp.gather(2, inds_ex)  # [N,M,K,d]
            T = (Wk.unsqueeze(-1) * Csel).sum(dim=2)  # [N,M,d]

        ghost = aw.view(1, -1, 1) * T
        if add_noise and var_mc is not None:
            # 合成每节点每模体方差 Var_nm = Σ_c var[m,c] * p_max(m,c) 的近似
            var = torch.clamp(var_mc, min=1e-8, max=var_cap)  # [M,C]
            pmax = S.softmax(dim=2).max(dim=2).values  # [N,M]
            Var_nm = torch.einsum('mc,nm->nm', var, pmax)  # [N,M]
            ghost = ghost + Var_nm.sqrt().unsqueeze(-1) * torch.randn_like(ghost)
        return ghost

    def _ghost_from_neighbor_mean(self, Zn, MU_nb, aw):
        """
        按“邻居均值中心”路由，贴近跨端邻居相似性。
        MU_nb: [M,C,d] -> 先均值为 [M,d]
        """
        MU_mean = MU_nb.mean(dim=1)  # [M,d]
        MU_mean = F.normalize(MU_mean, p=2, dim=-1)
        sim_nm = (Zn * MU_mean.unsqueeze(0)).sum(dim=-1).clamp(min=0.0)  # [N,M]
        ghost = aw.view(1, -1, 1) * sim_nm.unsqueeze(-1) * MU_mean.unsqueeze(0)
        return ghost

    ### === 新增：用于接收和存储 Motif 计数 === ###
    def set_global_motif_counts(self, counts: np.ndarray):
        self.global_motif_counts = counts

    # ---------- train / eval ----------
    def local_update(self):
        for i in range(self.args.num_runs):
            self.Net.train()
            self.opt.zero_grad()

            train_mask = self.masks["train"].to(self.device)
            res_logp_base, feat = self.Net(self.dataset.g, self.dataset.x)  # feat:[N,M*d]
            N, D = feat.size()
            M, d = self._infer_M_d(feat)
            Z = feat.view(N, M, d)
            Zn = F.normalize(Z, p=2, dim=-1)
            y = self.dataset.y

            halo_scale = float(getattr(self.args, 'halo_scale', 0.5))
            iso_boost = float(getattr(self.args, 'iso_boost', 1.0))
            ghost_blend = float(getattr(self.args, 'ghost_blend', 1.0))

            boundary_masks = getattr(self.dataset, 'boundary_mask_per_neighbor', {})
            pairwise_keys = sorted(list(getattr(self, 'mu_out_pairwise', {}) or {}))

            # will build feat_injected
            feat_injected = feat
            kd_loss = torch.tensor(0.0, device=self.device)
            used_any = False
            inject_any_mask = torch.zeros(N, dtype=torch.bool, device=self.device)

            # --- 1) per-edge 优先：按真实跨端邻居聚合，再与 mu* 做先验混合 ---
            if getattr(self, 'edge_msgs', None) and (self.mu_star is not None):
                mu_star_n = F.normalize(self.mu_star, p=2, dim=-1)
                deg_cross = torch.zeros(N, device=self.device)
                ghost_num = torch.zeros_like(feat)
                ghost_den = torch.zeros(N, 1, device=self.device)
                global_motif_counts_th = torch.from_numpy(self.global_motif_counts).to(self.device)
                for nb, pack in self.edge_msgs.items():
                    idx_r = pack['recv_local_idx'].to(self.device)
                    mu_edge = pack['mu_edge']
                    n_edge = pack['n_edge']
                    ### === 新增：获取发送端预测的类别索引 === ###
                    pred_c = pack['pred_c']  # [R, M]
                    sender_motif_counts = pack['sender_motif_counts']  # [M]
                    deg_cross.scatter_add_(0, idx_r, n_edge)

                    if idx_r.numel() == 0: continue

                    mu_edge_n = F.normalize(mu_edge, p=2, dim=-1)  # [R, M, d]

                    # ================================================================
                    # == 以下是实现您的新方案：直接查找 ==
                    # ================================================================

                    # 不再需要进行相似性搜索了，因为发送端已经告诉我们该用哪个类别 (pred_c)

                    # 步骤: 直接根据 pred_c 从全局原型 mu_star_n 中提取对应的原型
                    T_r = torch.zeros_like(mu_edge_n)  # [R, M, d]
                    for m in range(M):
                        # 获取模体 m 对应的所有接收节点的类别索引
                        indices_m = pred_c[:, m]  # [R]
                        # 获取模体 m 对应的全局原型库
                        prototypes_m = mu_star_n[m]  # [C, d]
                        # 直接根据索引查找，构建 T_r
                        T_r[:, m, :] = prototypes_m[indices_m]

                    # --- 后续的融合步骤保持不变 ---
                    alpha_m = sender_motif_counts / global_motif_counts_th.clamp(min=1.0)
                    # clamp(0,1) 保证是有效比例, unsqueeze 方便后续广播
                    alpha = alpha_m.clamp(0, 1).unsqueeze(0).unsqueeze(-1)  # -> shape [1, M, 1]
                    ghost_r = alpha * mu_edge_n + (1 - alpha) * T_r # [R,M,d]


                    ghost_feat_r = ghost_r.reshape(len(idx_r), -1)  # [R,M*d]

                    boundary_mask_nb = boundary_masks.get(nb, None)
                    boundary_mask_nb = boundary_mask_nb.to(self.device) if boundary_mask_nb is not None else torch.zeros(N,
                                                                                                                         dtype=torch.bool,
                                                                                                                         device=self.device)
                    iso_mask = self.dataset.iso_mask.to(self.device)

                    gamma = torch.zeros(N, device=self.device)
                    gamma[boundary_mask_nb] = halo_scale
                    gamma[iso_mask & boundary_mask_nb] = halo_scale * (1.0 + iso_boost)

                    ghost_num[idx_r] += gamma[idx_r].unsqueeze(1) * ghost_feat_r
                    ghost_den[idx_r] += gamma[idx_r].unsqueeze(1)
                    inject_any_mask[idx_r] |= (gamma[idx_r] > 0)
                    used_any = True

                if used_any:
                    ghost_feat = ghost_num / ghost_den.clamp_min(1e-8)  # [N,M*d]
                    deg_local = self.dataset.g.in_degrees()
                    # 为了防止除以0 (对于完全孤立的节点 deg_local + deg_cross = 0)
                    total_deg = deg_local + deg_cross
                    denominator = total_deg.clamp(min=1e-6)

                    # 根据您的公式计算权重
                    # w_self: 自身特征的权重，本地连接越多，越相信自己
                    w_self = deg_local / denominator
                    w_ghost = 1.0 - w_self
                    # 2. 找出需要注入的节点
                    inject_mask = (ghost_den > 0).squeeze()

                    # 3. 先计算出只在边界节点上需要用到的“混合特征”
                    # 注意这里我们只对需要的部分进行计算，保持高效
                    blended_features_part = (
                            w_self[inject_mask].unsqueeze(1) * feat[inject_mask] +
                            w_ghost[inject_mask].unsqueeze(1) * ghost_feat[inject_mask]
                    )

                    # 4. 使用 torch.where 安全地构建新的 feat_injected
                    # torch.where(condition, x, y) 的意思是：
                    # 在 condition 为 True 的位置，选择 x 的元素；否则，选择 y 的元素。
                    # 这会创建一个全新的张量，而不是在原地修改。

                    # 我们需要将 inject_mask 扩展到与特征矩阵相同的维度
                    condition_mask = inject_mask.unsqueeze(1).expand_as(feat)

                    # 创建一个与 feat 形状相同的完整“混合特征”张量
                    # 非边界位置的值无关紧要，因为它们不会被选中
                    blended_features_full = torch.zeros_like(feat)
                    blended_features_full[inject_mask] = blended_features_part

                    feat_injected = torch.where(
                        condition_mask,
                        blended_features_full,
                        feat  # 对于非边界节点，直接使用原始的 feat
                    )
                    ### === 修改结束 === ###

                    ### === 新方案实现结束 === ###

                    if getattr(self.args, 'use_kd', 1) and inject_any_mask.any():
                        kd_T = float(getattr(self.args, 'kd_T', 2.0))
                        logits_inj = self.Net.dense(feat_injected)
                        teacher = self.Net.dense(ghost_feat).detach()
                        student = (logits_inj[inject_any_mask] / kd_T).log_softmax(dim=1)
                        tprob = (teacher[inject_any_mask] / kd_T).softmax(dim=1)
                        kd_loss = kd_loss + F.kl_div(student, tprob, reduction='batchmean') * (kd_T * kd_T)

            # --- 2) pairwise 类中心 / 邻居均值中心 ---
            elif len(pairwise_keys) > 0 and (self.align_w_m is not None):
                aw = self.align_w_m.to(self.device).float()
                if aw.numel() != M:
                    aw = aw[:M] if aw.numel() > M else torch.cat([aw, torch.ones(M - aw.numel(), device=self.device)], 0)

                topk = int(getattr(self.args, 'align_nearest_topk', 1))
                tau = float(getattr(self.args, 'align_nearest_tau', 0.1))
                add_noise = bool(getattr(self.args, 'sample_ghost', False))
                var_cap = float(getattr(self.args, 'ghost_var_cap', 1.0))
                route_mode = str(getattr(self.args, 'ghost_route', 'center'))

                ghost_num = torch.zeros_like(feat)
                ghost_den = torch.zeros(N, 1, device=self.device)

                for nb in pairwise_keys:
                    MU_nb = self.mu_out_pairwise[nb]  # [M,C,d]
                    if MU_nb is None: continue
                    var_nb = self.var_out_pairwise.get(nb, None)
                    MU_n = F.normalize(MU_nb, p=2, dim=-1)

                    if route_mode == 'neighbor_mean':
                        ghost_per_m = self._ghost_from_neighbor_mean(Zn, MU_n, aw)  # [N,M,d]
                    else:
                        ghost_per_m = self._nearest_centers_ghost(Zn, MU_n, aw, topk=topk, tau=tau, var_mc=var_nb,
                                                                  add_noise=add_noise, var_cap=var_cap)  # [N,M,d]
                    ghost_feat_nb = ghost_per_m.reshape(N, -1)

                    boundary_mask_nb = boundary_masks.get(nb, None)
                    if boundary_mask_nb is None: continue
                    boundary_mask_nb = boundary_mask_nb.to(self.device)
                    iso_mask = self.dataset.iso_mask.to(self.device)

                    gamma = torch.zeros(N, device=self.device)
                    gamma[boundary_mask_nb] = halo_scale
                    gamma[iso_mask & boundary_mask_nb] = halo_scale * (1.0 + iso_boost)

                    ghost_num += gamma.unsqueeze(1) * ghost_feat_nb
                    ghost_den += gamma.unsqueeze(1)
                    inject_any_mask |= (gamma > 0)
                    used_any = True

                if used_any:
                    ghost_feat = ghost_num / ghost_den.clamp_min(1e-8)
                    feat_injected = feat + ghost_blend * ghost_feat

                    if getattr(self.args, 'use_kd', 1) and inject_any_mask.any():
                        kd_T = float(getattr(self.args, 'kd_T', 2.0))
                        logits_inj = self.Net.dense(feat_injected)
                        teacher = self.Net.dense(ghost_feat).detach()
                        student = (logits_inj[inject_any_mask] / kd_T).log_softmax(dim=1)
                        tprob = (teacher[inject_any_mask] / kd_T).softmax(dim=1)
                        kd_loss = kd_loss + F.kl_div(student, tprob, reduction='batchmean') * (kd_T * kd_T)

            # --- 3) 全局中心 ---
            elif (self.mu_out is not None) and (self.align_w_m is not None):
                aw = self.align_w_m.to(self.device).float()
                if aw.numel() != M:
                    aw = aw[:M] if aw.numel() > M else torch.cat([aw, torch.ones(M - aw.numel(), device=self.device)], 0)

                topk = int(getattr(self.args, 'align_nearest_topk', 1))
                tau = float(getattr(self.args, 'align_nearest_tau', 0.1))
                add_noise = bool(getattr(self.args, 'sample_ghost', False))
                var_cap = float(getattr(self.args, 'ghost_var_cap', 1.0))

                MU = F.normalize(self.mu_out, p=2, dim=-1)
                ghost_per_m = self._nearest_centers_ghost(Zn, MU, aw, topk=topk, tau=tau, var_mc=self.var_out,
                                                          add_noise=add_noise, var_cap=var_cap)
                ghost_feat = ghost_per_m.reshape(N, -1)

                boundary_mask = self.dataset.boundary_mask.to(self.device)
                iso_mask = self.dataset.iso_mask.to(self.device)
                gamma = torch.zeros(N, device=self.device)
                gamma[boundary_mask] = halo_scale
                gamma[iso_mask] = halo_scale * (1.0 + iso_boost)
                inject_any_mask = (gamma > 0)

                feat_injected = feat + ghost_blend * (gamma.unsqueeze(1) * ghost_feat)

                if getattr(self.args, 'use_kd', 1) and inject_any_mask.any():
                    kd_T = float(getattr(self.args, 'kd_T', 2.0))
                    logits_inj = self.Net.dense(feat_injected)
                    teacher = self.Net.dense(ghost_feat).detach()
                    student = (logits_inj[inject_any_mask] / kd_T).log_softmax(dim=1)
                    tprob = (teacher[inject_any_mask] / kd_T).softmax(dim=1)
                    kd_loss = kd_loss + F.kl_div(student, tprob, reduction='batchmean') * (kd_T * kd_T)

            # ---- logits for CE ----
            if used_any:
                logits_inj = self.Net.dense(feat_injected)
                res_logp = logits_inj.log_softmax(dim=1)
            else:
                res_logp = res_logp_base

            # losses
            ce = F.nll_loss(res_logp[train_mask], y[train_mask].long())
            # ce = F.cross_entropy(res_logp[train_mask], y[train_mask])
            align_loss = self.compute_alignment_loss(Z) if float(
                getattr(self.args, "lambda_align", 0.0)) > 0 else torch.tensor(0.0, device=self.device)
            loss = ce + float(getattr(self.args, "kd_lambda", 0.05)) * kd_loss + float(
                getattr(self.args, "lambda_align", 0.0)) * align_loss

            loss.backward()
            self.opt.step()
            self.W = {k: v for k, v in self.Net.named_parameters()}

    def stats(self, eval_with_injection: bool = False):
        self.Net.eval()
        with torch.no_grad():
            res_logp_base, feat = self.Net(self.dataset.g, self.dataset.x)

            N, D = feat.size()
            M, d = self._infer_M_d(feat)
            Z = feat.view(N, M, d)



            halo_scale = float(getattr(self.args, 'halo_scale', 0.5))
            iso_boost = float(getattr(self.args, 'iso_boost', 1.0))

            boundary_masks = getattr(self.dataset, 'boundary_mask_per_neighbor', {})

            # will build feat_injected
            feat_injected = feat
            used_any = False
            inject_any_mask = torch.zeros(N, dtype=torch.bool, device=self.device)

            # --- 1) per-edge 优先：按真实跨端邻居聚合，再与 mu* 做先验混合 ---
            if getattr(self, 'edge_msgs', None) and (self.mu_star is not None):
                mu_star_n = F.normalize(self.mu_star, p=2, dim=-1)
                deg_cross = torch.zeros(N, device=self.device)
                ghost_num = torch.zeros_like(feat)
                ghost_den = torch.zeros(N, 1, device=self.device)
                global_motif_counts_th = torch.from_numpy(self.global_motif_counts).to(self.device)
                for nb, pack in self.edge_msgs.items():
                    idx_r = pack['recv_local_idx'].to(self.device)
                    mu_edge = pack['mu_edge']
                    n_edge = pack['n_edge']
                    ### === 新增：获取发送端预测的类别索引 === ###
                    pred_c = pack['pred_c']  # [R, M]
                    sender_motif_counts = pack['sender_motif_counts']  # [M]
                    deg_cross.scatter_add_(0, idx_r, n_edge)

                    if idx_r.numel() == 0: continue

                    mu_edge_n = F.normalize(mu_edge, p=2, dim=-1)  # [R, M, d]

                    # ================================================================
                    # == 以下是实现您的新方案：直接查找 ==
                    # ================================================================

                    # 不再需要进行相似性搜索了，因为发送端已经告诉我们该用哪个类别 (pred_c)

                    # 步骤: 直接根据 pred_c 从全局原型 mu_star_n 中提取对应的原型
                    T_r = torch.zeros_like(mu_edge_n)  # [R, M, d]
                    for m in range(M):
                        # 获取模体 m 对应的所有接收节点的类别索引
                        indices_m = pred_c[:, m]  # [R]
                        # 获取模体 m 对应的全局原型库
                        prototypes_m = mu_star_n[m]  # [C, d]
                        # 直接根据索引查找，构建 T_r
                        T_r[:, m, :] = prototypes_m[indices_m]

                    # --- 后续的融合步骤保持不变 ---
                    alpha_m = sender_motif_counts / global_motif_counts_th.clamp(min=1.0)
                    # clamp(0,1) 保证是有效比例, unsqueeze 方便后续广播
                    alpha = alpha_m.clamp(0, 1).unsqueeze(0).unsqueeze(-1)  # -> shape [1, M, 1]
                    ghost_r = alpha * mu_edge_n + (1 - alpha) * T_r  # [R,M,d]

                    ghost_feat_r = ghost_r.reshape(len(idx_r), -1)  # [R,M*d]

                    boundary_mask_nb = boundary_masks.get(nb, None)
                    boundary_mask_nb = boundary_mask_nb.to(
                        self.device) if boundary_mask_nb is not None else torch.zeros(N,
                                                                                      dtype=torch.bool,
                                                                                      device=self.device)
                    iso_mask = self.dataset.iso_mask.to(self.device)

                    gamma = torch.zeros(N, device=self.device)
                    gamma[boundary_mask_nb] = halo_scale
                    gamma[iso_mask & boundary_mask_nb] = halo_scale * (1.0 + iso_boost)

                    ghost_num[idx_r] += gamma[idx_r].unsqueeze(1) * ghost_feat_r
                    ghost_den[idx_r] += gamma[idx_r].unsqueeze(1)
                    inject_any_mask[idx_r] |= (gamma[idx_r] > 0)
                    used_any = True

                if used_any:
                    ghost_feat = ghost_num / ghost_den.clamp_min(1e-8)  # [N,M*d]
                    deg_local = self.dataset.g.in_degrees()
                    # 为了防止除以0 (对于完全孤立的节点 deg_local + deg_cross = 0)
                    total_deg = deg_local + deg_cross
                    denominator = total_deg.clamp(min=1e-6)

                    # 根据您的公式计算权重
                    # w_self: 自身特征的权重，本地连接越多，越相信自己
                    w_self = deg_local / denominator

                    # w_ghost: 外部特征的权重，跨端连接越多，越依赖外部信息
                    w_ghost = 1.0 - w_self  # 保证两者相加为1

                    # 2. 找出需要注入的节点
                    inject_mask = (ghost_den > 0).squeeze()

                    # 3. 先计算出只在边界节点上需要用到的“混合特征”
                    # 注意这里我们只对需要的部分进行计算，保持高效
                    blended_features_part = (
                            w_self[inject_mask].unsqueeze(1) * feat[inject_mask] +
                            w_ghost[inject_mask].unsqueeze(1) * ghost_feat[inject_mask]
                    )

                    # 4. 使用 torch.where 安全地构建新的 feat_injected
                    # torch.where(condition, x, y) 的意思是：
                    # 在 condition 为 True 的位置，选择 x 的元素；否则，选择 y 的元素。
                    # 这会创建一个全新的张量，而不是在原地修改。

                    # 我们需要将 inject_mask 扩展到与特征矩阵相同的维度
                    condition_mask = inject_mask.unsqueeze(1).expand_as(feat)

                    # 创建一个与 feat 形状相同的完整“混合特征”张量
                    # 非边界位置的值无关紧要，因为它们不会被选中
                    blended_features_full = torch.zeros_like(feat)
                    blended_features_full[inject_mask] = blended_features_part

                    feat_injected = torch.where(
                        condition_mask,
                        blended_features_full,
                        feat  # 对于非边界节点，直接使用原始的 feat
                    )
                   ### === 修改结束 === ###
            if used_any:
                logits_inj = self.Net.dense(feat_injected)
                res_logp = logits_inj.log_softmax(dim=1)
            else:
                res_logp = res_logp_base

            val_mask = self.masks["val"]
            test_mask = self.masks["test"]
            train_mask = self.masks["train"]
            loss = F.nll_loss(res_logp[train_mask], self.dataset.y[train_mask].long())
            val_loss = F.nll_loss(res_logp[val_mask], self.dataset.y[val_mask].long())
            acc_tr = self.accuracy(res_logp[train_mask], self.dataset.y[train_mask])
            acc_va = self.accuracy(res_logp[val_mask], self.dataset.y[val_mask])
            acc_te = self.accuracy(res_logp[test_mask], self.dataset.y[test_mask])
            return loss, val_loss, acc_tr, acc_va, acc_te, self.train_num_nodes, self.val_num_nodes, self.test_num_nodes

    @staticmethod
    def accuracy(logp, labels):
        pred = logp.max(1)[1].type_as(labels)
        correct = pred.eq(labels).double().sum()
        return (correct / len(labels)).item()

    def update_params(self, global_weights):
        for k in self.W.keys():
            self.W[k].data = global_weights[k].data.clone()

    def state_dict(self):
        return self.Net.state_dict()