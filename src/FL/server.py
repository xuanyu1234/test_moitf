from __future__ import annotations
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List

from src.model.base import Net
from src.metrics import (
    server_build_global_prototypes,
    server_compute_within_scatter_about_global,
    server_build_weights,
)


def m_index(name: str):
    # 从参数名中解析 motif 索引（用于 per-motif 加权聚合）
    # 例如 "...motif_weights.3.weight" -> 3
    if 'motif_weights.' in name:
        return int(name.split('motif_weights.')[1].split('.')[0])
    if 'motif_biases.' in name:
        return int(name.split('motif_biases.')[1].split('.')[0])
    return None


class Server:
    def __init__(self, dataset, rel_type, args, client_list, output_dim):
        self.args = args
        self.client_list = client_list
        self.device = args.device

        compress_dims = list(map(int, args.compress_dims.split(',')))
        layer_dropout = list(map(float, args.layer_dropout.split(',')))
        self.Net = Net(dataset,
                       args.hidden_dim1, compress_dims, rel_type, args.dataset_s,
                       dataset.motif_mats, args.mw_initializer,
                       args.att_act, args.motif_dropout, args.att_dropout,
                       args.hidden_dim2, args.kernel_initializer,
                       args.bias_initializer, layer_dropout, output_dim).to(self.device)
        self.W = {k: v for k, v in self.Net.named_parameters()}

        # storage
        self.mu_star: np.ndarray | None = None                  # [M,C,d]
        self.w_km_align: np.ndarray | None = None               # [K,M]
        self.mu_out_per_client_pairwise: Dict[int, Dict[int, np.ndarray]] | None = None
        self.var_out_per_client_pairwise: Dict[int, Dict[int, np.ndarray]] | None = None
        self.mu_out_per_client: Dict[int, np.ndarray] | None = None
        self.var_out_per_client: Dict[int, np.ndarray] | None = None

        # per-edge messages（sender k -> receiver l）
        self.edge_msgs_to_receiver: Dict[int, Dict[int, Dict[str, Any]]] | None = None
        self.edge_msgs_ema: Dict[int, Dict[int, Dict[str, Any]]] | None = None
        self.global_motif_counts: np.ndarray | None = None # ### 新增: 存储全局 motif 统计
    # -------- distribute --------
    def distribute_model(self, use_pairwise: bool = False):
        global_dict = self.W
        for idx, client in enumerate(self.client_list):
            # 模型参数下发
            sd = client.Net.state_dict()
            for k in global_dict.keys():
                sd[k] = global_dict[k].clone()
            client.Net.load_state_dict(sd)

            # 对齐目标与模体权重（若有）
            if self.mu_star is not None and self.w_km_align is not None:
                if idx < self.w_km_align.shape[0]:
                    align_w = self.w_km_align[idx]   # [M]
                else:
                    align_w = np.ones(self.mu_star.shape[0], dtype=np.float32)
                client.set_alignment_targets(self.mu_star, align_w)
            elif self.mu_star is not None:
                client.set_alignment_targets(self.mu_star, np.ones(self.mu_star.shape[0], dtype=np.float32))

            ### === 新增：下发客户端专属的聚合权重 === ###
            if self.global_motif_counts is not None:
                client.set_global_motif_counts(self.global_motif_counts)

            # pairwise / global 边界统计下发
            cid = getattr(client, 'client_id', idx)
            if use_pairwise and self.mu_out_per_client_pairwise is not None and cid in self.mu_out_per_client_pairwise:
                mu_dict = self.mu_out_per_client_pairwise[cid]
                var_dict = self.var_out_per_client_pairwise[cid] if (self.var_out_per_client_pairwise and cid in self.var_out_per_client_pairwise) else None
                client.set_boundary_messages_pairwise(mu_dict, var_dict)
            elif self.mu_out_per_client is not None and cid in self.mu_out_per_client:
                client.set_boundary_message(self.mu_out_per_client[cid],
                                            self.var_out_per_client.get(cid, None) if self.var_out_per_client else None)
            elif self.mu_star is not None:
                client.set_boundary_message(self.mu_star, None)  # fallback: 用全局原型

            # per-edge 消息下发
            if self.edge_msgs_to_receiver is not None and cid in self.edge_msgs_to_receiver:
                client.set_edge_messages(self.edge_msgs_to_receiver[cid])
            else:
                client.set_edge_messages(None)

    # -------- aggregation --------
    def is_agg_param(self, name: str) -> bool:
        return True

    def aggregate(self, client_models: List):
        K = len(client_models)
        total_size = sum(c.train_num_nodes for c in client_models)
        global_dict = self.W


        # 1) 计算对齐/统计权重（若使用对齐）
        use_align = float(getattr(self.args, 'lambda_align', 0.0)) > 0.0
        if not use_align:
            # FedAvg （按训练样本数加权）
            agg = {k: torch.zeros_like(v) for k, v in global_dict.items()}
            for c in client_models:
                w = c.train_num_nodes / total_size
                sd = c.state_dict()
                for name in global_dict.keys():
                    agg[name] += sd[name].float() * w
            for name in self.W.keys():
                self.W[name] = agg[name].clone()
        else:
            # 统计
            all_stats = [c.export_stats_for_server(self.args.output_dim ) for c in client_models]
            ### === 新增：计算并存储全局 Motif 数量 === ###
            # all_stats 中每个元素都有 'n' 键，形状为 [M, C]
            # 我们按类别维度求和，得到每个客户端的 per-motif 数量 [K, M]
            per_client_motif_counts = np.stack([stats['n'].sum(axis=1) for stats in all_stats])
            # 再按客户端维度求和，得到全局 per-motif 数量 [M]
            self.global_motif_counts = per_client_motif_counts.sum(axis=0)
            mu_star, n_all = server_build_global_prototypes(all_stats)  # np [M,C,d]
            self.mu_star = mu_star
            sw_list = server_compute_within_scatter_about_global(all_stats, mu_star)
            M = all_stats[0]['n'].shape[0]
            fisher_km = np.ones((K, M), dtype=np.float32)  # 若你有 Fisher 可替
            coverage_km = np.stack([st['coverage'] for st in all_stats], axis=0).astype(np.float32)
            w_km = server_build_weights(all_stats, sw_list, fisher_km, coverage_km, temperature=getattr(self.args, 'temp', 1.0))
            self.w_km_align = w_km  # 保存给 distribute 用作模体对齐权重
            w_k = np.zeros(K, dtype=np.float32)
            for c in client_models:
                w = c.train_num_nodes / total_size
                w_k[c.client_id] = w


            # self.w_k_agg = w_k
            #
            # 模型参数聚合（per-motif 参数用 w_km，其余用 w_k）
            agg = {k: torch.zeros_like(v) for k, v in global_dict.items()}
            client_sds = [c.state_dict() for c in client_models]
            for name in global_dict.keys():
                tensors = [sd[name].float() for sd in client_sds]
                m = m_index(name)
                if m is not None and 0 <= m < M:
                    weights = torch.tensor([w_km[k, m] for k in range(K)], dtype=torch.float32, device=tensors[0].device)
                else:
                    weights = torch.tensor(w_k, dtype=torch.float32, device=tensors[0].device)
                agg[name] = sum(w * t for w, t in zip(weights, tensors))

            for name in self.W.keys():
                self.W[name] = agg[name].clone()

        # 2) pairwise 边界统计：sender k -> receiver l
        all_payloads = []
        client_ids = [getattr(c, 'client_id', i) for i, c in enumerate(client_models)]
        for c in client_models:
            try:
                payload = c.export_boundary_stats_pairwise(self.args.output_dim )
            except Exception:
                payload = {}
            all_payloads.append(payload)

        mu_out_pairwise: Dict[int, Dict[int, np.ndarray]] = {}  # l -> {k -> [M,C,d]}
        var_out_pairwise: Dict[int, Dict[int, np.ndarray]] = {} # l -> {k -> [M,C]}
        b0 = float(getattr(self.args, 'mix_b0', 50.0))

        for k_idx, payload_k in enumerate(all_payloads):
            k_id = client_ids[k_idx]
            for l_id, st in payload_k.items():
                n   = st['n'].astype(np.float64)     # [M,C]
                s   = st['sum'].astype(np.float64)   # [M,C,d]
                ssq = st['sum_sq'].astype(np.float64)# [M,C]

                M_, C_ = n.shape
                d_ = s.shape[-1]
                n_safe = np.maximum(n, 1.0)
                mu = (s / n_safe[..., None]).astype(np.float32)                       # [M,C,d]
                var = np.maximum(0.0, (ssq / n_safe) - (mu ** 2).sum(axis=-1)).astype(np.float32)  # [M,C]

                # 混全局原型：beta = n/(n+b0)
                if self.mu_star is not None:
                    beta = (n / (n + b0)).astype(np.float32)                          # [M,C]
                    mu_mix = beta[..., None] * mu + (1.0 - beta[..., None]) * self.mu_star.astype(np.float32)[:M_, :C_, :]
                else:
                    mu_mix = mu

                mu_out_pairwise.setdefault(int(l_id), {})[int(k_id)] = mu_mix
                var_out_pairwise.setdefault(int(l_id), {})[int(k_id)] = var

        # EMA 平滑（可选）
        mom = float(getattr(self.args, 'pairwise_mu_ema', 0.0))
        if mom > 0:
            if not hasattr(self, 'mu_out_pairwise_ema') or self.mu_out_pairwise is None:
                self.mu_out_pairwise_ema = mu_out_pairwise
                self.var_out_pairwise_ema = var_out_pairwise
            else:
                for l in mu_out_pairwise:
                    for k in mu_out_pairwise[l]:
                        if l not in self.mu_out_pairwise_ema: self.mu_out_pairwise_ema[l] = {}
                        if k not in self.mu_out_pairwise_ema[l]:
                            self.mu_out_pairwise_ema[l][k] = mu_out_pairwise[l][k]
                            self.var_out_pairwise_ema[l][k] = var_out_pairwise[l][k]
                        else:
                            self.mu_out_pairwise_ema[l][k] = mom * self.mu_out_pairwise_ema[l][k] + (1 - mom) * mu_out_pairwise[l][k]
                            self.var_out_pairwise_ema[l][k] = mom * self.var_out_pairwise_ema[l][k] + (1 - mom) * var_out_pairwise[l][k]
            self.mu_out_per_client_pairwise = self.mu_out_pairwise_ema
            self.var_out_per_client_pairwise = self.var_out_pairwise_ema
        else:
            self.mu_out_per_client_pairwise = mu_out_pairwise if len(mu_out_pairwise) > 0 else None
            self.var_out_per_client_pairwise = var_out_pairwise if len(var_out_pairwise) > 0 else None

        # 若没有 pairwise，则回退到“每客户端一份”的 μ_out（可用 μ*）
        if self.mu_out_per_client_pairwise is None:
            if self.mu_star is not None:
                self.mu_out_per_client = {cid: self.mu_star for cid in client_ids}
                self.var_out_per_client = None

        # 3) per-edge 消息：sender k -> receiver l
        edge_msgs_all = []
        for c in client_models:

            edge_out = c.export_edge_messages()  # dict[l] -> {'recv_local_idx','mu_edge','n_edge'}

            edge_msgs_all.append(edge_out)

        edge_msgs_to_receiver: Dict[int, Dict[int, Dict[str, Any]]] = {}
        for k_idx, edge_out in enumerate(edge_msgs_all):
            k_id = client_ids[k_idx]
            for l_id, pack in edge_out.items():
                edge_msgs_to_receiver.setdefault(int(l_id), {})[int(k_id)] = pack

        # EMA（可选，和 pairwise 复用同一个 mom）
        if mom > 0:
            if self.edge_msgs_ema is None:
                self.edge_msgs_ema = edge_msgs_to_receiver
            else:
                for l_id, from_k in edge_msgs_to_receiver.items():
                    for k_id, pack in from_k.items():
                        old = self.edge_msgs_ema.get(l_id, {}).get(k_id, None)
                        if old is None:
                            self.edge_msgs_ema.setdefault(l_id, {})[k_id] = pack
                        else:
                            self.edge_msgs_ema[l_id][k_id]['mu_edge'] = mom * old['mu_edge'] + (1 - mom) * pack['mu_edge']
                            self.edge_msgs_ema[l_id][k_id]['n_edge']  = mom * old['n_edge']  + (1 - mom) * pack['n_edge']
                            self.edge_msgs_ema[l_id][k_id]['recv_local_idx'] = pack['recv_local_idx']
            self.edge_msgs_to_receiver = self.edge_msgs_ema
        else:
            self.edge_msgs_to_receiver = edge_msgs_to_receiver

    # -------- train loop --------
    def train(self, rounds: int):
        best_val_loss = 1e9
        best_test_acc = 0.0
        all_test_acc = []
        all_val_acc  = []
        logs = []

        for round in range(1, rounds + 1):
            client_models = []

            # distribute 上一轮老师
            self.distribute_model(use_pairwise=bool(getattr(self.args, 'use_pairwise', 1) and not getattr(self.args, 'ablate_pairwise', 0)))

            # local updates
            for client in self.client_list:
                client.local_update()
                client_models.append(client)

            # （可选：把评估放在 aggregate 前可避免 teacher shift，这里保持原逻辑在后）
            self.aggregate(client_models)

            self.distribute_model(use_pairwise=bool(
                getattr(self.args, 'use_pairwise', 1) and not getattr(self.args, 'ablate_pairwise', 0)))

            # evaluate
            loss_list, val_loss_list = [], []
            ntr_list, nva_list, nte_list = [], [], []
            ctr_list, cva_list, cte_list = [], [], []
            for client in self.client_list:
                loss, val_loss, acc_tr, acc_va, acc_te, ntr, nva, nte = client.stats()
                loss_list.append(float(loss)); val_loss_list.append(float(val_loss))
                ntr_list.append(ntr); nva_list.append(nva); nte_list.append(nte)
                ctr_list.append(acc_tr * ntr); cva_list.append(acc_va * nva); cte_list.append(acc_te * nte)

                print(f"Client {getattr(client, 'client_id', '?')}: train={acc_tr:.4f} val={acc_va:.4f} test={acc_te:.4f}")
                logs.append({
                    "round": round,
                    "train_loss": float(loss),
                    "val_loss": float(val_loss),
                    "acc_train": float(acc_tr),
                    "acc_val": float(acc_va),
                    "acc_test": float(acc_te),
                })

            total_tr = np.sum(ntr_list)
            total_va = np.sum(nva_list)
            total_te = np.sum(nte_list)
            train_loss = np.sum(loss_list) / len(ntr_list)
            val_loss   = np.sum(val_loss_list) / len(ntr_list)
            acc_train  = np.sum(ctr_list) / max(total_tr, 1)
            acc_val    = np.sum(cva_list) / max(total_va, 1)
            acc_test   = np.sum(cte_list) / max(total_te, 1)

            all_val_acc.append(acc_val)
            all_test_acc.append(acc_test)
            best_val_loss = min(best_val_loss, val_loss)
            best_test_acc = max(best_test_acc, acc_test)
            best_val_acc  = max(all_val_acc)

            print(f"Round {round:03d} | tr_loss {train_loss:.5f} | va_loss {val_loss:.5f} | acc_tr {acc_train:.4f} | acc_val {acc_val:.4f} | acc_test {acc_test:.4f}")

        return best_test_acc, best_val_acc, logs
