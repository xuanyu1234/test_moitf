import torch
import random
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix
from torch import Tensor
import community.community_louvain as community_louvain
from torch_geometric.data import Data
from src.utils import MotifCounter, normalize_adj, convert_sparse_matrix_to_th_sparse_tensor
import os.path as osp
from torch_geometric.utils import degree, to_scipy_sparse_matrix, to_networkx
import dgl


def init_structure_encoding(args, g, type_init):
    # print(f"Initializing structure encoding with type: {type_init}")
    # print(f"Graphs: {len(gs)}")
    # print(f"args: {args}")

    if type_init == 'rw':
        A = to_scipy_sparse_matrix(g.edge_index, num_nodes=g.num_nodes)
        D = (degree(g.edge_index[0], num_nodes=g.num_nodes) ** -1.0).numpy()
        Dinv = sp.diags(D)
        RW = A * Dinv
        M = RW
        SE_rw = [torch.from_numpy(M.diagonal()).float()]
        M_power = M
        for _ in range(args.n_rw - 1):
            M_power = M_power * M
            SE_rw.append(torch.from_numpy(M_power.diagonal()).float())
        SE_rw = torch.stack(SE_rw, dim=-1)
        g.stc_enc = SE_rw
        # print(f"Structure encoding added to graph {g} with dimensions: {SE_rw.size()}")

    elif type_init == 'dg':
        g_dg = (degree(g.edge_index[0], num_nodes=g.num_nodes)).numpy().clip(1, args.n_dg)
        SE_dg = torch.zeros([g.num_nodes, args.n_dg])
        for i in range(len(g_dg)):
            SE_dg[i, int(g_dg[i] - 1)] = 1
        g.stc_enc = SE_dg

    elif type_init == 'rw_dg':
        A = to_scipy_sparse_matrix(g.edge_index, num_nodes=g.num_nodes)
        D = (degree(g.edge_index[0], num_nodes=g.num_nodes) ** -1.0).numpy()
        Dinv = sp.diags(D)
        RW = A * Dinv
        M = RW
        SE_rw = [torch.from_numpy(M.diagonal()).float()]
        M_power = M
        for _ in range(args.n_rw - 1):
            M_power = M_power * M
            SE_rw.append(torch.from_numpy(M_power.diagonal()).float())
        SE_rw = torch.stack(SE_rw, dim=-1)
        g_dg = (degree(g.edge_index[0], num_nodes=g.num_nodes)).numpy().clip(1, args.n_dg)
        SE_dg = torch.zeros([g.num_nodes, args.n_dg])
        for i in range(len(g_dg)):
            SE_dg[i, int(g_dg[i] - 1)] = 1
        g.stc_enc = torch.cat([SE_rw, SE_dg], dim=1)

    return g


def idx_to_mask(index, size):
    mask = torch.zeros((size,), dtype=torch.bool)
    mask[index] = 1
    return mask


def louvain_partition(graph, num_clients):
    num_nodes = graph.number_of_nodes()
    partition = community_louvain.best_partition(graph)
    groups = []
    for key in partition.keys():
        if partition[key] not in groups:
            groups.append(partition[key])
    partition_groups = {group_i: [] for group_i in groups}
    for key in partition.keys():
        partition_groups[partition[key]].append(key)
    group_len_max = num_nodes // num_clients
    for group_i in groups:
        while len(partition_groups[group_i]) > group_len_max:
            long_group = list.copy(partition_groups[group_i])
            partition_groups[group_i] = list.copy(long_group[:group_len_max])
            new_grp_i = max(groups) + 1
            groups.append(new_grp_i)
            partition_groups[new_grp_i] = long_group[group_len_max:]
    len_list = []
    for group_i in groups:
        len_list.append(len(partition_groups[group_i]))
    len_dict = {}
    for i in range(len(groups)):
        len_dict[groups[i]] = len_list[i]
    sort_len_dict = {k: v for k, v in sorted(len_dict.items(), key=lambda item: item[1], reverse=True)}
    owner_node_ids = {owner_id: [] for owner_id in range(num_clients)}
    owner_nodes_len = num_nodes // num_clients
    owner_list = [i for i in range(num_clients)]
    owner_ind = 0
    for group_i in sort_len_dict.keys():
        while len(owner_node_ids[owner_list[owner_ind]]) > owner_nodes_len:
            owner_list.remove(owner_list[owner_ind])
            owner_ind = owner_ind % len(owner_list)
        k = 0
        while len(owner_node_ids[owner_list[owner_ind]]) + len(partition_groups[group_i]) > owner_nodes_len + 1:
            k += 1
            owner_ind = (owner_ind + 1) % len(owner_list)
            if k == len(owner_list):
                owner_node_ids[owner_list[owner_ind]] += partition_groups[group_i]
                break
        owner_node_ids[owner_list[owner_ind]] += partition_groups[group_i]
    node_dict = owner_node_ids
    return node_dict


def slice_motifs_for_client(motif_adjs_full, node_ids, to_device):
    """从全图 motif 列表切出客户端子矩阵，并在本地归一化后转 torch.sparse"""
    mats_local = []
    mats_local_raw = []
    node_ids = np.asarray(node_ids, dtype=np.int64)
    for M in motif_adjs_full:
        # 切 csr 子矩阵（诱导子图）
        sub = M.tocsr()[node_ids][:, node_ids]
        # 局部归一化（与你项目中 normalize_adj 定义一致）
        sub_norm = normalize_adj(sub)
        # 转成 torch 稀疏并放到设备
        mats_local.append(convert_sparse_matrix_to_th_sparse_tensor(sub_norm).to(to_device))
        mats_local_raw.append(sub)
    return mats_local, mats_local_raw


def data_partition(G, num_clients, train, val, test, partition, data_name, data_path, args):
    graph_nx = to_networkx(G, to_undirected=True)
    if partition == "Louvain":
        print("Conducting louvain graph partition...")
        node_dict = louvain_partition(graph=graph_nx, num_clients=num_clients)
    elif partition == "Metis":
        import metis
        print("Conducting metis graph partition...")
        node_dict = {}
        _, membership = metis.part_graph(graph_nx, num_clients)
        for client_id in range(num_clients):
            client_indices = np.where(np.array(membership) == client_id)[0]
            client_indices = list(client_indices)
            node_dict[client_id] = client_indices
    else:
        raise ValueError(f"No such partition method: '{partition}'.")

    # 注意：全局 motif 计算被注释掉了，当前逻辑是在每个客户端内独立计算 motif。
    # 如果需要基于全局 motif 切片，需要取消下面的注释。
    sp_mat = to_scipy_sparse_matrix(G.edge_index, num_nodes=G.num_nodes)
    # sp_mat = sp_mat + sp_mat.transpose()
    # sp_eye = sp.eye(G.x.shape[0], dtype=np.int32)
    # sp_mat = sp_mat + sp_eye
    mc = MotifCounter(data_name, [sp_mat], osp.join(data_path, data_name, 'processed'))
    motif_mats_full = mc.split_13motif_adjs()

    subgraph_list = construct_subgraph_dict_from_node_dict(
        G=G,
        num_clients=num_clients,
        node_dict=node_dict,
        graph_nx=graph_nx,
        train=train,
        val=val,
        test=test,
        dataset_s=data_name,
        data_path=data_path,
        args=args,
        motif_full=motif_mats_full# 如果使用全局 motif 则传入
    )
    return subgraph_list


def construct_subgraph_dict_from_node_dict(num_clients, node_dict, G, graph_nx, train, val, test, dataset_s, data_path,
                                           args, motif_full=None):
    subgraph_list = []
    motif_adjs_full = motif_full
    ### === 新增部分: 预计算全局信息 === ###
    # 1. 创建 owner 数组，快速查找任一节点属于哪个 client
    owner = np.full(G.num_nodes, -1, dtype=np.int64)
    for client_id, nodes in node_dict.items():
        for node_gid in nodes:
            owner[node_gid] = client_id

    # 2. 预先为所有 client 创建 global-to-local 的 ID 映射
    g2l_all_clients = {}
    for client_id in range(num_clients):
        nodes = node_dict[client_id]
        g2l_all_clients[client_id] = {gid: i for i, gid in enumerate(nodes)}
    ### === 新增部分结束 === ###

    for client_id in range(num_clients):
        local_nodes = node_dict[client_id]
        node_ids_k = list(map(int, node_dict[client_id]))
        ### === 新增部分: 初始化本次循环所需的数据结构 === ###
        # 用于构建 cross_edges_per_neighbor 的中间结构
        # 格式: {neighbor_cid: {receiver_local_id: [sender_local_id_list]}}
        cross_edges_intermediate = {}
        ### === 新增部分结束 === ###

        neighbor_clients = set()
        boundary_mask = np.zeros((len(local_nodes),), dtype=bool)
        boundary_mask_per_neighbor = {}

        # 获取当前 client 的 g2l 映射
        g2l = g2l_all_clients[client_id]

        for u in local_nodes:  # u 是全局 ID
            # 遍历全局图中的邻居
            nbrs = graph_nx.neighbors(u)
            for v in nbrs:  # v 是全局 ID
                own_v = owner[v]
                if own_v == client_id:
                    continue  # 这是内部边，跳过

                # --- 这是跨客户端的边 ---
                neighbor_clients.add(int(own_v))
                i_local = g2l[u]
                boundary_mask[i_local] = True

                # 标记 per-neighbor mask
                mask = boundary_mask_per_neighbor.setdefault(int(own_v), np.zeros((len(local_nodes),), dtype=bool))
                mask[i_local] = True

                ### === 新增部分: 填充 cross_edges 中间数据 === ###
                receiver_cid = int(own_v)
                sender_local_id = g2l[u]
                receiver_g2l = g2l_all_clients[receiver_cid]
                receiver_local_id = receiver_g2l[v]

                neighbor_map = cross_edges_intermediate.setdefault(receiver_cid, {})
                sender_list = neighbor_map.setdefault(receiver_local_id, [])
                sender_list.append(sender_local_id)
                ### === 新增部分结束 === ###

        for c in neighbor_clients:
            boundary_mask_per_neighbor.setdefault(c, np.zeros((len(local_nodes),), dtype=bool))

        ### === 新增部分: 将中间数据转换为最终格式 === ###
        cross_edges_per_neighbor = {}
        for neighbor_cid, receiver_map in cross_edges_intermediate.items():
            recv_local_idx_list = list(receiver_map.keys())
            send_local_lists = list(receiver_map.values())

            cross_edges_per_neighbor[neighbor_cid] = {
                'recv_local_idx': np.array(recv_local_idx_list, dtype=np.int64),
                'send_local_lists': send_local_lists
            }
        ### === 新增部分结束 === ###

        # --- 后续的子图构建逻辑 ---
        num_local_nodes = len(local_nodes)
        node_idx_map = {g: i for i, g in enumerate(local_nodes)}

        edge_idx = []
        subgraph_edges = graph_nx.subgraph(local_nodes).edges
        edge_idx += [(node_idx_map[u], node_idx_map[v]) for u, v in subgraph_edges]
        edge_idx += [(node_idx_map[v], node_idx_map[u]) for u, v in subgraph_edges]
        edge_idx_tensor = torch.tensor(edge_idx, dtype=torch.long).T

        subgraph = Data(x=G.x[local_nodes],
                        y=G.y[local_nodes],
                        edge_index=edge_idx_tensor)

        # --- 训练/验证/测试集划分 ---
        local_node_indices = list(range(num_local_nodes))
        random.shuffle(local_node_indices)
        train_size = int(num_local_nodes * train)
        val_size = int(num_local_nodes * val)
        # 确保所有节点都被分配
        train_idx = local_node_indices[:train_size]
        val_idx = local_node_indices[train_size: train_size + val_size]
        test_idx = local_node_indices[train_size + val_size:]

        local_train_idx = idx_to_mask(train_idx, size=num_local_nodes)
        local_val_idx = idx_to_mask(val_idx, size=num_local_nodes)
        local_test_idx = idx_to_mask(test_idx, size=num_local_nodes)
        map_train_idx = []
        map_val_idx = []
        map_test_idx = []
        map_train_idx += [node_dict[client_id][idx] for idx in train_idx]
        map_val_idx += [node_dict[client_id][idx] for idx in val_idx]
        map_test_idx += [node_dict[client_id][idx] for idx in test_idx]
        global_train_idx = idx_to_mask(map_train_idx, size=G.y.size(0))
        global_val_idx = idx_to_mask(map_val_idx, size=G.y.size(0))
        global_test_idx = idx_to_mask(map_test_idx, size=G.y.size(0))
        subgraph.global_train_idx = global_train_idx
        subgraph.global_val_idx = global_val_idx
        subgraph.global_test_idx = global_test_idx
        subgraph.train_idx = local_train_idx
        subgraph.val_idx = local_val_idx
        subgraph.test_idx = local_test_idx

        # if args.dataset_s in ["Computers", "Photo"]:
        #     subgraph.adj = sp.coo_matrix(
        #         (torch.ones(edge_idx_tensor.shape[1]), (edge_idx_tensor[0], edge_idx_tensor[1])),
        #         shape=(num_local_nodes, num_local_nodes))
        #     sp_eye = sp.eye(G.x[local_nodes].shape[0], dtype=np.int32)
        #     sp_mat = subgraph.adj + subgraph.adj.transpose()
        #     subgraph.sp_mat = sp_mat + sp_eye
        #     subgraph.sp_mat = subgraph.sp_mat.tocoo()
        #     # sp_mat_norm = normalize_adj(sp_mat).astype(dtype=np.float32)
        #     # g = dgl.from_scipy(sp_mat_norm, eweight_name='edge_weight_norm').to(args.device)
        #
        # else:

        # --- Motif 和 DGL 图的构建 ---
        subgraph.adj = sp.coo_matrix((torch.ones(edge_idx_tensor.shape[1]), (edge_idx_tensor[0], edge_idx_tensor[1])),
                                     shape=(num_local_nodes, num_local_nodes))
        subgraph.row, subgraph.col, subgraph.edge_weight = subgraph.adj.row, subgraph.adj.col, subgraph.adj.data
        subgraph.sp_mat = sp.coo_matrix((np.ones_like(subgraph.row), (subgraph.row, subgraph.col)),
                                        shape=(num_local_nodes, num_local_nodes))

        # dataset_s_i = f"{dataset_s}_{client_id}"
        # mc = MotifCounter(dataset_s_i, [subgraph.sp_mat], osp.join(data_path, dataset_s_i, 'processed'))
        # motif_mats = mc.split_13motif_adjs()
        # subgraph.motif_mats = [convert_sparse_matrix_to_th_sparse_tensor(normalize_adj(motif_mat)).to(args.device) for
        #                        motif_mat in motif_mats]

        subgraph.motif_mats, motif_mats = slice_motifs_for_client(motif_adjs_full, node_ids_k, args.device)
        subgraph.raw_motif_mats = motif_mats
        subgraph.row, subgraph.col, subgraph.edge_weight = subgraph.sp_mat.row, subgraph.sp_mat.col, subgraph.sp_mat.data
        # 构建 DGL 异构图
        num_filter = 1
        num_edge = edge_idx_tensor.shape[-1]
        weight_index_data = np.array([range(num_filter)], dtype=np.int32).repeat(num_edge, axis=0)
        rel_type = [str(rel) for rel in set(weight_index_data.flatten().tolist())]
        graph_data = {('P', rel, 'P'): [[], []] for rel in rel_type}
        edge_data = {rel: [] for rel in rel_type}
        subgraph.edge_weight_norm = normalize_adj(subgraph.sp_mat).data.reshape([-1, 1])
        for rel in rel_type:
            for eid in range(weight_index_data.shape[0]):
                for j in range(num_filter):
                    if str(weight_index_data[eid, j]) == rel:
                        graph_data[('P', rel, 'P')][0].append(subgraph.row[eid])
                        graph_data[('P', rel, 'P')][1].append(subgraph.col[eid])
                        edge_data[rel].append([subgraph.edge_weight_norm[eid, 0]])

        graph_data = {rel: tuple(graph_data[rel]) for rel in graph_data}

        g = dgl.heterograph(graph_data, num_nodes_dict={'P': num_local_nodes}).int().to(args.device)
        for rel in rel_type:
            g.edges[rel].data['edge_weight_norm'] = torch.tensor(edge_data[rel], dtype=torch.float32).to(args.device)


        subgraph.g = g
        ### === 补全: 激活结构编码并添加到子图中 === ###
        se_type = getattr(args, 'se_type', None)
        if se_type:
            subgraph = init_structure_encoding(args, subgraph, se_type)
            subgraph.s = subgraph.stc_enc.contiguous().float()
            if args is not None and getattr(args, "n_se", None) is not None:
                if subgraph.s.size(1) != args.n_se:
                    print(f"[warn] client {client_id}: subgraph.s dim={subgraph.s.size(1)} "
                          f"!= args.n_se={args.n_se}. 请确认 n_rw/n_dg 或 se_type 设置。")
        ### === 补全结束 === ###

        ### === 新增部分: 将所有边界信息附加到子图对象 === ###
        subgraph.boundary_mask = torch.tensor(boundary_mask, dtype=torch.bool)
        subgraph.boundary_mask_per_neighbor = {c: torch.tensor(m, dtype=torch.bool) for c, m in
                                               boundary_mask_per_neighbor.items()}
        subgraph.cross_edges_per_neighbor = {
            c: {'recv_local_idx': torch.from_numpy(d['recv_local_idx']), 'send_local_lists': d['send_local_lists']} for
            c, d in cross_edges_per_neighbor.items()}
        subgraph.neighbor_clients = neighbor_clients
        ### === 新增部分结束 === ###

        subgraph_list.append(subgraph)
        print("Client: {}\tTotal Nodes: {}\tTotal Edges: {}\tTrain Nodes: {}\tVal Nodes: {}\tTest Nodes: {}".format(
            client_id + 1, subgraph.num_nodes, subgraph.num_edges, len(train_idx), len(val_idx), len(test_idx)))
    return subgraph_list


