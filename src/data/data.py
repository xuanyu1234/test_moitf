import os
import time
import torch
import os.path as osp
import scipy.sparse as sp
from torch import Tensor
from scipy.sparse import csr_matrix
import random
from torch_geometric.data import Data
import numpy as np
from torch_geometric.utils import to_scipy_sparse_matrix
import torch_geometric.transforms as T
from torch_geometric.transforms import BaseTransform
from torch_geometric.data import Dataset
import torch_geometric.datasets as datasets
from src.data.utils import data_partition
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.datasets import Planetoid, Coauthor, WebKB, HeterophilousGraphDataset


class LargestConnectedComponents(BaseTransform):
    def __init__(self, num_components: int = 1):
        self.num_components = num_components

    def __call__(self, data: Data) -> Data:
        import numpy as np
        import scipy.sparse as sp

        adj = to_scipy_sparse_matrix(data.edge_index, num_nodes=data.num_nodes)

        num_components, component = sp.csgraph.connected_components(adj)

        if num_components <= self.num_components:
            return data

        _, count = np.unique(component, return_counts=True)
        subset = np.in1d(component, count.argsort()[-self.num_components:])

        return data.subgraph(torch.from_numpy(subset).to(torch.bool))

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.num_components})'

def seed_everything(seed: int = 2025):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 如果有不支持确定性的算子，可把下一行注释掉
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


# ==== 2) 带 seed 的可复现划分 ====
def split_by_seed(local_node_idx, train_ratio=0.6, val_ratio=0.2, seed=2025):
    """
    不分层：一次随机打乱 + 切片，互不重叠、可复现
    """
    idx = torch.as_tensor(local_node_idx, dtype=torch.long)
    if idx.numel() > 0:
        idx = idx[torch.argsort(idx)]
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(idx.numel(), generator=g)
        idx = idx[perm]

    n = idx.numel()
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # 保证至少留1个给test（极小样本时）
    n_val = min(n_val, max(0, n - n_train - 1))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]
    return train_idx, val_idx, test_idx


def split_by_seed_stratified(local_node_idx, labels_all, train_ratio=0.6, val_ratio=0.2, seed=2025):
    """
    分层版：在 local_node_idx 范围内按 labels_all 的类别占比可复现拆分
    """
    idx = torch.as_tensor(local_node_idx, dtype=torch.long)
    if idx.numel() == 0:
        z = torch.empty(0, dtype=torch.long)
        return z, z, z
    idx = idx[torch.argsort(idx)]
    y = torch.as_tensor(labels_all, dtype=torch.long)[idx]
    classes = torch.unique(y)

    g = torch.Generator().manual_seed(seed)
    train_parts, val_parts, test_parts = [], [], []
    for c in classes.tolist():
        mask = (y == c)
        idx_c = idx[mask]
        if idx_c.numel() == 0:
            continue
        perm_c = torch.randperm(idx_c.numel(), generator=g)
        idx_c = idx_c[perm_c]
        n = idx_c.numel()
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_val = min(n_val, max(0, n - n_train - 1))
        train_parts.append(idx_c[:n_train])
        val_parts.append(idx_c[n_train:n_train + n_val])
        test_parts.append(idx_c[n_train + n_val:])

    def _cat_shuffle(parts):
        if not parts:
            return torch.empty(0, dtype=torch.long)
        out = torch.cat(parts)
        if out.numel() == 0: return out
        p = torch.randperm(out.numel(), generator=g)
        return out[p]

    return _cat_shuffle(train_parts), _cat_shuffle(val_parts), _cat_shuffle(test_parts)

def _infer_local_nodes(sg):
    """
    推断本地全集：优先使用 sg.local_node_idx；否则用 (train|val|test 全部并集)；
    再否则用全部节点 0..N-1（如果 sg.x 存在）
    """
    if hasattr(sg, "local_node_idx") and sg.local_node_idx is not None:
        return torch.as_tensor(sg.local_node_idx, dtype=torch.long)
    parts = []
    for nm in ("train_idx", "val_idx", "test_idx",
               "global_train_idx", "global_val_idx", "global_test_idx"):
        if hasattr(sg, nm) and getattr(sg, nm) is not None:
            parts.append(torch.as_tensor(getattr(sg, nm), dtype=torch.long))
    if parts:
        return torch.unique(torch.cat(parts))
    if hasattr(sg, "x") and sg.x is not None:
        return torch.arange(sg.x.size(0), dtype=torch.long)
    raise ValueError("无法推断本地节点集合，请提供 sg.local_node_idx 或 sg.x")

class FGLDataset(Dataset):
    def __init__(self, root, name, num_clients, partition, args, train=0.2, val=0.4, test=0.4, view_subgraph=False, device=torch.device("cpu"), transform=None, pre_transform=None, pre_filter=None):
        start = time.time()
        self.root = root
        self.name = name
        self.num_clients = num_clients
        self.partition = partition
        self.view_subgraph = view_subgraph
        self.train = train
        self.val = val
        self.args = args
        self.test = test
        self.seed = args.seed
        super(FGLDataset, self).__init__(root, transform, pre_transform, pre_filter)
        self.load_data()
        for i in range(num_clients):
            self.subgraphs[i].y = self.subgraphs[i].y.to(device)
        end = time.time()
        print(f"load FGL dataset {name} done ({end-start:.2f} sec)")
        self.classes = int(torch.unique(self.global_dataset.data.y).numel()) #self.global_dataset.num_classes

    @property
    def raw_dir(self) -> str:
        return self.root

    @property
    def processed_dir(self) -> str:
        return osp.join(self.raw_dir, self.name, "Client{}".format(self.num_clients), self.partition)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self) -> str:
        files_names = ['data{}.pt'.format(i) for i in range(self.num_clients)]
        return files_names

    def download(self):
        pass

    def len(self):
        return len(self.processed_file_names)

    def get(self, idx):
        data = torch.load(osp.join(self.processed_dir, 'data{}.pt'.format(idx)))
        return data

    def process(self):
        self.load_global_graph()
        if not osp.exists(self.processed_dir):
            os.makedirs(self.processed_dir)
        subgraph_list = data_partition(
            G=self.global_data,
            num_clients=self.num_clients,
            train=self.train,
            val=self.val,
            test=self.test,
            partition=self.partition,
            data_name=self.name,
            data_path=self.processed_dir,
            args=self.args,
        )
        for i in range(self.num_clients):
            torch.save(subgraph_list[i], self.processed_paths[i])

    def load_global_graph(self):
        # transform = T.Compose([
        #     T.RandomNodeSplit('train_rest', num_val=500, num_test=500)
        # ])
        if self.name in ['Cora', 'CiteSeer', 'PubMed']:
            dataset = datasets.Planetoid(self.raw_dir, self.name,
                                      transform=T.Compose([LargestConnectedComponents(), T.NormalizeFeatures()]))
        elif self.name in ['Computers', 'Photo']:
            dataset = datasets.Amazon(self.raw_dir, self.name,
                                   transform=T.Compose([T.NormalizeFeatures()])) #LargestConnectedComponents(),
            dataset.data.train_mask, dataset.data.val_mask, dataset.data.test_mask \
                = torch.zeros(dataset.data.num_nodes, dtype=torch.bool), torch.zeros(dataset.data.num_nodes,
                                                                             dtype=torch.bool), torch.zeros(
                dataset.data.num_nodes, dtype=torch.bool)
        elif self.name in ['ogbn-arxiv']:
            dataset = PygNodePropPredDataset(self.name, root=self.raw_dir,
                                          transform=T.Compose([T.ToUndirected(), LargestConnectedComponents()]))
            dataset.data.train_mask, dataset.data.val_mask, dataset.data.test_mask \
                = torch.zeros(dataset.data.num_nodes, dtype=torch.bool), torch.zeros(dataset.data.num_nodes,
                                                                             dtype=torch.bool), torch.zeros(
                dataset.data.num_nodes, dtype=torch.bool)
            dataset.data.y = dataset.data.y.view(-1)
        elif self.name in ['Roman-empire', 'Amazon-ratings']:
            dataset = datasets.HeterophilousGraphDataset(self.raw_dir, self.name, transform=T.Compose(
                [T.ToUndirected(), LargestConnectedComponents()]))
            dataset.data.train_mask, dataset.data.val_mask, dataset.data.test_mask \
                = torch.zeros(dataset.data.num_nodes, dtype=torch.bool), torch.zeros(dataset.data.num_nodes,
                                                                             dtype=torch.bool), torch.zeros(
                dataset.data.num_nodes, dtype=torch.bool)
        elif self.name in ['Minesweeper', 'Tolokers', 'Questions']:
            dataset = datasets.HeterophilousGraphDataset(self.raw_dir, self.name, transform=T.Compose(
                [T.ToUndirected(), LargestConnectedComponents()]))
            dataset.data.y =dataset.data.y.long()
            dataset.data.train_mask, dataset.data.val_mask, dataset.data.test_mask \
                = torch.zeros(dataset.data.num_nodes, dtype=torch.bool), torch.zeros(dataset.data.num_nodes,
                                                                             dtype=torch.bool), torch.zeros(
                dataset.data.num_nodes, dtype=torch.bool)
        elif self.name in ['cs', 'physics']:
            dataset = Coauthor(root='/tmp/Coauthor', name=self.name)
        elif self.name in ['cornell', 'wisconsin']:
            dataset = WebKB(root='/tmp/WebKB', name=self.name)

        self.global_dataset = dataset
        # self.global_dataset = Planetoid(root=self.raw_dir, name=self.name, transform=transform) #, transform=transform
        self.input_dim = self.global_dataset.num_features
        self.output_dim = self.global_dataset.num_classes
        self.global_data = self.global_dataset.data
        self.global_data.adj = sp.coo_matrix((torch.ones([len(self.global_data.edge_index[0])]),
                                              (self.global_data.edge_index[0], self.global_data.edge_index[1])),
                                             shape=(self.global_data.num_nodes, self.global_data.num_nodes))
        self.global_data.row, self.global_data.col, self.global_data.edge_weight = self.global_data.adj.row, self.global_data.adj.col, self.global_data.adj.data
        if isinstance(self.global_data.row, Tensor) or isinstance(self.global_data.col, Tensor):
            self.global_data.adj = csr_matrix((self.global_data.edge_weight.numpy(),
                                               (self.global_data.row.numpy(), self.global_data.col.numpy())),
                                              shape=(self.global_data.num_nodes, self.global_data.num_nodes))
        else:
            self.global_data.adj = csr_matrix(
                (self.global_data.edge_weight, (self.global_data.row, self.global_data.col)),
                shape=(self.global_data.num_nodes, self.global_data.num_nodes))

    def load_data(self):
        self.load_global_graph()
        self.subgraphs = [self.get(i) for i in range(self.num_clients)]

        for i, sg in enumerate(self.subgraphs):
            local_nodes = _infer_local_nodes(sg).tolist()
            use_global_split = False
            stratify = False
            # 2) 选择划分策略
            if use_global_split and all(hasattr(sg, nm) for nm in
                                        ("global_train_idx", "global_val_idx", "global_test_idx")):
                # 与全局集合做交集
                def inter(a, b):
                    aa = set(map(int, a))
                    bb = set(map(int, b))
                    return torch.as_tensor(sorted(aa & bb), dtype=torch.long)

                train_idx = inter(local_nodes, getattr(sg, "global_train_idx"))
                val_idx = inter(local_nodes, getattr(sg, "global_val_idx"))
                test_idx = inter(local_nodes, getattr(sg, "global_test_idx"))
            else:
                # 随机切分（可选分层）
                if stratify:
                    train_idx, val_idx, test_idx = split_by_seed_stratified(
                        local_node_idx=local_nodes,
                        labels_all=getattr(sg, "y"),
                        train_ratio=self.train, val_ratio=self.val,
                        seed=self.seed
                    )
                else:
                    train_idx, val_idx, test_idx = split_by_seed(
                        local_node_idx=local_nodes,
                        train_ratio=self.train, val_ratio=self.val,
                        seed=self.seed
                    )
            self.subgraphs[i].train_idx = train_idx
            self.subgraphs[i].val_idx = val_idx
            self.subgraphs[i].test_idx = test_idx

        for i in range(len(self.subgraphs)):
            if i == 0:
                self.global_data.train_idx = self.subgraphs[i].global_train_idx
                self.global_data.val_idx = self.subgraphs[i].global_val_idx
                self.global_data.test_idx = self.subgraphs[i].global_test_idx
            else:
                self.global_data.train_idx += self.subgraphs[i].global_train_idx
                self.global_data.val_idx += self.subgraphs[i].global_val_idx
                self.global_data.test_idx += self.subgraphs[i].global_test_idx