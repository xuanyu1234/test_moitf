from src.FL.server import Server
from src.FL.client import Client
from src.data.data import FGLDataset
import random
import torch
import numpy as np
from src.config import args
import os, datetime
import pandas as pd



def run_once(dataset_s, seed,  args, auto_ml=False):
    print(f"running on seed: {seed}...")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.autograd.set_detect_anomaly(True)

    dataset = FGLDataset(
        root=args.root,
        name=args.dataset_s,
        num_clients=args.num_clients,
        partition=args.partition,
        args=args,
        train=0.2,
        val=0.4,
        test=0.4,
        device=args.device
    )
    output_dim = dataset.num_classes
    args.output_dim = output_dim
    clients = []
    rel_type = ["0"]
    for i in range(args.num_clients):
        clients.append(Client(dataset=dataset[i], rel_type=rel_type, motif_mats=dataset[i].motif_mats, args=args, output_dim=output_dim, id=i))


    server = Server(dataset=dataset[0], rel_type=rel_type, args=args, client_list=clients, output_dim=output_dim)

    best_test_acc, bset_val_acc, logs = server.train(args.num_rounds)
    print(f"best_test_acc: {best_test_acc}")
    print(f"bset_val_acc: {bset_val_acc}")


    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("logs", f"{dataset_s}_seed{seed}_{timestamp}.csv")
    pd.DataFrame(logs).to_csv(log_path, index=False)
    print(f"full training log saved to {log_path}")

    # 2) 保存最优结果 + 所有 args 配置
    best_record = {"dataset": dataset_s,
                   "seed": seed,
                   "best_test_acc": best_test_acc,
                   "best_val_acc": bset_val_acc}
    args_dict = vars(args) if not isinstance(args, dict) else args

    best_record.update(args_dict)

    best_path = os.path.join("logs", f"{dataset_s}_best.csv")
    # 如果文件已经存在就追加，不覆盖
    if os.path.exists(best_path):
        df_best = pd.read_csv(best_path)
        df_best = pd.concat([df_best, pd.DataFrame([best_record])], ignore_index=True)
        df_best.to_csv(best_path, index=False)
    else:
        pd.DataFrame([best_record]).to_csv(best_path, index=False)

    # best_path = os.path.join("logs", f"{dataset_s}_best.csv")
    return best_test_acc, bset_val_acc, logs




def main_multi(args):
    seed_str = getattr(args, 'seeds', str(args.seed))
    seeds = [int(s) for s in str(seed_str).split(',') if str(s).strip()!='']
    records = []
    for sd in seeds:
        best_test_acc, best_val_acc, logs = run_once(args.dataset_s, sd, args)
        records.append({'seed': sd, 'best_test_acc': float(best_test_acc), 'best_val_acc': float(best_val_acc)})
    import numpy as np, pandas as pd, os, datetime
    os.makedirs('logs', exist_ok=True)
    test_vals = np.array([r['best_test_acc'] for r in records], dtype=float)
    val_vals  = np.array([r['best_val_acc'] for r in records], dtype=float)
    mean_test, std_test = float(test_vals.mean()), float(test_vals.std(ddof=1)) if len(test_vals)>1 else 0.0
    mean_val,  std_val  = float(val_vals.mean()),  float(val_vals.std(ddof=1)) if len(val_vals)>1 else 0.0
    args_dict = vars(args).copy() if not isinstance(args, dict) else dict(args)
    summary = {
        'dataset': args.dataset_s,
        'seeds': ",".join(map(str, seeds)),
        'n_runs': len(seeds),
        'mean_test_acc': mean_test,
        'std_test_acc': std_test,
        'mean_val_acc':  mean_val,
        'std_val_acc':   std_val,
        'timestamp': datetime.datetime.now().strftime('%Y%m%d_%H%M%S'),
    }
    if getattr(args, 'exp_tag', ''):
        summary['exp_tag'] = args.exp_tag
    summary.update(args_dict)
    agg_path = os.path.join('logs', f"{args.dataset_s}_agg.csv")
    if os.path.exists(agg_path):
        df_agg = pd.read_csv(agg_path)
        df_agg = pd.concat([df_agg, pd.DataFrame([summary])], ignore_index=True)
        df_agg.to_csv(agg_path, index=False)
    else:
        pd.DataFrame([summary]).to_csv(agg_path, index=False)
    print(f"[AGG] n={len(seeds)}, mean_test={mean_test:.4f}, std_test={std_test:.4f}; mean_val={mean_val:.4f}, std_val={std_val:.4f}")
    return mean_test, std_test, mean_val, std_val

if __name__ == "__main__":
    if hasattr(args, 'seeds') and args.seeds:
        main_multi(args)
    else:
        run_once(args.dataset_s, args.seed, args)
