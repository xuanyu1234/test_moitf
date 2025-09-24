import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--dataset_s', type=str, default='Cora')# PubMed Cora Photo Computers ogbn-arxiv wisconsin
parser.add_argument('--seed', type=int, default=3)
parser.add_argument('--num_clients', type=int, default=10)
parser.add_argument('--num_rounds', type=int, default=200) # num_runs
parser.add_argument('--num_runs', type=int, default=3)
parser.add_argument('--local_epochs', type=int, default=1)
parser.add_argument('--verbose', action='store_true')
parser.add_argument('--root', help='datas root', type=str, default="./datas")
parser.add_argument("--partition", type=str, default="Louvain") #Metis Louvain
# 超参数
parser.add_argument('--hidden_dim1', type=int, default=256)
parser.add_argument('--hidden_dim2', type=int, default=256)
parser.add_argument('--compress_dims', type=str, default="256")  # 输入字符串，用逗号分隔 , 16
parser.add_argument('--att_act', type=str, default='tanh')  # "sigmoid" or "tanh"
parser.add_argument('--layer_dropout', type=str, default="0.6,0.6")
parser.add_argument('--motif_dropout', type=float, default=0.6)
parser.add_argument('--att_dropout', type=float, default=0.5)
parser.add_argument('--mw_initializer', type=str, default='Xavier_Normal') # Xavier_Uniform Kaiming_Uniform
parser.add_argument('--kernel_initializer', type=str, default='Normal') # None Normal
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--bias_initializer', type=str, default='Zero')
parser.add_argument('--lr', type=float, default=0.002)
parser.add_argument('--weight_decay', type=float, default=1e-6)

# ===== New: loss/messaging + ablation hyperparameters =====
parser.add_argument('--lambda_align', type=float, default=0.01, help='Weight for prototype alignment loss')
parser.add_argument('--use_kd', type=int, default=0, help='Enable KD from statistical teacher (1=yes,0=no)')
parser.add_argument('--kd_lambda', type=float, default=0.01, help='Weight for KD loss term')
parser.add_argument('--kd_T', type=float, default=2., help='KD temperature')
parser.add_argument('--halo_scale', type=float, default=.5, help='Injection strength on boundary nodes')
parser.add_argument('--iso_boost', type=float, default=.5, help='Extra boost factor for isolated boundary nodes')
parser.add_argument('--sample_ghost', type=int, default=0, help='Sample gaussian noise from ghost var (1=yes,0=no)')
parser.add_argument('--ghost_var_cap', type=float, default=1, help='Cap for ghost variance scalar before sqrt')
parser.add_argument('--temp', type=float, default=1., help='Temperature for server weighting softmax')
parser.add_argument('--beta_b0', type=float, default=10.0, help='Beta prior for mixing local pairwise mu with global mu*')
parser.add_argument('--use_pairwise', type=int, default=1, help='Distribute pairwise statistical messages (1=yes,0=no)')

# Simple ablation switches (prefer to use above weights where possible)
parser.add_argument('--ablate_alignment', type=int, default=0, help='Set 1 to ablate alignment (equivalent to lambda_align=0)')
parser.add_argument('--ablate_kd', type=int, default=0, help='Set 1 to ablate KD (equivalent to use_kd=0)')
parser.add_argument('--ablate_pairwise', type=int, default=0, help='Set 1 to ablate pairwise messaging (equivalent to use_pairwise=0)')
parser.add_argument('--ablate_injection', type=int, default=0, help='Set 1 to ablate injection entirely (halo_scale=0)')
parser.add_argument('--align_weighting', type=str, default='auto', help="Alignment weight scheme: 'auto' (server w_km) or 'uniform'")

# ---- Alignment / Prototype settings ----
# parser.add_argument('--lambda_align', type=float, default=0.02,
#                     help='Weight for prototype alignment loss')
parser.add_argument('--align_mode', type=str, default='nearest',
                    choices=['nearest'],  # 目前实现的是最近中心对齐
                    help='Alignment target mode')
parser.add_argument('--align_nearest_topk', type=int, default=1,
                    help='Top-k nearest centers for soft target (1 = hard nearest)')
parser.add_argument('--align_nearest_tau', type=float, default=0.1,
                    help='Temperature for softmax over top-k centers')
parser.add_argument('--align_min_degree', type=int, default=3,
                    help='Only align nodes with local degree > this threshold')
parser.add_argument('--align_cos_thresh', type=float, default=0.6,
                    help='Cosine-sim hinge threshold; only penalize if sim < thresh')
parser.add_argument('--align_w_cap', type=float, default=2.0,
                    help='Cap for motif alignment weights after normalization')
parser.add_argument('--align_delay', type=int, default=5,
                    help='Rounds to delay alignment before starting warm-up')
parser.add_argument('--align_warmup', type=int, default=10,
                    help='Number of rounds to warm-up lambda_align linearly')
parser.add_argument('--mu_ema_momentum', type=float, default=0.8,
                    help='EMA momentum for smoothing global prototypes μ*')

parser.add_argument("--pairwise_mu_ema", type=float, default=0.0, help="server端对pairwise/per-edge的EMA动量(0关闭)")
parser.add_argument("--mix_b0", type=float, default=10.0, help="n/(n+b0) 的先验混合b0")
parser.add_argument("--ghost_blend", type=float, default=0.5, help="注入强度：feat + blend*ghost；1=完全叠加，0=完全替换")
parser.add_argument("--inject_sim_thresh", type=float, default=0.0, help="注入相似度门控阈值（0关闭）")
parser.add_argument("--edge_msgs", type=bool, default=True, help="注入相似度门控阈值（0关闭）")


# Multi-seed + experiment tag
parser.add_argument('--seeds', type=str, default='1, 2, 3, 4, 5',
                    help='Comma-separated list of random seeds for repeated runs, e.g., "161,202,303,404,515"')
parser.add_argument('--exp_tag', type=str, default='',
                    help='Optional experiment tag to label aggregated CSV rows')


args = parser.parse_args()
