import argparse

parser = argparse.ArgumentParser(description='Baseline for ZS-SBIR')

# Experiment
parser.add_argument('--exp_name', type=str, default='baseline')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--log_dir', type=str, default='logs/')
parser.add_argument('--ckpt_dir', type=str, default='checkpoints/')
parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint for resuming training or evaluation (default: None)')

# Dataset
parser.add_argument('--dataset', type=str, default='sketchy_2',
                    choices=['sketchy_1', 'sketchy_2', 'tuberlin', 'quickdraw'],
                    help='Dataset split to use')
parser.add_argument('--split', type=str, default='zs',
                    choices=['zs', 'gzs'],
                    help='zs=Zero-Shot, gzs=Generalized Zero-Shot')

# Paths to datasets
parser.add_argument('--root', type=str, default='datasets/Sketchy/',
                    help='Root of Sketchy-Extended: must contain sketch/ and photo/')

# DataLoader
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--test_batch_size', type=int, default=256)
parser.add_argument('--fast_eval', action='store_true',
                    help='Compute retrieval metrics in query batches during validation/evaluation')
parser.add_argument('--num_workers',type=int, default=4)
parser.add_argument('--image_size', type=int, default=224)

# CLIP backbone
parser.add_argument('--clip_model', type=str, default='ViT-B/32',
                    help='CLIP model name (e.g. ViT-B/32) OR path to a local .pt file for offline use.')

# Prompt Tuning
parser.add_argument('--n_prompts', type=int, default=3,
                    help='Number of learnable prompt tokens per modality')

# Optimizer
parser.add_argument('--lr_prompt', type=float, default=1e-5, help='Learning rate for prompt parameters')
parser.add_argument('--lr_ln', type=float, default=1e-6, help='Learning rate for CLIP LayerNorm parameters')

parser.add_argument('--max_epochs', type=int, default=20)


# Loss weights
# Triplet loss
parser.add_argument('--triplet_margin', type=float, default=0.3)
parser.add_argument('--triplet_weight', type=float, default=1, help="Weight for triplet loss L_tri")

# Classification loss
parser.add_argument('--cls_weight', type=float, default=0.5, help='Weight for classification loss L_cls')

parser.add_argument('--nt_xent_weight', type=float, default=0.5, help='Weight for L_NT-Xent (set 0 to disable)')

# Trainer
parser.add_argument('--gpus', type=int, default=1)
parser.add_argument('--precision', type=str, default='16-mixed',
                    choices=['32', '16-mixed', 'bf16-mixed'],
                    help='Training precision. 16-mixed = AMP (fast); 32 = full fp32 (slow but stable)')
parser.add_argument('--val_every', type=int, default=1, help='Run validation every N epochs')
parser.add_argument('--val_interval', type=float, default=1.0,
                    help='Run validation every N epochs (float for fractional epoch, e.g. 0.5 = every half epoch)')
parser.add_argument('--sanity_steps', type=int, default=-1,
                    help='Number of validation steps to run before training (-1 for full epoch, 2 for default check, 0 to disable)')

opts = parser.parse_args(args=[])  # default options; override via CLI in train.py
