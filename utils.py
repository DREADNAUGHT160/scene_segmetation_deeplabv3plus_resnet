import os
import random
import csv
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from datetime import datetime
from config import cfg

# ─────────────────────────────────────────────────────────────
# 1. REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────
def set_seed(seed=42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    print(f"✅ Seed set to {seed}")


# ─────────────────────────────────────────────────────────────
# 2. DIRECTORY SETUP
# ─────────────────────────────────────────────────────────────
def setup_dirs():
    """Create all required project directories."""
    dirs = [
        cfg.CHECKPOINT_DIR,
        cfg.LOG_DIR,
        os.path.join(cfg.LOG_DIR, 'predictions'),
        os.path.join(cfg.LOG_DIR, 'plots'),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ Project directories ready.")


# ─────────────────────────────────────────────────────────────
# 3. MODEL PARAMETER COUNTER
# ─────────────────────────────────────────────────────────────
def count_parameters(model):
    """Print and return total + trainable parameter counts."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable

    print(f"  📐 Total params    : {total:,}")
    print(f"  📐 Trainable params: {trainable:,}")
    print(f"  📐 Frozen params   : {frozen:,}")
    print(f"  📐 Model size      : ~{total * 4 / 1e6:.1f} MB (float32)")
    return total, trainable


# ─────────────────────────────────────────────────────────────
# 4. GPU MEMORY MONITOR
# ─────────────────────────────────────────────────────────────
def gpu_memory_stats(device=cfg.DEVICE):
    """Print current GPU memory usage."""
    if device == 'cpu' or not torch.cuda.is_available():
        print("  💻 Running on CPU — no GPU memory stats.")
        return
    allocated = torch.cuda.memory_allocated()  / 1e9
    reserved  = torch.cuda.memory_reserved()   / 1e9
    total     = torch.cuda.get_device_properties(0).total_memory / 1e9
    free      = total - reserved
    print(f"  🖥️  GPU Memory — "
          f"Allocated: {allocated:.2f}GB | "
          f"Reserved: {reserved:.2f}GB | "
          f"Free: {free:.2f}GB | "
          f"Total: {total:.2f}GB")


# ─────────────────────────────────────────────────────────────
# 5. TRAINING LOGGER (CSV)
# ─────────────────────────────────────────────────────────────
class TrainingLogger:
    """
    Logs epoch metrics to a CSV file for later analysis.
    Usage:
        logger = TrainingLogger('./logs/training_log.csv')
        logger.log(epoch=1, train_loss=0.5, miou=0.42, ...)
    """
    def __init__(self, save_path='./logs/training_log.csv'):
        self.save_path = save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.fields = [
            'epoch', 'timestamp', 'train_loss',
            'miou', 'fwiou', 'pixel_acc',
            'mean_f1', 'mean_dice', 'lr', 'epoch_time_s'
        ]
        # Write header if file doesn't exist
        if not os.path.exists(save_path):
            with open(save_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fields)
                writer.writeheader()
        print(f"✅ TrainingLogger → {save_path}")

    def log(self, **kwargs):
        kwargs['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        # Fill missing fields with empty string
        row = {f: kwargs.get(f, '') for f in self.fields}
        with open(self.save_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fields)
            writer.writerow(row)


# ─────────────────────────────────────────────────────────────
# 6. PLOT TRAINING CURVES
# ─────────────────────────────────────────────────────────────
def plot_training_curves(log_csv_path, save_path='./logs/plots/training_curves.png'):
    """Read CSV log and plot loss + mIoU curves."""
    import pandas as pd
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    df = pd.read_csv(log_csv_path)
    df = df[df['miou'] != '']  # only rows with validation

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    axes[0].plot(df['epoch'], df['train_loss'],
                 'b-o', markersize=3, label='Train Loss')
    axes[0].set_xlabel('Epoch');  axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss');  axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # mIoU curve
    axes[1].plot(df['epoch'], df['miou'].astype(float),
                 'g-o', markersize=3, label='Val mIoU')
    axes[1].plot(df['epoch'], df['mean_f1'].astype(float),
                 'r-o', markersize=3, label='Val F1')
    axes[1].set_xlabel('Epoch');  axes[1].set_ylabel('Score')
    axes[1].set_title('Validation Metrics');  axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    plt.suptitle('DeepLabV3+ Training on RUGD', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Training curves saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# 7. DATASET STATISTICS
# ─────────────────────────────────────────────────────────────
def compute_dataset_stats(dataset, num_samples=200):
    """
    Compute mean & std of dataset images for normalization reference.
    Also prints class distribution.
    """
    print(f"📊 Computing dataset stats over {num_samples} samples...")
    means, stds   = [], []
    class_counts  = np.zeros(cfg.NUM_CLASSES, dtype=np.int64)
    indices       = np.random.choice(len(dataset),
                                     min(num_samples, len(dataset)),
                                     replace=False)
    for i in indices:
        img, mask = dataset[i]
        if isinstance(img, torch.Tensor):
            img = img.numpy().transpose(1, 2, 0)
        means.append(img.mean(axis=(0, 1)))
        stds.append(img.std(axis=(0, 1)))
        for cls in range(cfg.NUM_CLASSES):
            class_counts[cls] += (mask.numpy() == cls).sum()

    mean = np.mean(means, axis=0)
    std  = np.mean(stds,  axis=0)

    print(f"  📷 Image mean : {mean.round(4)}")
    print(f"  📷 Image std  : {std.round(4)}")
    print(f"\n  Class distribution (top 10 by frequency):")
    sorted_idx = np.argsort(class_counts)[::-1]
    total_px   = class_counts.sum()
    for i in sorted_idx[:10]:
        pct = 100 * class_counts[i] / total_px
        print(f"    {cfg.CLASS_NAMES[i]:<20} {class_counts[i]:>10,} px  ({pct:.2f}%)")

    return mean, std, class_counts


# ─────────────────────────────────────────────────────────────
# 8. MASK → COLOR IMAGE
# ─────────────────────────────────────────────────────────────
RUGD_PALETTE = np.array([
    [0,   0,   0],    [108, 64,  20],  [255, 229, 204],
    [0,   102, 0],    [0,   255, 0],   [0,   153, 153],
    [0,   128, 255],  [0,   0,   255], [255, 255, 0],
    [255, 0,   127],  [64,  64,  64],  [255, 128, 0],
    [255, 0,   0],    [153, 76,  0],   [102, 102, 0],
    [102, 0,   0],    [0,   255, 128], [204, 153, 255],
    [102, 0,   255],  [255, 153, 204], [0,   102, 255],
    [0,   255, 255],  [0,   255, 153], [0,   51,  102],
], dtype=np.uint8)

def mask_to_color(mask):
    """
    Convert class index mask [H, W] → RGB color image [H, W, 3].
    mask: numpy array or torch tensor
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_idx in range(len(RUGD_PALETTE)):
        rgb[mask == cls_idx] = RUGD_PALETTE[cls_idx]
    return rgb


# ─────────────────────────────────────────────────────────────
# 9. EXPORT METRICS TO CSV
# ─────────────────────────────────────────────────────────────
def export_metrics_csv(metrics, save_path='./logs/final_metrics.csv'):
    """Export per-class metrics dict from evaluate.py to CSV."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    rows = []
    for cls_name, m in metrics['per_class'].items():
        rows.append({
            'class':     cls_name,
            'iou':       m['iou'],
            'precision': m['precision'],
            'recall':    m['recall'],
            'f1':        m['f1'],
            'dice':      m['dice'],
            'acc':       m['acc'],
        })
    fields = ['class', 'iou', 'precision', 'recall', 'f1', 'dice', 'acc']
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  💾 Per-class metrics exported → {save_path}")


# ─────────────────────────────────────────────────────────────
# 10. TIMER CONTEXT MANAGER
# ─────────────────────────────────────────────────────────────
class Timer:
    """Simple context manager for timing code blocks."""
    def __enter__(self):
        self.start = time.time()
        return self
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
        print(f"  ⏱️  Elapsed: {self.elapsed:.2f}s")