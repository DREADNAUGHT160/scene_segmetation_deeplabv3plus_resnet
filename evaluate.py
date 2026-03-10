"""
evaluate.py — Full Evaluation Stack for Semantic Segmentation (RUGD / DeepLabV3+)
Metrics included:
  - mIoU (mean Intersection over Union)
  - Per-class IoU
  - Pixel Accuracy (overall + mean per class)
  - Precision, Recall, F1 per class
  - Dice Coefficient
  - Frequency Weighted IoU (FWIoU)
  - Confusion Matrix
  - Boundary F1 Score (BF1)
  - Inference speed (FPS)
  - Visual output: prediction overlays + confusion matrix heatmap
"""

import torch
import numpy as np
import time
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

from config import cfg

# ─────────────────────────────────────────────────────────────
# RUGD Color Palette for visualization
# ─────────────────────────────────────────────────────────────
RUGD_PALETTE = np.array([
    [0,   0,   0],    # void
    [108, 64,  20],   # dirt
    [255, 229, 204],  # sand
    [0,   102, 0],    # grass
    [0,   255, 0],    # tree
    [0,   153, 153],  # pole
    [0,   128, 255],  # water
    [0,   0,   255],  # sky
    [255, 255, 0],    # vehicle
    [255, 0,   127],  # container
    [64,  64,  64],   # asphalt
    [255, 128, 0],    # gravel
    [255, 0,   0],    # building
    [153, 76,  0],    # mulch
    [102, 102, 0],    # rock-bed
    [102, 0,   0],    # log
    [0,   255, 128],  # bicycle
    [204, 153, 255],  # person
    [102, 0,   255],  # fence
    [255, 153, 204],  # bush
    [0,   102, 255],  # sign
    [0,   255, 255],  # rock
    [0,   255, 153],  # bridge
    [0,   51,  102],  # concrete
], dtype=np.uint8)


# ─────────────────────────────────────────────────────────────
# 1. CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
class ConfusionMatrix:
    def __init__(self, num_classes=cfg.NUM_CLASSES, ignore_index=cfg.IGNORE_INDEX):
        self.num_classes   = num_classes
        self.ignore_index  = ignore_index
        self.matrix        = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, preds, labels):
        """
        preds:  [B, H, W] or [H, W] — predicted class indices (torch or numpy)
        labels: [B, H, W] or [H, W] — ground truth class indices
        """
        if isinstance(preds,  torch.Tensor): preds  = preds.cpu().numpy()
        if isinstance(labels, torch.Tensor): labels = labels.cpu().numpy()

        preds  = preds.flatten()
        labels = labels.flatten()

        # Remove ignored pixels
        mask   = labels != self.ignore_index
        preds  = preds[mask]
        labels = labels[mask]

        # Clamp to valid range
        valid  = (labels >= 0) & (labels < self.num_classes) & \
                 (preds  >= 0) & (preds  < self.num_classes)
        preds  = preds[valid]
        labels = labels[valid]

        np.add.at(self.matrix, (labels, preds), 1)

    def reset(self):
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def get_matrix(self):
        return self.matrix


# ─────────────────────────────────────────────────────────────
# 2. ALL METRICS FROM CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
def compute_all_metrics(cm_matrix, class_names=cfg.CLASS_NAMES):
    """
    Compute full metric suite from a confusion matrix.
    Returns a dict of all metrics.
    """
    num_classes = cm_matrix.shape[0]
    cm          = cm_matrix.astype(np.float64)
    valid = [i for i in range(num_classes) if i not in cfg.IGNORE_CLASS_IDS]

    # ── Per-class IoU ──────────────────────────────────────
    intersection = np.diag(cm)
    union        = cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm)
    iou_per_class = np.where(union > 0, intersection / union, np.nan)
    miou          = np.nanmean(iou_per_class[valid])

    # ── Frequency Weighted IoU ─────────────────────────────
    freq   = cm.sum(axis=1) / cm.sum()
    fwiou  = np.nansum(freq[valid] * iou_per_class[valid])

    # ── Pixel Accuracy ─────────────────────────────────────
    pixel_acc      = np.diag(cm).sum() / cm.sum()
    per_class_acc  = np.where(cm.sum(axis=1) > 0,
                              np.diag(cm) / cm.sum(axis=1), np.nan)
    mean_pixel_acc = np.nanmean(per_class_acc[valid])

    # ── Precision, Recall, F1 per class ───────────────────
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    precision = np.where((tp + fp) > 0, tp / (tp + fp), np.nan)
    recall    = np.where((tp + fn) > 0, tp / (tp + fn), np.nan)
    f1        = np.where((precision + recall) > 0,
                         2 * precision * recall / (precision + recall), np.nan)

    mean_precision = np.nanmean(precision[valid])
    mean_recall    = np.nanmean(recall[valid])
    mean_f1        = np.nanmean(f1[valid])

    # ── Dice Coefficient ───────────────────────────────────
    dice_per_class = np.where((2 * tp + fp + fn) > 0,
                              2 * tp / (2 * tp + fp + fn), np.nan)
    mean_dice      = np.nanmean(dice_per_class[valid])

    # ── Per-class summary dict ─────────────────────────────
    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            'iou':       round(float(iou_per_class[i])  if not np.isnan(iou_per_class[i])  else 0.0, 4),
            'precision': round(float(precision[i])       if not np.isnan(precision[i])       else 0.0, 4),
            'recall':    round(float(recall[i])          if not np.isnan(recall[i])          else 0.0, 4),
            'f1':        round(float(f1[i])              if not np.isnan(f1[i])              else 0.0, 4),
            'dice':      round(float(dice_per_class[i])  if not np.isnan(dice_per_class[i])  else 0.0, 4),
            'acc':       round(float(per_class_acc[i])   if not np.isnan(per_class_acc[i])   else 0.0, 4),
        }

    return {
        # ── Global metrics ──
        'mIoU':             round(float(miou),           4),
        'FWIoU':            round(float(fwiou),          4),
        'pixel_accuracy':   round(float(pixel_acc),      4),
        'mean_pixel_acc':   round(float(mean_pixel_acc), 4),
        'mean_precision':   round(float(mean_precision), 4),
        'mean_recall':      round(float(mean_recall),    4),
        'mean_f1':          round(float(mean_f1),        4),
        'mean_dice':        round(float(mean_dice),      4),
        # ── Per-class breakdown ──
        'per_class':        per_class,
        # ── Raw arrays for plotting ──
        'iou_per_class':    iou_per_class,
        'f1_per_class':     f1,
        'dice_per_class':   dice_per_class,
    }


# ─────────────────────────────────────────────────────────────
# 3. BOUNDARY F1 SCORE
# ─────────────────────────────────────────────────────────────
def boundary_f1(pred_mask, gt_mask, num_classes=cfg.NUM_CLASSES,
                ignore_index=cfg.IGNORE_INDEX, thickness=3):
    """
    Compute Boundary F1 (BF1) score.
    Measures how well predicted boundaries align with GT boundaries.
    pred_mask, gt_mask: numpy arrays [H, W]
    """
    from scipy.ndimage import binary_dilation

    bf1_list = []
    for cls in range(num_classes):
        pred_cls = (pred_mask == cls)
        gt_cls   = (gt_mask   == cls)

        if gt_cls.sum() == 0:
            continue

        # Extract boundaries via dilation XOR erosion
        pred_boundary = binary_dilation(pred_cls, iterations=thickness) ^ pred_cls
        gt_boundary   = binary_dilation(gt_cls,   iterations=thickness) ^ gt_cls

        if pred_boundary.sum() == 0 and gt_boundary.sum() == 0:
            continue

        tp = (pred_boundary & gt_boundary).sum()
        fp = (pred_boundary & ~gt_boundary).sum()
        fn = (~pred_boundary & gt_boundary).sum()

        p  = tp / (tp + fp + 1e-8)
        r  = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        bf1_list.append(f1)

    return float(np.mean(bf1_list)) if bf1_list else 0.0


# ─────────────────────────────────────────────────────────────
# 4. INFERENCE SPEED (FPS)
# ─────────────────────────────────────────────────────────────
def measure_fps(model, input_size=(1, 3, 512, 512),
                device=cfg.DEVICE, warmup=10, runs=50):
    """Measure inference FPS on GPU."""
    model.eval()
    dummy = torch.randn(*input_size).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)

    # Timed runs
    if device == 'cuda':
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(dummy)

    if device == 'cuda':
        torch.cuda.synchronize()

    elapsed = time.time() - start
    fps     = runs / elapsed
    ms      = (elapsed / runs) * 1000

    print(f"  ⚡ Inference speed: {fps:.1f} FPS | {ms:.1f} ms/image")
    return round(fps, 2), round(ms, 2)


def remap_mask(mask):
    for cls_id in cfg.IGNORE_CLASS_IDS:
        mask[mask == cls_id] = cfg.IGNORE_INDEX
    return mask

# ─────────────────────────────────────────────────────────────
# 5. FULL VALIDATION LOOP
# ─────────────────────────────────────────────────────────────
def validate(model, val_loader, device=cfg.DEVICE, compute_bf1=False):
    """
    Full validation pass — returns complete metrics dict.
    """
    model.eval()
    cm        = ConfusionMatrix(cfg.NUM_CLASSES, cfg.IGNORE_INDEX)
    bf1_scores = []

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)
            masks = remap_mask(masks)

            outputs = model(images)
            preds   = outputs.argmax(dim=1)

            cm.update(preds, masks)

            # Optional boundary F1 (slower — enable for final eval)
            if compute_bf1:
                for p, m in zip(preds.cpu().numpy(), masks.cpu().numpy()):
                    bf1_scores.append(boundary_f1(p, m))

    metrics = compute_all_metrics(cm.get_matrix())

    if compute_bf1 and bf1_scores:
        metrics['boundary_f1'] = round(float(np.mean(bf1_scores)), 4)
        print(f"  🔲 Boundary F1:     {metrics['boundary_f1']:.4f}")

    # Print summary
    print_metrics(metrics)
    return metrics, cm.get_matrix()


# ─────────────────────────────────────────────────────────────
# 6. PRINT METRICS SUMMARY
# ─────────────────────────────────────────────────────────────
def print_metrics(metrics):
    print("\n" + "="*55)
    print("  📊 SEGMENTATION EVALUATION RESULTS")
    print("="*55)
    print(f"  mIoU              : {metrics['mIoU']:.4f}  ({metrics['mIoU']*100:.2f}%)")
    print(f"  FW-IoU            : {metrics['FWIoU']:.4f}  ({metrics['FWIoU']*100:.2f}%)")
    print(f"  Pixel Accuracy    : {metrics['pixel_accuracy']:.4f}  ({metrics['pixel_accuracy']*100:.2f}%)")
    print(f"  Mean Pixel Acc    : {metrics['mean_pixel_acc']:.4f}  ({metrics['mean_pixel_acc']*100:.2f}%)")
    print(f"  Mean Precision    : {metrics['mean_precision']:.4f}")
    print(f"  Mean Recall       : {metrics['mean_recall']:.4f}")
    print(f"  Mean F1           : {metrics['mean_f1']:.4f}")
    print(f"  Mean Dice         : {metrics['mean_dice']:.4f}")
    print("-"*55)
    print(f"  {'Class':<18} {'IoU':>6} {'F1':>6} {'Dice':>6} {'Acc':>6}")
    print("-"*55)
    for i, (name, m) in enumerate(metrics['per_class'].items()):
        if i in cfg.IGNORE_CLASS_IDS:
            continue
        print(f"  {name:<18} {m['iou']:>6.3f} {m['f1']:>6.3f} "
              f"{m['dice']:>6.3f} {m['acc']:>6.3f}")
    print("="*55 + "\n")


# ─────────────────────────────────────────────────────────────
# 7. VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
def save_confusion_matrix(cm_matrix,
                           save_path='./logs/confusion_matrix.png',
                           class_names=cfg.CLASS_NAMES):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm_norm  = cm_matrix.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm  = np.divide(cm_norm, row_sums, where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(20, 18))
    im = ax.imshow(cm_norm, interpolation='nearest',   
                   cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(class_names, fontsize=8)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val   = cm_norm[i, j]
            color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, f'{val:.2f}',
                    ha='center', va='center',
                    fontsize=5, color=color)

    ax.set_xlabel('Predicted',    fontsize=12)
    ax.set_ylabel('Ground Truth', fontsize=12)
    ax.set_title('Normalized Confusion Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Confusion matrix  → {save_path}")


def save_iou_bar_chart(metrics, save_path='./logs/iou_per_class.png',
                        class_names=cfg.CLASS_NAMES):
    """Save per-class IoU bar chart."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    iou_vals = [metrics['per_class'][c]['iou'] for c in class_names]
    colors   = ['#2ecc71' if v >= 0.5 else '#e67e22' if v >= 0.25
                else '#e74c3c' for v in iou_vals]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(class_names, iou_vals, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(y=metrics['mIoU'], color='blue', linestyle='--',
               linewidth=1.5, label=f"mIoU = {metrics['mIoU']:.3f}")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('IoU Score', fontsize=12)
    ax.set_title('Per-Class IoU', fontsize=14)
    ax.legend(fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=9)

    for bar, val in zip(bars, iou_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 IoU bar chart saved → {save_path}")


def save_prediction_overlay(image_tensor, pred_mask, gt_mask,
                             save_path='./logs/prediction_sample.png'):
    """
    Save side-by-side: original image | GT mask | predicted mask.
    image_tensor: [3, H, W] normalized torch tensor
    pred_mask, gt_mask: [H, W] numpy or torch arrays
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Denormalize image
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = image_tensor.cpu().numpy().transpose(1, 2, 0)
    img  = (img * std + mean).clip(0, 1)

    if isinstance(pred_mask, torch.Tensor): pred_mask = pred_mask.cpu().numpy()
    if isinstance(gt_mask,   torch.Tensor): gt_mask   = gt_mask.cpu().numpy()

    # Map class indices → RGB colors
    def mask_to_rgb(mask):
        rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cls_idx in range(len(RUGD_PALETTE)):
            rgb[mask == cls_idx] = RUGD_PALETTE[cls_idx]
        return rgb

    pred_rgb = mask_to_rgb(pred_mask)
    gt_rgb   = mask_to_rgb(gt_mask)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(img);           axes[0].set_title('Input Image',      fontsize=13)
    axes[1].imshow(gt_rgb);        axes[1].set_title('Ground Truth',      fontsize=13)
    axes[2].imshow(pred_rgb);      axes[2].set_title('Prediction',        fontsize=13)
    for ax in axes: ax.axis('off')

    # Legend
    patches = [mpatches.Patch(color=RUGD_PALETTE[i]/255., label=cfg.CLASS_NAMES[i])
               for i in range(len(cfg.CLASS_NAMES))]
    fig.legend(handles=patches, loc='lower center', ncol=8,
               fontsize=7, bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Prediction overlay saved → {save_path}")


def save_metrics_radar(metrics, save_path='./logs/metrics_radar.png'):
    """Save a radar chart of key global metrics."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    labels = ['mIoU', 'FWIoU', 'Pixel Acc', 'Mean Acc', 'Precision', 'Recall', 'F1', 'Dice']
    values = [
        metrics['mIoU'], metrics['FWIoU'],
        metrics['pixel_accuracy'], metrics['mean_pixel_acc'],
        metrics['mean_precision'], metrics['mean_recall'],
        metrics['mean_f1'], metrics['mean_dice']
    ]

    N      = len(labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values_plot = values + values[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, values_plot, 'o-', linewidth=2, color='#3498db')
    ax.fill(angles, values_plot, alpha=0.25, color='#3498db')
    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title('Evaluation Metrics Overview', fontsize=14, pad=20)
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Radar chart saved → {save_path}")


# ─────────────────────────────────────────────────────────────
# 8. FULL EVALUATION RUNNER (call this after training)
# ─────────────────────────────────────────────────────────────
def full_evaluation(model, val_loader, device=cfg.DEVICE,
                    save_dir='./logs', compute_bf1=False):
    """
    Run the complete evaluation pipeline:
    - All metrics
    - Confusion matrix plot
    - Per-class IoU bar chart
    - Radar chart
    - Prediction overlays (first 3 samples)
    - FPS benchmark
    """
    os.makedirs(save_dir, exist_ok=True)
    print("\n🔍 Running full evaluation...\n")

    # ── Metrics ──
    metrics, cm_matrix = validate(model, val_loader, device, compute_bf1)

    # ── Plots ──
    save_confusion_matrix(cm_matrix,
                          save_path=os.path.join(save_dir, 'confusion_matrix.png'))
    save_iou_bar_chart(metrics,
                       save_path=os.path.join(save_dir, 'iou_per_class.png'))
    save_metrics_radar(metrics,
                       save_path=os.path.join(save_dir, 'metrics_radar.png'))

    # ── Sample prediction overlays ──
    model.eval()
    count = 0
    with torch.no_grad():
        for images, masks in val_loader: 
            for i in range(min(3, images.size(0))):
                out  = model(images[i:i+1].to(device))
                pred = out.argmax(dim=1)[0]
                save_prediction_overlay(
                    images[i], pred, masks[i],
                    save_path=os.path.join(save_dir, f'pred_sample_{count}.png'))
                count += 1
                if count >= 3:
                    break
            if count >= 3:
                break

    # ── FPS ──
    fps, ms = measure_fps(model, device=device)
    metrics['fps'] = fps
    metrics['ms_per_image'] = ms

    print(f"\n✅ Full evaluation complete. All outputs saved to: {save_dir}/")
    return metrics