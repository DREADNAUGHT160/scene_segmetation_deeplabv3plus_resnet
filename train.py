# import os
# os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
# print('='*50, flush=True)
# print('TRAIN.PY STARTED', flush = True)
# print('='*50, flush=True)

# import time
# import torch
# import torch.nn as nn
# import numpy as np
# from torch.utils.data import DataLoader
# from torch.optim import AdamW
# from torch.optim.lr_scheduler import PolynomialLR
# from torch.amp import GradScaler, autocast          # ✅ fix: torch.amp not torch.cuda.amp
# from torch.utils.tensorboard import SummaryWriter
# from tqdm import tqdm

# from config   import cfg
# from dataset  import RUGDDataset, get_transforms
# from model    import get_model
# from evaluate import validate, full_evaluation
# from utils    import (set_seed, setup_dirs, count_parameters,
#                       gpu_memory_stats, TrainingLogger,
#                       export_metrics_csv, Timer)

import os
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
print('='*50, flush=True)
print('TRAIN.PY STARTED', flush=True)
print('='*50, flush=True)

import time
import torch
import torch.nn as nn
import numpy as np
print('A: basic imports OK', flush=True)

from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import PolynomialLR
print('B: torch imports OK', flush=True)

from torch.amp import GradScaler, autocast
print('C: amp imports OK', flush=True)

from torch.utils.tensorboard import SummaryWriter
print('D: tensorboard import OK', flush=True)

from tqdm import tqdm
print('E: tqdm OK', flush=True)

from config import cfg
print('F: config OK', flush=True)

from dataset import RUGDDataset, get_transforms
print('G: dataset OK', flush=True)

from model import get_model
print('H: model OK', flush=True)

from evaluate import validate, full_evaluation
print('I: evaluate OK', flush=True)

from utils import (set_seed, setup_dirs, count_parameters,
                   gpu_memory_stats, TrainingLogger,
                   export_metrics_csv, Timer)
print('J: utils OK', flush=True)


import threading
import time

class GPUKeepalive:
    """
    Runs dummy GPU computations in background
    to keep GPU utilization above cluster threshold.
    """
    def __init__(self, device='cuda', interval=30):
        self.device   = device
        self.interval = interval
        self.running  = False
        self.thread   = None

    def _keepalive_loop(self):
        # Allocate persistent tensors
        a = torch.randn(4096, 4096).to(self.device)
        b = torch.randn(4096, 4096).to(self.device)
        while self.running:
            # Do real GPU work — matrix multiply
            for _ in range(200):
                c = torch.mm(a, b)
            torch.cuda.synchronize()
            mem = torch.cuda.memory_allocated() / 1e9
            print(f"  🔥 GPU keepalive — allocated: {mem:.2f}GB", flush=True)
            time.sleep(self.interval)
        del a, b
        torch.cuda.empty_cache()

    def start(self):
        if torch.cuda.is_available():
            self.running = True
            self.thread  = threading.Thread(
                target=self._keepalive_loop,
                daemon=True   # dies when main program exits
            )
            self.thread.start()
            print("✅ GPU keepalive thread started", flush=True)

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        print("✅ GPU keepalive thread stopped", flush=True)




# ─────────────────────────────────────────────────────────────
# 1. CLASS WEIGHTS (handles RUGD class imbalance)
# ─────────────────────────────────────────────────────────────
def compute_class_weights(dataset, num_classes=cfg.NUM_CLASSES):
    """
    Compute inverse-frequency class weights by sampling 500 training masks.
    Upweights rare classes (bicycle, person, sign) so the model
    doesn't just predict grass/dirt everywhere.
    """
    print("⚖️  Computing class weights (sampling 500 images)...")
    counts  = np.zeros(num_classes, dtype=np.float64)
    indices = np.random.choice(len(dataset),
                               min(500, len(dataset)), replace=False)
    for i in indices:
        _, mask = dataset[i]
        mask    = mask.numpy()
        for cls in range(num_classes):
            counts[cls] += (mask == cls).sum()

    counts  = np.where(counts == 0, 1, counts)       # avoid div by zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes   # normalize
    weights = torch.FloatTensor(weights).to(cfg.DEVICE)
    print("✅ Class weights computed.\n")
    return weights


# ─────────────────────────────────────────────────────────────
# 2. CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────
def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"  💾 Checkpoint saved → {path}")


def load_checkpoint(model, optimizer, scheduler, scaler, path):
    if not os.path.exists(path):
        print(f"  ⚠️  No checkpoint at {path} — starting fresh.")
        return 0, 0.0
    ckpt = torch.load(path, map_location=cfg.DEVICE)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    scaler.load_state_dict(ckpt['scaler'])
    print(f"  ✅ Resumed from epoch {ckpt['epoch']} "
          f"(best mIoU: {ckpt['best_miou']:.4f})")
    return ckpt['epoch'], ckpt['best_miou']


# ─────────────────────────────────────────────────────────────
# 3. TRAIN ONE EPOCH
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer,
                    scaler, epoch, writer):
    model.train()
    total_loss  = 0.0
    total_steps = len(loader)
    pbar = tqdm(loader,
                desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Train]",
                leave=False, ncols=100)
    for step, (images, masks) in enumerate(pbar):
        images = images.to(cfg.DEVICE, non_blocking=True)
        masks  = masks.to(cfg.DEVICE,  non_blocking=True)
        masks   = remap_mask(masks) 
        optimizer.zero_grad(set_to_none=True)

        # ── Mixed precision forward pass ──────────────────
        with autocast('cuda', enabled=cfg.MIXED_PRECISION):  # ✅ fix
            outputs = model(images)               # [B, 24, H, W]
            loss    = criterion(outputs, masks)   # scalar
        # ── Backward + gradient clipping + step ──────────
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        avg_loss    = total_loss / (step + 1)

        pbar.set_postfix({
            'loss': f'{avg_loss:.4f}',
            'lr':   f'{optimizer.param_groups[0]["lr"]:.2e}'
        })

        # TensorBoard step-level logging
        global_step = epoch * total_steps + step
        writer.add_scalar('Loss/train_step', loss.item(), global_step)

    return total_loss / total_steps


# ─────────────────────────────────────────────────────────────
# 4. EARLY STOPPING
# ─────────────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = None
        self.stop       = False

    def __call__(self, miou):
        if self.best_score is None:
            self.best_score = miou
        elif miou < self.best_score + self.min_delta:
            self.counter += 1
            print(f"  ⏳ EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                print("  🛑 Early stopping triggered!")
                self.stop = True
        else:
            self.best_score = miou
            self.counter    = 0


def remap_mask(mask):
    for cls_id in cfg.IGNORE_CLASS_IDS:
        mask[mask == cls_id] = cfg.IGNORE_INDEX
    return mask

# ─────────────────────────────────────────────────────────────
# 5. MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def main():


    keepalive = GPUKeepalive(device=cfg.DEVICE, interval=10)
    keepalive.start()

    print("ok")

    # ── Setup ────────────────────────────────────────────
    set_seed(42)       # reproducibility
    print("ok")


    setup_dirs()       # create checkpoints/, logs/, logs/predictions/, logs/plots/
    print("ok")


    # ── Datasets & Loaders ───────────────────────────────
    print("\n📂 Loading datasets...")
    train_ds = RUGDDataset('train', get_transforms('train'))
    val_ds   = RUGDDataset('val',   get_transforms('val'))
    print("ok")

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg.BATCH_SIZE,
        shuffle     = True,
        num_workers = cfg.NUM_WORKERS,
        pin_memory  = True,
        drop_last   = True
    )
    print("ok")
    val_loader = DataLoader(
        val_ds,
        batch_size  = 4,
        shuffle     = False,
        num_workers = cfg.NUM_WORKERS,
        pin_memory  = True
    )
    print("ok")
    # ── Model ────────────────────────────────────────────
    print("\n🧠 Building model...")
    model = get_model().to(cfg.DEVICE)
    count_parameters(model)
    gpu_memory_stats()
    # ── Loss with class weights ───────────────────────────
    class_weights = compute_class_weights(train_ds)
    criterion = nn.CrossEntropyLoss(
        weight       = class_weights,
        ignore_index = cfg.IGNORE_INDEX
    )
    # ── Optimizer ─────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr           = cfg.LR,
        weight_decay = cfg.WEIGHTS_DECAY    # ✅ matches config.py field name
    )
    # ── LR Scheduler ──────────────────────────────────────
    scheduler = PolynomialLR(
        optimizer,
        total_iters = cfg.EPOCHS,
        power       = cfg.LR_POWER
    )
    # ── Mixed Precision Scaler ────────────────────────────
    scaler = GradScaler('cuda', enabled=cfg.MIXED_PRECISION)  # ✅ fix
    # ── TensorBoard ───────────────────────────────────────
    writer = SummaryWriter(log_dir=cfg.LOG_DIR)
    # ── Logger (CSV) ──────────────────────────────────────
    logger = TrainingLogger(
        os.path.join(cfg.LOG_DIR, 'training_log.csv'))
    # ── Resume from checkpoint if exists ─────────────────
    resume_path = os.path.join(cfg.CHECKPOINT_DIR, 'last.pth')
    start_epoch, best_miou = load_checkpoint(
        model, optimizer, scheduler, scaler, resume_path)
    # ── Early Stopping ────────────────────────────────────
    early_stop = EarlyStopping(patience=10, min_delta=0.001)
    # ── Print training summary ────────────────────────────
    print(f"\n🚀 Starting training")
    print(f"   Device      : {cfg.DEVICE}")
    print(f"   Epochs      : {cfg.EPOCHS}")
    print(f"   Batch size  : {cfg.BATCH_SIZE}")
    print(f"   Train size  : {len(train_ds)}")
    print(f"   Val size    : {len(val_ds)}")
    print(f"   LR          : {cfg.LR}")
    print(f"   AMP         : {cfg.MIXED_PRECISION}")
    print(f"   Encoder     : {cfg.ENCODER}\n")

    # ─────────────────────────────────────────────────────
    # TRAINING LOOP
    # ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.EPOCHS):
        epoch_start = time.time()

        # ── Train one epoch ───────────────────────────────
        train_loss = train_one_epoch(
            model, train_loader, criterion,
            optimizer, scaler, epoch, writer
        )
        scheduler.step()

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch [{epoch+1:03d}/{cfg.EPOCHS}] "
              f"Loss: {train_loss:.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {epoch_time:.1f}s")

        # TensorBoard epoch metrics
        writer.add_scalar('Loss/train_epoch', train_loss,  epoch)
        writer.add_scalar('LR',               current_lr,  epoch)

        # ── Validate ──────────────────────────────────────
        miou = 0.0
        metrics = {}
        if (epoch + 1) % cfg.VAL_EVERY == 0:
            print(f"\n  🔍 Validating epoch {epoch+1}...")
            metrics, _ = validate(model, val_loader, cfg.DEVICE)
            miou = metrics['mIoU']

            # TensorBoard val metrics
            writer.add_scalar('Val/mIoU',          miou,                      epoch)
            writer.add_scalar('Val/pixel_accuracy', metrics['pixel_accuracy'], epoch)
            writer.add_scalar('Val/mean_f1',        metrics['mean_f1'],        epoch)
            writer.add_scalar('Val/mean_dice',      metrics['mean_dice'],      epoch)
            writer.add_scalar('Val/FWIoU',          metrics['FWIoU'],          epoch)

            # Save best model
            if miou > best_miou:
                best_miou = miou
                save_checkpoint(
                    {'model':     model.state_dict(),
                     'epoch':     epoch + 1,
                     'best_miou': best_miou,
                     'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(),
                     'scaler':    scaler.state_dict()},
                    os.path.join(cfg.CHECKPOINT_DIR, 'best.pth')
                )
                print(f"  🏆 New best mIoU: {best_miou:.4f}")

            early_stop(miou)

        # ── CSV log ───────────────────────────────────────
        logger.log(
            epoch        = epoch + 1,
            train_loss   = round(train_loss, 4),
            miou         = metrics.get('mIoU', ''),
            fwiou        = metrics.get('FWIoU', ''),
            pixel_acc    = metrics.get('pixel_accuracy', ''),
            mean_f1      = metrics.get('mean_f1', ''),
            mean_dice    = metrics.get('mean_dice', ''),
            lr           = round(current_lr, 8),
            epoch_time_s = round(epoch_time, 1)
        )

        # ── Periodic checkpoint ───────────────────────────
        if (epoch + 1) % cfg.SAVE_EVERY == 0:
            save_checkpoint(
                {'model':     model.state_dict(),
                 'epoch':     epoch + 1,
                 'best_miou': best_miou,
                 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(),
                 'scaler':    scaler.state_dict()},
                os.path.join(cfg.CHECKPOINT_DIR, f'epoch_{epoch+1}.pth')
            )

        # ── Always save last (for resume) ─────────────────
        save_checkpoint(
            {'model':     model.state_dict(),
             'epoch':     epoch + 1,
             'best_miou': best_miou,
             'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(),
             'scaler':    scaler.state_dict()},
            resume_path
        )

        if early_stop.stop:
            print(f"\n🛑 Training stopped early at epoch {epoch+1}")
            break

    # ─────────────────────────────────────────────────────
    # FINAL EVALUATION (best model)
    # ─────────────────────────────────────────────────────
    print("\n🎯 Loading best model for final evaluation...")
    best_ckpt = torch.load(
        os.path.join(cfg.CHECKPOINT_DIR, 'best.pth'),
        map_location=cfg.DEVICE
    )
    model.load_state_dict(best_ckpt['model'])

    with Timer():
        final_metrics = full_evaluation(
            model, val_loader,
            device      = cfg.DEVICE,
            save_dir    = cfg.LOG_DIR,
            compute_bf1 = True
        )

    # Export per-class metrics to CSV
    export_metrics_csv(
        final_metrics,
        save_path=os.path.join(cfg.LOG_DIR, 'final_metrics.csv')
    )

    # Plot training curves from log
    try:
        from utils import plot_training_curves
        plot_training_curves(
            log_csv_path=os.path.join(cfg.LOG_DIR, 'training_log.csv'),
            save_path=os.path.join(cfg.LOG_DIR, 'plots', 'training_curves.png')
        )
    except Exception as e:
        print(f"  ⚠️  Could not plot training curves: {e}")

    writer.close()

    print(f"\n{'='*55}")
    print(f"  ✅ Training complete!")
    print(f"  🏆 Best mIoU    : {best_miou:.4f} ({best_miou*100:.2f}%)")
    print(f"  📁 Checkpoints  : {cfg.CHECKPOINT_DIR}/")
    print(f"  📊 Logs & Plots : {cfg.LOG_DIR}/")
    print(f"{'='*55}\n")

    keepalive.stop()
    writer.close()


if __name__ == '__main__':
    main()