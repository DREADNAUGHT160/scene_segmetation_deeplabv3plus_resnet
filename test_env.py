import os
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'

print('STEP 1: env set', flush=True)

from config import cfg
print('STEP 2: config OK', flush=True)

from dataset import RUGDDataset, get_transforms
print('STEP 3: dataset imported', flush=True)

train_ds = RUGDDataset('train', get_transforms('train'))
print('STEP 4: dataset loaded:', len(train_ds), flush=True)

from model import get_model
print('STEP 5: model imported', flush=True)

model = get_model().to(cfg.DEVICE)
print('STEP 6: model loaded', flush=True)

from train import compute_class_weights
print('STEP 7: computing class weights...', flush=True)

weights = compute_class_weights(train_ds)
print('STEP 8: weights done', flush=True)

from torch.utils.data import DataLoader
train_loader = DataLoader(
    train_ds,
    batch_size  = 2,
    shuffle     = True,
    num_workers = 0        # ✅ 0 workers to avoid multiprocessing issues
)
print('STEP 9: dataloader OK', flush=True)

import torch
images, masks = next(iter(train_loader))
print('STEP 10: first batch OK — images:', images.shape,
      'masks:', masks.shape, flush=True)

out = model(images.to(cfg.DEVICE))
print('STEP 11: forward pass OK — output:', out.shape, flush=True)

import torch.nn as nn
criterion = nn.CrossEntropyLoss(
    weight       = weights,
    ignore_index = cfg.IGNORE_INDEX
)
loss = criterion(out, masks.to(cfg.DEVICE))
print('STEP 12: loss OK —', round(loss.item(), 4), flush=True)

loss.backward()
print('STEP 13: backward pass OK', flush=True)

print('='*50, flush=True)
print('✅ ALL STEPS PASSED — ready to train!', flush=True)
print('='*50, flush=True)