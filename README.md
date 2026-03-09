# Scene Segmentation with DeepLabV3+ (ResNet-101)

Semantic segmentation of outdoor/off-road scenes using **DeepLabV3+** with a **ResNet-101** encoder, trained on the [RUGD dataset](http://rugd.vision/).

---

## Overview

This project implements pixel-wise semantic segmentation for unstructured outdoor environments (trails, parks, creek beds, etc.). It targets 24 semantic classes such as dirt, grass, trees, rocks, and more — making it suitable for autonomous navigation in off-road settings.

**Key features:**
- DeepLabV3+ architecture via `segmentation_models_pytorch`
- ResNet-101 encoder with ImageNet pretraining
- Mixed-precision training (AMP) for GPU efficiency
- Polynomial learning rate decay
- TensorBoard logging
- HPC/cluster job submission via LSF (`bsub`)

---

## Dataset: RUGD

The [RUGD (Robot Unstructured Ground Dataset)](http://rugd.vision/) contains labeled video sequences from outdoor environments.

**Dataset structure expected:**
```
RUGD_dataset/
├── RUGD_frames-with-annotations/
│   ├── creek/
│   ├── park-1/
│   └── ...
└── RUGD_annotations/
    ├── creek/
    ├── park-1/
    └── ...
```

**Splits used:**

| Split | Sequences |
|-------|-----------|
| Train | creek, park-1/2/3/4, trail, trail-3/4/5 |
| Val   | park-8, trail-6/7 |
| Test  | park-9, trail-9/10/11/12/13/14/15 |

---

## Classes (24)

| ID | Class     | ID | Class     | ID | Class    |
|----|-----------|----|-----------|----|----------|
| 0  | void      | 8  | vehicle   | 16 | bicycle  |
| 1  | dirt      | 9  | container | 17 | person   |
| 2  | sand      | 10 | asphalt   | 18 | fence    |
| 3  | grass     | 11 | gravel    | 19 | bush     |
| 4  | tree      | 12 | building  | 20 | sign     |
| 5  | pole      | 13 | mulch     | 21 | rock     |
| 6  | water     | 14 | rock-bed  | 22 | bridge   |
| 7  | sky       | 15 | log       | 23 | concrete |

---

## Project Structure

```
.
├── config.py        # All hyperparameters and dataset paths
├── dataset.py       # RUGD dataset loader and augmentations
├── model.py         # DeepLabV3+ model definition
├── train.py         # Training loop
├── evaluate.py      # Validation and full evaluation logic
├── utils.py         # Helpers: seeding, logging, metrics export
├── train_job.sh     # LSF cluster job submission script
└── pyproject.toml   # Project metadata
```

---

## Installation

**Requirements:** Python >= 3.10, CUDA-capable GPU recommended.

```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install albumentations
pip install tensorboard tqdm pillow numpy
```

---

## Configuration

Edit `config.py` before training:

```python
DATA_ROOT       = '/path/to/RUGD_dataset'
CHECKPOINT_DIR  = '/path/to/checkpoints'
LOG_DIR         = '/path/to/logs'

NUM_CLASSES     = 24
IMAGE_SIZE      = 512
ENCODER         = 'resnet101'

EPOCHS          = 50
BATCH_SIZE      = 64
LR              = 6e-5
```

---

## Training

**Local:**
```bash
python train.py
```

**HPC cluster (LSF):**
```bash
bsub < train_job.sh
```

Training logs and checkpoints are saved to the directories specified in `config.py`. TensorBoard logs can be viewed with:
```bash
tensorboard --logdir logs/
```

---

## Pretrained Weights

Place a pretrained weights file at the project root:
```
deeplabv3plus_resnet101_imagenet.pth
```

If the file is not found, the model trains from scratch.

---

## Model Architecture

- **Architecture:** DeepLabV3+
- **Encoder:** ResNet-101
- **Input:** RGB images (3 channels), resized to 512×512
- **Output:** Per-pixel class logits (24 classes)
- **Optimizer:** AdamW (`lr=6e-5`, `weight_decay=1e-4`)
- **Scheduler:** Polynomial LR decay (power=0.9)
- **Mixed Precision:** Enabled via `torch.amp`
