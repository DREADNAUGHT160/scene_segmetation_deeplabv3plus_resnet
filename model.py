import sys
import os 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

import segmentation_models_pytorch as smp
from config import cfg

WEIGHTS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'deeplabv3plus_resnet101_imagenet.pth'
)

def get_model():
    model = smp.DeepLabV3Plus(
        encoder_name = cfg.ENCODER,
        encoder_weights = None,
        in_channels = 3,
        classes = cfg.NUM_CLASSES,
        activation = None
    )

    if os.path.exists(WEIGHTS_FILE):
        state_dict = torch.load(WEIGHTS_FILE, map_location='cpu')
        model.load_state_dict(state_dict)
        print(f"Pretrained weigths loaded from local file")
    else:
        print(f"Weights file not found - training from scratch")
        print(f" Expected:{WEIGHTS_FILE}")


    return model