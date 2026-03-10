import torch 
import os



class Config:
    DATA_ROOT = '/home/phd_li/Evin/projects/segmentation_deep_v3/RUGD_dataset'
    CHECKPOINT_DIR = '/home/phd_li/Evin/projects/segmentation_deep_v3/checkpoints'
    LOG_DIR = '/home/phd_li/Evin/projects/segmentation_deep_v3/logs'



    NUM_CLASSES = 24
    IGNORE_INDEX = 255
    IMAGE_SIZE = 512



    ENCODER = 'resnet101'
    ENCODER_WEIGHTS = 'imagenet'

    EPOCHS = 50 
    BATCH_SIZE = 16
    NUM_WORKERS = 0
    LR = 6e-5
    WEIGHTS_DECAY = 1e-4
    LR_POWER = 0.9

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    MIXED_PRECISION = True

    SAVE_EVERY = 5
    VAL_EVERY = 1


    SPLITS  = {
        'train' : [
            'creek', 'park-1', 'park-2', 'park-3', 'park-4',
            'trail', 'trail-3', 'trail-4', 'trail-5'
        ],

        'val' : [
            'park-8', 'trail-6', 'trail-7'
        ],

        'test' :[
            'park-9', 'trail-9', 'trail-10', 'trail-11',
            'trail-12', 'trail-13', 'trail-14', 'trail-15'
        ]
    }

    CLASS_NAMES = [
        'void', 'dirt', 'sand', 'grass', 'tree', 'pole', 'water',
        'sky', 'vehicle', 'container', 'asphalt', 'gravel', 'building', 'mulch',
        'rock-bed', 'log', 'bicycle', 'person', 'fence', 'bush', 'sign','rock', 'bridge', 'concrete'
    ]

    IGNORE_CLASS_IDS = [0, 16, 18, 20, 21, 22, 23]

    # CLASS_NAMES = [
    #     'void', 'dirt', 'sand', 'grass', 'tree', 'pole', 'water',
    #     'sky', 'vehicle', 'container', 'asphalt', 'gravel', 'building', 'mulch',
    #     'rock-bed', 'log', 'person','bush'
    # ]

    # IGNORE_CLASSES = ['bicycle', 'fence', 'concrete', 'rock', 'bridge', 'sign']

cfg = Config()