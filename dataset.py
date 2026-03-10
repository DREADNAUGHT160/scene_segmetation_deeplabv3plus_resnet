import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import cfg



RUGD_COLOR_MAP = {
    (0,   0,   0)    :   0,      #void
    (108, 64,  20 )  :   1,      # dirt
    (255, 229, 204 ) :   2,      # sand
    (0,   102, 0 )   :   3,      # grass
    (0,   255, 0 )   :   4,      # tree
    (0,   153, 153 ) :   5,      # pole
    (0,   128, 255 ) :   6,      # water
    (0,   0,   255 ) :   7,      # sky
    (255, 255, 0 )   :   8,      # vehicle
    (255, 0,   127 ) :   9,      # container
    (64,  64,  64 )  :   10,     # asphalt
    (255, 128, 0 )   :   11,     # gravel
    (255, 0,   0 )   :   12,     # building
    (153, 76,  0 )   :   13,     # mulch
    (102, 102, 0 )   :   14,     # rock-bed
    (102, 0,   0 )   :   15,     # log
    (0,   255, 128 ) :   16,     # bicycle
    (204, 153, 255 ) :   17,     # person
    (102, 0,   255 ) :   18,     # fence
    (255, 153, 204 ) :   19,     # bush
    (0,   102, 255 ) :   20,     # sign
    (0,   255, 255 ) :   21,     # rock
    (0,   255, 153 ) :   22,     # bridge
    (0,   51,  102 ) :   23     # concrete
 
}

# LOOKUP_TABLE = np.zeros((256, 256, 256), dtype=np.uint8)

# LOOKUP_TABLE[:] = cfg.IGNORE_INDEX
# for(r, g, b), idx in RUGD_COLOR_MAP.items():
#     name = cfg.CLASS_NAMES[idx] if idx < len(cfg.CLASS_NAMES) else None
#     if name in cfg.IGNORE_CLASSES:
#         LOOKUP_TABLE[r, g, b] = cfg.IGNORE_INDEX
#     else:
#         LOOKUP_TABLE[r, g, b] = idx


# def rgb_mask_to_class(rgb_mask):
#     """converting RGB annotations image to single-channel class index."""
#     h, w, _ = rgb_mask.shape
#     class_mask = np.full((h, w), cfg.IGNORE_INDEX, dtype=np.uint8)
#     for color, idx in RUGD_COLOR_MAP.items():
#         match = np.all(rgb_mask == np.array(color), axis=-1)
#         class_mask[match] = idx
#     return class_mask


LOOKUP_TABLE = np.zeros((256, 256, 256), dtype=np.uint8)
LOOKUP_TABLE[:] = cfg.IGNORE_INDEX
for (r, g, b), idx in RUGD_COLOR_MAP.items():
    LOOKUP_TABLE[r, g, b] = idx

def rgb_mask_to_class(rgb_mask):
    """Fast vectorized RGB → class index using lookup table."""
    return LOOKUP_TABLE[
        rgb_mask[:, :, 0],
        rgb_mask[:, :, 1],
        rgb_mask[:, :, 2]
    ]
    
class RUGDDataset(Dataset):
    def __init__(self,split='train', transform=None):
        self.transform = transform
        self.images, self.masks = [], []
        self._load_split(split)
        print(f"[{split}] {len(self.images)} sample loaded.")


    def _load_split(self, split):
        sequences = cfg.SPLITS[split]
        for seq in sequences:
            img_dir = os.path.join(cfg.DATA_ROOT, 'RUGD_frames-with-annotations', seq)
            ann_dir = os.path.join(cfg.DATA_ROOT, 'RUGD_annotations', seq)


            if not os.path.exists(img_dir):
                print(f" missing sequence : {seq}")
                continue

            for fname in sorted(os.listdir(img_dir)):
                if fname.endswith('.png'):
                    self.images.append(os.path.join(img_dir, fname))
                    self.masks.append(os.path.join(ann_dir, fname))


    def __len__(self):
        return len(self.images)


    def __getitem__(self, idx):
        image = np.array(Image.open(self.images[idx]).convert('RGB'))
        mask = np.array(Image.open(self.masks[idx]).convert('RGB'))
        mask = rgb_mask_to_class(mask)


        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']


        return image, mask.long()


def get_transforms(split='train'):
    size = cfg.IMAGE_SIZE
    if split == 'train':
        return A.Compose([
            A.RandomResizedCrop(size, size=(size, size), scale=(0.5, 1.0),p = 1.0),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
            A.GaussianBlur(p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    else:
        return A.Compose([
            A.Resize(size, size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])