"""Data loading and augmentation for hair segmentation."""
import os
from pathlib import Path

import albumentations as albu
import cv2
import numpy as np
import pandas as pd
from tensorflow import keras

# <repo>/splits/dataset_isic1300v2_new.csv, independent of the working directory
DEFAULT_SPLIT = str(Path(__file__).resolve().parents[1] / 'splits' / 'dataset_isic1300v2_new.csv')

IMAGE_EXT = '.jpg'
MASK_SUFFIXES = ('_hairmask.tif', '_hairmask.tiff')  # both spellings are accepted


def find_mask(masks_dir, image_id):
    """Path of the mask for `image_id` (.tif or .tiff), or None if absent."""
    for suffix in MASK_SUFFIXES:
        path = os.path.join(masks_dir, image_id + suffix)
        if os.path.exists(path):
            return path
    return None


def read_split(csv_path, sets):
    """Image ids whose 'set' column is in `sets` (e.g. ['train', 'val'])."""
    df = pd.read_csv(csv_path)
    return df[df['set'].isin(sets)]['image'].tolist()


def load_image(path, size):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != size:
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return img  # uint8 RGB


def load_mask(path, size):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask.shape != size:
        mask = cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        mask = ((mask >= 128) * 255).astype(np.uint8)
    return mask  # uint8 0/255


def make_augmentation():
    """Online augmentation used by the final model ('v0')."""
    return albu.Compose([
        albu.HorizontalFlip(),
        albu.VerticalFlip(),
        albu.ShiftScaleRotate(rotate_limit=90, shift_limit=0.15, scale_limit=0,
                              border_mode=cv2.BORDER_CONSTANT, value=0),
    ])


class HairSequence(keras.utils.Sequence):
    """Keeps all resized images in RAM (uint8) and yields augmented batches.

    Images are returned as float32 in 0-255 (the model normalises internally),
    masks as float32 in {0, 1}. The last incomplete batch is dropped, as in the
    original code.
    """

    def __init__(self, ids, images_dir, masks_dir, size=(448, 448),
                 batch_size=16, augment=True, shuffle=True):
        self.size, self.batch_size, self.shuffle = size, batch_size, shuffle
        self.aug = make_augmentation() if augment else None

        missing = [i for i in ids
                   if not os.path.exists(os.path.join(images_dir, i + IMAGE_EXT))
                   or find_mask(masks_dir, i) is None]
        if missing:
            raise FileNotFoundError(
                f'{len(missing)} image/mask files missing, e.g. {missing[:3]}')

        self.images = np.stack([load_image(os.path.join(images_dir, i + IMAGE_EXT), size)
                                for i in ids])
        self.masks = np.stack([load_mask(find_mask(masks_dir, i), size)
                               for i in ids])
        self.indexes = np.arange(len(ids))
        self.on_epoch_end()

    def __len__(self):
        return len(self.indexes) // self.batch_size

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, idx):
        sel = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        x = self.images[sel].astype(np.float32)
        y = (self.masks[sel] / 255.).astype(np.float32)[..., None]
        if self.aug is not None:
            for i in range(len(sel)):
                out = self.aug(image=x[i], mask=y[i])
                x[i], y[i] = out['image'], out['mask']
        return x, y
