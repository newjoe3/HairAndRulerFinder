"""Predict hair/ruler masks for a folder of dermoscopy images.

Each image is resized to 448x448 (PIL bilinear), run through the network with
5-way test-time augmentation (original, rot90 cw/ccw, horizontal/vertical
flip), the five probability maps are averaged, resized back to the original
image size (PIL bicubic) and saved as an 8-bit probability map
(<name>_hairmask.tif). Threshold at 128 (=0.5) to get the binary mask, or
pass --binary.

    python -m chimeranet.predict --weights runs/effunetg4/final.h5 \
                                 --input data/images --output preds/
    python -m chimeranet.predict ... --csv splits/dataset_isic1300v2_new.csv --subset test
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .model import build_model

EXTS = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')


def tta5(img):
    return np.stack([img,
                     cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                     cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
                     cv2.flip(img, 1),
                     cv2.flip(img, 0)])


def inverse_tta5(p):
    return np.stack([p[0],
                     cv2.rotate(p[1], cv2.ROTATE_90_COUNTERCLOCKWISE),
                     cv2.rotate(p[2], cv2.ROTATE_90_CLOCKWISE),
                     cv2.flip(p[3], 1),
                     cv2.flip(p[4], 0)])


def predict_image(model, img, size=448, tta=5):
    """img: PIL RGB image. Returns uint8 probability map at the original size.

    Mirrors the final research script (predict_mask_with_aug_unet_seg_from_dir.py):
    PIL bilinear resize in, mean of the TTA outputs, truncate to uint8 at model
    resolution, PIL (bicubic) resize back to the original size.
    """
    w, h = img.size
    x = np.asarray(img.resize((size, size), Image.BILINEAR))
    batch = tta5(x) if tta == 5 else x[None]
    pred = model.predict(batch.astype(np.float32), verbose=0)[..., 0]
    if tta == 5:
        pred = inverse_tta5(pred)
    prob = pred.mean(axis=0)
    out = Image.fromarray((prob * 255).astype(np.uint8))
    return np.asarray(out.resize((w, h)))  # PIL default resample = bicubic


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--input', required=True, help='image directory')
    p.add_argument('--output', required=True)
    p.add_argument('--csv', help='split csv; use with --subset')
    p.add_argument('--subset', default='test', help="csv 'set' value (default: test)")
    p.add_argument('--tta', type=int, default=5, choices=[1, 5])
    p.add_argument('--size', type=int, default=448)
    p.add_argument('--binary', action='store_true', help='save 0/255 binary masks')
    args = p.parse_args()

    model = build_model((args.size, args.size, 3), pretrained=None)
    model.load_weights(args.weights)
    os.makedirs(args.output, exist_ok=True)

    if args.csv:
        df = pd.read_csv(args.csv)
        ids = df[df['set'] == args.subset]['image'].tolist()
        files = [next(f for f in (i + e for e in EXTS) if os.path.exists(os.path.join(args.input, f)))
                 for i in ids]
    else:
        files = sorted(f for f in os.listdir(args.input) if f.lower().endswith(EXTS))

    for n, f in enumerate(files, 1):
        img = Image.open(os.path.join(args.input, f)).convert('RGB')
        out = predict_image(model, img, args.size, args.tta)
        if args.binary:
            out = ((out >= 128) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(args.output, os.path.splitext(f)[0] + '_hairmask.tif'), out)
        if n % 25 == 0 or n == len(files):
            print(f'{n}/{len(files)}')


if __name__ == '__main__':
    main()
