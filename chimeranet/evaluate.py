"""Score predicted masks against ground truth on the held-out test split.

Per-image Jaccard / Dice are averaged over images (same definitions as the
original evaluation; an image with empty GT and empty prediction scores 0).
Reported twice: plain, and after removing the thin false-positive lines the
network sometimes draws along the image border.

    python -m chimeranet.evaluate --preds preds/ --gt data/masks
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from .data import DEFAULT_SPLIT, find_mask


def remove_fp_lines_at_border(mask, width=5, thresh=0.2):
    mask = mask.copy()
    half = width // 2 + 1
    if mask[:width, :].sum() > 248 and mask[half:width + half, :].sum() / mask[:width, :].sum() < thresh:
        mask[:width, :] = 0
    if mask[-width:, :].sum() > 248 and mask[-width - half:-half, :].sum() / mask[-width:, :].sum() < thresh:
        mask[-width:, :] = 0
    if mask[:, :width].sum() > 186 and mask[:, half:half + width].sum() / mask[:, :width].sum() < thresh:
        mask[:, :width] = 0
    if mask[:, -width:].sum() > 186 and mask[:, -width - half:-half].sum() / mask[:, -width:].sum() < thresh:
        mask[:, -width:] = 0
    return mask


def scores(gt, pred):
    gt, pred = gt.astype(np.float64), pred.astype(np.float64)
    tp = (gt * pred).sum()
    fp = ((1 - gt) * pred).sum()
    fn = (gt * (1 - pred)).sum()
    return {'jaccard': tp / (tp + fp + fn + 1e-6),
            'dice': 2 * tp / (2 * tp + fp + fn + 1e-6),
            'precision': tp / (tp + fp + 1e-6),
            'recall': tp / (tp + fn + 1e-6)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preds', required=True)
    p.add_argument('--gt', required=True)
    p.add_argument('--csv', default=DEFAULT_SPLIT)
    p.add_argument('--subset', default='test')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--out-csv', default=None, help='optional per-image csv')
    args = p.parse_args()

    ids = pd.read_csv(args.csv).query('set == @args.subset')['image'].tolist()
    rows = []
    for i in ids:
        pred = cv2.imread(find_mask(args.preds, i), 0) / 255.
        gt = cv2.imread(find_mask(args.gt, i), 0) / 255.
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        pred, gt = pred >= args.threshold, gt >= args.threshold
        plain = scores(gt, pred)
        fpl = scores(gt, remove_fp_lines_at_border(pred))
        rows.append({'image': i, **plain,
                     'jaccard_fplrem': fpl['jaccard'], 'dice_fplrem': fpl['dice']})

    df = pd.DataFrame(rows)
    print(f'{len(df)} images, threshold {args.threshold}')
    print(df.drop(columns='image').mean().round(4).to_string())
    if args.out_csv:
        df.to_csv(args.out_csv, index=False)


if __name__ == '__main__':
    main()
