"""Train the hair/ruler segmentation model.

Final-model recipe (default): train on train+val (1066 images), 153 epochs,
no validation, save the last-epoch weights. 153 was the epoch picked by
5-fold cross-validation.

    python -m chimeranet.train --images data/images --masks data/masks

Sanity-check / model-selection mode: train on 'train' only, monitor 'val',
keep the best-Jaccard checkpoint as well.

    python -m chimeranet.train --images ... --masks ... --validate --epochs 200
"""
import argparse
import os
import random

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from .data import DEFAULT_SPLIT, HairSequence, read_split
from .losses import dice_loss, jacard
from .model import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True, help='dir with <image_id>.jpg')
    p.add_argument('--masks', required=True, help='dir with <image_id>_hairmask.tif')
    p.add_argument('--csv', default=DEFAULT_SPLIT)
    p.add_argument('--out', default=None, help='default: runs/effunetg4 (runs/effunetg4_paper with --paper)')
    p.add_argument('--epochs', type=int, default=None, help='default: 153 (149 with --paper)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--size', type=int, default=448)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--aug-factor', type=int, default=None,
                   help='passes over each image per epoch, each with new random augmentation')
    p.add_argument('--zoom', type=float, default=None, help='zoom range, e.g. 0.15 (default 0)')
    p.add_argument('--brightness', type=float, nargs=2, metavar=('LOW', 'HIGH'), default=None,
                   help='random brightness factor range, e.g. 0.9 1.1')
    p.add_argument('--patience', type=int, default=30, help='early-stopping patience with --validate')
    p.add_argument('--lazy', action='store_true',
                   help='read images from disk batch by batch instead of keeping them in RAM '
                        '(switched on automatically above 5000 training images)')
    p.add_argument('--paper', action='store_true',
                   help='training setup described in the paper: aug-factor 5, zoom 0.15, '
                        'brightness 0.9-1.1, 149 epochs (options you pass explicitly take precedence)')
    p.add_argument('--validate', action='store_true',
                   help="train on 'train', validate on 'val' (early stopping, see --patience)")
    args = p.parse_args()

    preset = dict(aug_factor=5, zoom=0.15, brightness=(0.9, 1.1)) if args.paper \
        else dict(aug_factor=1, zoom=0.0, brightness=None)
    for key, value in preset.items():          # explicit command-line options win
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.epochs is None:
        args.epochs = 149 if args.paper else 153
    if args.out is None:
        args.out = 'runs/effunetg4_paper' if args.paper else 'runs/effunetg4'

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    size = (args.size, args.size)

    train_sets = ['train'] if args.validate else ['train', 'val']
    train_ids = read_split(args.csv, train_sets)
    print(f'Training on {len(train_ids)} images ({"+".join(train_sets)})')
    lazy = args.lazy or len(train_ids) > 5000
    train_gen = HairSequence(train_ids, args.images, args.masks, size,
                             args.batch_size, augment=True, shuffle=True,
                             aug_factor=args.aug_factor, zoom=args.zoom,
                             brightness=args.brightness, lazy=lazy)
    print(f'{"Lazy loading from disk" if lazy else "All images held in RAM"}')
    print(f'{len(train_gen)} steps per epoch, {args.epochs} epochs, zoom {args.zoom}, '
          f'brightness {args.brightness}, aug factor {args.aug_factor}')

    val_gen, callbacks = None, [CSVLogger(os.path.join(args.out, 'history.csv'))]
    if args.validate:
        val_ids = read_split(args.csv, ['val'])
        val_gen = HairSequence(val_ids, args.images, args.masks, size,
                               args.batch_size, augment=False, shuffle=False, lazy=lazy)
        callbacks += [
            ModelCheckpoint(os.path.join(args.out, 'best_val_jaccard.h5'),
                            monitor='val_jacard', mode='max', save_best_only=True,
                            save_weights_only=True, verbose=1),
            EarlyStopping('val_loss', min_delta=1e-4, patience=args.patience),
        ]

    model = build_model((*size, 3), pretrained='imagenet')
    model.compile(optimizer=Adam(args.lr), loss=dice_loss, metrics=[jacard])

    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs,
              callbacks=callbacks, workers=args.workers, verbose=2)

    final = os.path.join(args.out, 'final.h5')
    model.save_weights(final)
    print('Saved', final)


if __name__ == '__main__':
    main()
