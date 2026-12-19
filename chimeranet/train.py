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
    p.add_argument('--out', default='runs/effunetg4')
    p.add_argument('--epochs', type=int, default=153)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--size', type=int, default=448)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--validate', action='store_true',
                   help="train on 'train', validate on 'val' (early stop patience 30)")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    size = (args.size, args.size)

    train_sets = ['train'] if args.validate else ['train', 'val']
    train_ids = read_split(args.csv, train_sets)
    print(f'Training on {len(train_ids)} images ({"+".join(train_sets)})')
    train_gen = HairSequence(train_ids, args.images, args.masks, size,
                             args.batch_size, augment=True, shuffle=True)

    val_gen, callbacks = None, [CSVLogger(os.path.join(args.out, 'history.csv'))]
    if args.validate:
        val_ids = read_split(args.csv, ['val'])
        val_gen = HairSequence(val_ids, args.images, args.masks, size,
                               args.batch_size, augment=False, shuffle=False)
        callbacks += [
            ModelCheckpoint(os.path.join(args.out, 'best_val_jaccard.h5'),
                            monitor='val_jacard', mode='max', save_best_only=True,
                            save_weights_only=True, verbose=1),
            EarlyStopping('val_loss', min_delta=1e-4, patience=30),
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
