"""Train the hair/ruler segmentation model.

Default recipe: train on train+val (1066 images), 149 epochs, no validation, save the
last-epoch weights. Augmentation: flips, shift +-0.15, rotation +-90 degrees, zoom +-0.15 and
brightness x0.9-1.1. Each image is seen once per epoch (--aug-factor 1; the paper used 5 passes
per epoch, which is slower: add --aug-factor 5).

    python -m chimeranet.train --images data/images --masks data/masks

Sanity-check / model-selection mode: train on 'train' only, monitor 'val',
keep the best-Jaccard checkpoint as well.

    python -m chimeranet.train --images ... --masks ... --validate --epochs 200
"""
import argparse
import os
import random
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback, CSVLogger, EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from .data import DEFAULT_SPLIT, HairSequence, read_split
from .losses import dice_loss, jacard
from .model import build_model


class StepLogger(Callback):
    """Prints running loss/Jaccard and the time left in the epoch every `every` steps."""

    def __init__(self, every):
        super().__init__()
        self.every = every

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_train_batch_end(self, batch, logs=None):
        n = batch + 1
        if n % self.every == 0:
            steps = self.params['steps']
            elapsed = time.time() - self.t0
            eta = elapsed / n * (steps - n)
            print(f'  step {n}/{steps}  loss {logs["loss"]:.4f}  jaccard {logs["jacard"]:.4f}  '
                  f'{elapsed / 60:.1f} min elapsed, {eta / 60:.1f} min left in epoch', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True, help='dir with <image_id>.jpg')
    p.add_argument('--masks', required=True, help='dir with <image_id>_hairmask.tif')
    p.add_argument('--csv', default=DEFAULT_SPLIT)
    p.add_argument('--out', default=None, help='default: runs/chimeranet')
    p.add_argument('--epochs', type=int, default=None, help='default: 149')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--size', type=int, default=448)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--aug-factor', type=int, default=1,
                   help='passes over each image per epoch, each with new random augmentation (default 1; paper: 5)')
    p.add_argument('--zoom', type=float, default=0.15, help='zoom range (default 0.15, i.e. scale 0.85-1.15)')
    p.add_argument('--brightness', type=float, nargs=2, metavar=('LOW', 'HIGH'), default=(0.9, 1.1),
                   help='random brightness factor range (default 0.9 1.1; use 1 1 to switch off)')
    p.add_argument('--patience', type=int, default=30, help='early-stopping patience with --validate')
    p.add_argument('--lazy', action='store_true',
                   help='read images from disk batch by batch instead of keeping them in RAM '
                        '(switched on automatically above 5000 training images)')
    p.add_argument('--log-every', type=int, default=0, metavar='STEPS',
                   help='also print progress every STEPS training steps (default: once per epoch)')
    p.add_argument('--validate', action='store_true',
                   help="train on 'train', validate on 'val' (early stopping, see --patience)")
    args = p.parse_args()

    if args.epochs is None:
        args.epochs = 149
    if args.out is None:
        args.out = 'runs/chimeranet'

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
    if args.log_every:
        callbacks.append(StepLogger(args.log_every))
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
