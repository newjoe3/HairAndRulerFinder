# ChimeraNet: hair and ruler-mark segmentation in dermoscopy images

ChimeraNet is an encoder-decoder network for detecting hair and ruler marks in
dermoscopy images. The encoder is a pretrained EfficientNet-B5; the decoder uses
squeeze-and-excitation residual (SERes) blocks. Trained and evaluated on
HAM10000 (ISIC2018 Task 3) at 448x448 with Dice loss, it reaches 98.2% accuracy and
a Jaccard index of about 0.65, outperforming U-Net and ResUNet-a baselines.

ChimeraNet was also used to help create the hair and ruler-mark masks released for the ISIC 2019
dataset (see [Further use](#further-use-isic-2019-hair-and-ruler-masks)).

Paper: [*Journal of Digital Imaging* (2023) 36:526-535](https://link.springer.com/article/10.1007/s10278-022-00740-6).

## Setup (with [uv](https://docs.astral.sh/uv/))
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # once, if uv is not installed
uv sync --extra gpu        # Linux + NVIDIA GPU (CUDA libraries are bundled; only the driver is needed)
# uv sync                  # CPU only / macOS
```
`uv` installs Python 3.11 and the exact locked dependencies (TF 2.15 / Keras 2).
Run everything with `uv run`, e.g. `uv run python -m chimeranet.train ...`.
Without uv: `pip install -r requirements.txt` (Python 3.9-3.11).

## Data
ChimeraNet was trained and validated on 1333 images from the HAM10000 dataset (ISIC2018 Task 3); see the
[paper](https://link.springer.com/article/10.1007/s10278-022-00740-6) for details. The train/val/test split is in
`splits/dataset_isic1300v2_new.csv` (852 / 214 / 267 images).

The scripts expect images as `<image_id>.jpg` and masks as `<image_id>_hairmask.tif` (`.tiff` also accepted),
by default in `data/images` and `data/masks` (override with `--images` / `--masks`).

## Train
Default recipe: train + val together (1066 images), 448x448, batch 16, Adam 1e-4, Dice loss, 149 epochs,
augmentation with flips, shift/rotate (+-0.15 / +-90 degrees), zoom (+-0.15) and brightness (x0.9-1.1), no validation.
```bash
uv run python -m chimeranet.train --images data/images --masks data/masks --out runs/chimeranet
```
Each image is seen once per epoch. The paper used 5 augmented passes per epoch (slower); add `--aug-factor 5` to
reproduce that. Add `--validate` to train on `train` only, monitor `val` with early stopping (`--patience`, default 30),
and also keep the best-Jaccard checkpoint (`best_val_jaccard.h5`).

## Predict
```bash
uv run python -m chimeranet.predict --weights runs/chimeranet/final.h5 --input data/images \
                  --csv splits/dataset_isic1300v2_new.csv --subset test --output preds/
```
Outputs 8-bit probability maps (`--binary` for 0/255 masks) at the input image size.

### Use from Python
```python
import chimeranet

model = chimeranet.load_model("weights/chimeranet_weights.h5")
prob = chimeranet.predict_image(model, "lesion.jpg")  # uint8 probability map (0-255), original image size
mask = chimeranet.predict_mask(model, "lesion.jpg")   # uint8 mask, 1 = hair / ruler mark (threshold 0.5)
```
The image can be a file path, a PIL image or an RGB `uint8` array. `predict_mask` takes a `threshold` (default 0.5).
Run from the repository folder (or add it to `PYTHONPATH`).

## Evaluate
```bash
uv run python -m chimeranet.evaluate --preds preds/ --gt data/masks
```

## Results
The released weights were retrained with this code, because the original weights from the paper are not
available. The recipe is the default one above (the paper's augmentation with one pass per epoch instead of five,
for faster training). Results on the 267 held-out test images (threshold 0.5):

| | Jaccard | Dice | Precision | Recall |
|---|---|---|---|---|
| Paper | 0.649 | 0.775 | 0.790 | 0.792 |
| Released weights (this repository) | 0.648 | 0.774 | 0.808 | 0.770 |

Effect of the threshold on the probability map (same weights and test images). 0.5 is the default; a lower
threshold gives higher recall and lower precision, a higher threshold the opposite:

| Threshold | Jaccard | Dice | Precision | Recall |
|---|---|---|---|---|
| 0.3 | 0.638 | 0.768 | 0.750 | 0.816 |
| 0.4 | 0.645 | 0.773 | 0.778 | 0.796 |
| 0.5 | 0.648 | 0.774 | 0.808 | 0.770 |
| 0.6 | 0.646 | 0.772 | 0.833 | 0.748 |
| 0.7 | 0.638 | 0.764 | 0.858 | 0.718 |

`predict` writes the probability maps, so you can apply any threshold yourself (`--threshold` in `evaluate`).

## Further use: ISIC 2019 hair and ruler masks
ChimeraNet was used to help create the hair and ruler-mark masks released for the ISIC 2019 dataset
(automatic ChimeraNet segmentation followed by manual refinement): *Dermatology Skin Lesion Analysis*,
Scholars' Mine, Missouri S&T, https://doi.org/10.71674/man1-qa33. TODO: add the dataset citation.

## Pretrained weights
Download `chimeranet_weights.h5` from the [v1.0.0 release](https://github.com/newjoe3/HairAndRulerFinder/releases/tag/v1.0.0)
(about 120 MB, weights only, licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)):
```bash
mkdir -p weights && curl -L -o weights/chimeranet_weights.h5 \
  https://github.com/newjoe3/HairAndRulerFinder/releases/download/v1.0.0/chimeranet_weights.h5
uv run python -m chimeranet.predict --weights weights/chimeranet_weights.h5 --input my_images/ --output preds/
```
The weights file only holds the parameters; the network is built by this code, so use the same version of the
repository. `weights/` is git-ignored.

## License
- **Code:** [MIT](LICENSE).
- **Pretrained weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): free to use and share
  with attribution for non-commercial purposes. The weights were trained on dermoscopy images that are
  themselves released for non-commercial use.
- The HAM10000 images are not part of this repository; see the
  [HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161) for their terms.

## Citation
If you use this code or the pretrained weights, please cite:

```bibtex
@article{lama2023chimeranet,
  title   = {ChimeraNet: U-Net for Hair Detection in Dermoscopic Skin Lesion Images},
  author  = {Lama, Norsang and Kasmi, Reda and Hagerty, Jason R. and Stanley, R. Joe and
             Young, Reagan and Miinch, Jessica and Nepal, Januka and Nambisan, Anand and
             Stoecker, William V.},
  journal = {Journal of Digital Imaging},
  volume  = {36},
  pages   = {526--535},
  year    = {2023},
  doi     = {10.1007/s10278-022-00740-6}
}
```

