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

## Train (final-model recipe)
Train + val together (1066 images), 448x448, batch 16, Adam 1e-4, Dice loss,
153 epochs (chosen by 5-fold CV), flip + shift/rotate augmentation, no validation.
```bash
uv run python -m chimeranet.train --images data/images --masks data/masks --out runs/effunetg4
```
To train with the augmentation described in the paper (zoom, brightness, 5 augmented passes per epoch, 149 epochs),
add `--paper`; the weights then go to `runs/effunetg4_paper/`.
Add `--validate` to train on `train` only, monitor `val`, and also keep the best-Jaccard checkpoint.

## Predict
```bash
uv run python -m chimeranet.predict --weights runs/effunetg4/final.h5 --input data/images \
                  --csv splits/dataset_isic1300v2_new.csv --subset test --output preds/
```
Outputs 8-bit probability maps (`--binary` for 0/255 masks) at the input image size.

## Evaluate
```bash
uv run python -m chimeranet.evaluate --preds preds/ --gt data/masks
```
Reference result for the original model on the 267 test images: Jaccard 0.658, Dice 0.780.

## Further use: ISIC 2019 hair and ruler masks
ChimeraNet was used to help create the hair and ruler-mark masks released for the ISIC 2019 dataset
(automatic ChimeraNet segmentation followed by manual refinement): *Dermatology Skin Lesion Analysis*,
Scholars' Mine, Missouri S&T, https://doi.org/10.71674/man1-qa33. TODO: add the dataset citation.

## Pretrained weights
TODO: link (GitHub release / Hugging Face).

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

