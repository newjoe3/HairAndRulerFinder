# ChimeraNet: hair and ruler-mark segmentation in dermoscopy images

ChimeraNet is an encoder-decoder network for detecting hair and ruler marks in
dermoscopy images. The encoder is a pretrained EfficientNet-B5; the decoder uses
squeeze-and-excitation residual (SERes) blocks. Trained and evaluated on
HAM10000 (ISIC2018 Task 3) at 448x448 with Dice loss, it reaches 98.2% accuracy and
a Jaccard index of about 0.65, outperforming U-Net and ResUNet-a baselines.

ChimeraNet was also used to help create the hair and ruler-mark masks released for the ISIC 2019
dataset (see [Further use](#further-use-isic-2019-hair-and-ruler-masks)).

Paper: [*Journal of Digital Imaging* (2023) 36:526-535](https://link.springer.com/article/10.1007/s10278-022-00740-6).

