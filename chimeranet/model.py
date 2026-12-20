"""EfficientUNet-G4 for hair / ruler-mark segmentation.

Encoder : ImageNet-pretrained EfficientNet-B5 (tf.keras.applications)
Decoder : transposed-conv upsampling + skip concat + SE-residual blocks
Output  : 1-channel sigmoid map (SpatialDropout 0.5 before the 1x1 conv)

Condensed from the original research code (efficient_unet_v8.EfficientUNetG4)
for the configuration used by the final model: no ASPP, no attention gates,
no decoder dropout, SE ratio 8, decoder filter factor 0.5.

Needs tf.keras (Keras 2), e.g. TensorFlow 2.15 -- the skip-connection layer
names below are those of tf.keras.applications.EfficientNetB5.
"""
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB5
from tensorflow.keras.models import Model

# BatchNorm epsilon of the original decoder was 0, which TF's fused kernel
# silently clamps to 1.001e-5; we set 1e-5 explicitly.
BN_EPS = 1e-5

# EfficientNet-B5 skip connections (stride 2, 4, 8, 16, 32 features)
SKIP_LAYERS = ['stem_activation', 'block2e_add', 'block3e_add',
               'block5g_add', 'block7c_add']


def _up_transpose(x, name):
    """Transposed conv x2 that halves the channels."""
    x = layers.Conv2DTranspose(x.shape[-1] // 2, 3, strides=2, padding='same',
                               name=name + '_convtr')(x)
    x = layers.BatchNormalization(name=name + '_uptr_bn')(x)
    return layers.Activation('relu', name=name + '_uptr_relu')(x)


def _se_res_block(x, filters, name, se_ratio=8):
    """Two 3x3 convs + squeeze-excitation + 1x1 projection shortcut."""
    shortcut = x
    x = layers.Conv2D(filters, 3, padding='same', name=name + '_conv0')(x)
    x = layers.BatchNormalization(epsilon=BN_EPS, name=name + '_bn0')(x)
    x = layers.Activation('relu', name=name + '_relu0')(x)
    x = layers.Conv2D(filters, 3, padding='same', name=name + '_conv1')(x)
    x = layers.BatchNormalization(epsilon=BN_EPS, name=name + '_bn1')(x)
    x = layers.Activation('relu', name=name + '_relu1')(x)

    se = layers.GlobalAveragePooling2D(name=name + '_pool_gap')(x)
    se = layers.Dense(filters // se_ratio, activation='relu', name=name + '_fc_sqz')(se)
    se = layers.Dense(filters, activation='sigmoid', name=name + '_fc_exc')(se)
    se = layers.Reshape((1, 1, filters))(se)
    x = layers.Multiply(name=name + '_scale')([x, se])

    shortcut = layers.Conv2D(filters, 1, use_bias=False, name=name + '_prj')(shortcut)
    shortcut = layers.BatchNormalization(epsilon=BN_EPS, name=name + '_prj_bn')(shortcut)
    x = layers.add([x, shortcut], name=name + '_add')
    return layers.Activation('relu', name=name + '_relu2')(x)


def build_model(input_shape=(448, 448, 3), pretrained='imagenet',
                out_dropout=0.5, filter_factor=0.5, se_ratio=8):
    """Build the segmentation model.

    pretrained : 'imagenet' (downloads encoder weights on first use) or None.
    Input      : RGB images with raw 0-255 values (EfficientNet in tf.keras
                 contains its own rescaling/normalisation layers).
    """
    encoder = EfficientNetB5(weights=pretrained, include_top=False,
                             input_shape=input_shape)
    inp = encoder.input
    e0 = inp
    e1, e2, e3, e4, e5 = [encoder.get_layer(n).output for n in SKIP_LAYERS]

    x = e5
    for name, skip in (('xd4', e4), ('xd3', e3), ('xd2', e2), ('xd1', e1), ('xd0', e0)):
        x = layers.Concatenate(name=name + '_concat')([skip, _up_transpose(x, name)])
        x = _se_res_block(x, int(x.shape[-1] * filter_factor), name, se_ratio)

    if out_dropout > 0:
        x = layers.SpatialDropout2D(out_dropout, name='out_drop')(x)
    x = layers.Conv2D(1, 1, padding='same', name='out_conv')(x)
    out = layers.Activation('sigmoid', name='out_sig')(x)
    return Model(inp, out, name='effunet_g4')
