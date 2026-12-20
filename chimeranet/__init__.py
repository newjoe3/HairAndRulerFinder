"""ChimeraNet: hair and ruler-mark segmentation in dermoscopy images.

    import chimeranet
    model = chimeranet.load_model("weights/chimeranet_weights.h5")
    prob = chimeranet.predict_image(model, "lesion.jpg")   # uint8 probability map, 0-255
    mask = chimeranet.predict_mask(model, "lesion.jpg")    # uint8 mask, 1 = hair / ruler mark

TensorFlow is imported only when one of these functions is first used.
"""
__all__ = ['load_model', 'predict_image', 'predict_mask']


def __getattr__(name):
    if name in __all__:
        from . import predict
        return getattr(predict, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
