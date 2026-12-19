"""Dice loss (batch-level, smooth=100) and Jaccard metric used in training."""
import tensorflow as tf
from tensorflow.keras import backend as K


def dice_loss(y_true, y_pred, smooth=100.):
    y_true_f, y_pred_f = K.flatten(y_true), K.flatten(y_pred)
    inter = K.sum(y_true_f * y_pred_f)
    return 1. - (2. * inter + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def jacard(y_true, y_pred):
    y_true_f, y_pred_f = K.flatten(y_true), K.flatten(y_pred)
    inter = K.sum(y_true_f * y_pred_f)
    return (inter + K.epsilon()) / (K.sum(y_true_f) + K.sum(y_pred_f) - inter + K.epsilon())
