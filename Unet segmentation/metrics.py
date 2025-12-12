import tensorflow as tf
import tensorflow.keras.backend as K

def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def bce_loss(y_true, y_pred):
    y_true = K.cast(y_true, tf.float32)
    return K.mean(K.binary_crossentropy(y_true, y_pred))

def combo_loss(y_true, y_pred, alpha=0.5):
    """
    Simplified combo loss using only Dice + BCE.
    alpha: Weight between Dice (alpha) and BCE (1-alpha)
    """
    dice = dice_loss(y_true, y_pred)
    bce = bce_loss(y_true, y_pred)
    return alpha * dice + (1 - alpha) * bce

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def iou_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    
    return (intersection + smooth) / (union + smooth)

def precision(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    true_positives = K.sum(y_true_f * y_pred_f)
    predicted_positives = K.sum(y_pred_f)
    return (true_positives + K.epsilon()) / (predicted_positives + K.epsilon())

def recall(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    true_positives = K.sum(y_true_f * y_pred_f)
    actual_positives = K.sum(y_true_f)
    return (true_positives + K.epsilon()) / (actual_positives + K.epsilon())
