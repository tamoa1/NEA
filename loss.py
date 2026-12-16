import numpy as np
import layers

def mse(y_true, y_pred):
    """
    INP:
        y_true = ground truth labels with shape (B, C, H, W)
        y_pred = predicted labels with shape (B, C, H, W)
    OUT:
        loss = mean squared error between y_true and y_pred
    """
    loss = np.mean((y_true - y_pred) ** 2)
    return loss


def mse_gradients(y_true, y_pred):
    """
    INP:
        y_true = ground truth labels with shape (B, C, H, W)
        y_pred = predicted labels with shape (B, C, H, W)
    OUT:
        dY = gradient of the mean squared error with respect to y_pred
    """
    y_size = y_pred.shape[0] * y_pred.shape[1] * y_pred.shape[2] * y_pred.shape[3]
    dY = 2 * (y_pred - y_true) / y_size
    return dY


def gradient_descent(param_layers, learning_rate):
    """
    INP:
        param_layers = list of layers with parameters to update
        learning_rate = scale of update (0.01 maybe)
    """
    for layer in param_layers:
        layer._W -= learning_rate * layer._dW
        layer._b -= learning_rate * layer._db

        layer._dW = np.zeros_like(layer._W)
        layer._db = np.zeros_like(layer._b)
        