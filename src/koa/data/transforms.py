from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image


def preprocess_image_array(img: np.ndarray, image_size: int = 256) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (image_size, image_size))
    arr = image.img_to_array(resized) / 255.0
    return arr.astype(np.float32)


def preprocess_image_path(img_path: str, image_size: int = 256) -> np.ndarray:
    img = cv2.imread(str(Path(img_path)))
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")
    return preprocess_image_array(img, image_size=image_size)


def preprocess_for_inference(img_path: str, image_size: int = 256) -> np.ndarray:
    arr = preprocess_image_path(img_path, image_size=image_size)
    return arr.reshape(1, image_size, image_size, 1)


def tf_preprocess_from_path(path: tf.Tensor, label: tf.Tensor, image_size: int = 256):
    def _py_func(p):
        arr = preprocess_image_path(p.decode("utf-8"), image_size=image_size)
        return arr

    img = tf.numpy_function(_py_func, [path], tf.float32)
    img.set_shape((image_size, image_size, 1))
    return img, label
