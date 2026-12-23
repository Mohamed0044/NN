from pathlib import Path

import numpy as np


_model = None
_model_kind = None

CUSTOM_MODEL_PATH = Path(__file__).resolve().parent / "cat_dog_model.h5"


def _load_model():
    global _model, _model_kind

    if _model is not None:
        return

    if CUSTOM_MODEL_PATH.is_file():
        from tensorflow.keras.models import load_model

        _model = load_model(CUSTOM_MODEL_PATH, compile=False)
        _model_kind = "custom"

    else:
        from tensorflow.keras.applications import MobileNetV2

        _model = MobileNetV2(weights="imagenet")
        _model_kind = "pretrained"


def classify_image(image_path):
    _load_model()

    if _model_kind == "custom":
        return _predict_with_custom_network(image_path)
    return _predict_with_pretrained_network(image_path)


def _predict_with_custom_network(image_path):
    from tensorflow.keras.preprocessing import image as keras_image

    photo = keras_image.load_img(image_path, target_size=(128, 128))

    pixels = keras_image.img_to_array(photo) / 255.0

    image_batch = np.expand_dims(pixels, axis=0)

    prob_dog = float(_model.predict(image_batch, verbose=0)[0][0])

    if prob_dog >= 0.5:
        return "Dog", prob_dog
    return "Cat", 1.0 - prob_dog


DOG_NEURONS = range(151, 269)
CAT_NEURONS = range(281, 286)


def _predict_with_pretrained_network(image_path):
    from tensorflow.keras.preprocessing import image as keras_image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    photo = keras_image.load_img(image_path, target_size=(224, 224))
    pixels = keras_image.img_to_array(photo)
    image_batch = np.expand_dims(pixels, axis=0)
    image_batch = preprocess_input(image_batch)

    predictions = _model.predict(image_batch, verbose=0)[0]

    best_cat_neuron = max(CAT_NEURONS, key=lambda i: predictions[i])
    best_dog_neuron = max(DOG_NEURONS, key=lambda i: predictions[i])

    cat_score = float(predictions[best_cat_neuron])
    dog_score = float(predictions[best_dog_neuron])

    total = cat_score + dog_score

    if total == 0:
        return "Unknown", 0.0

    if dog_score > cat_score:
        return "Dog", dog_score / total

    return "Cat", cat_score / total
