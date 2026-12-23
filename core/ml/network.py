from tensorflow.keras import layers, models


def build_CNN(input_shape: tuple[int, int, int] = (128, 128, 3)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPool2D(),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPool2D(),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPool2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model
