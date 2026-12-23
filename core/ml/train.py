from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from network import build_CNN

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_DIR = BASE_DIR / "dataset" / "training_set"
TEST_DIR = BASE_DIR / "dataset" / "test_set"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 5

HERE = Path(__file__).resolve().parent
SAVE_PATH = HERE / "cat_dog_model.h5"


def main():
    for label, folder in (("training", TRAIN_DIR), ("test", TEST_DIR)):
        if not folder.is_dir():
            print(f"ERROR: {label} folder not found:\n  {folder}")
            print("Fix TRAIN_DIR / TEST_DIR at the top of train.py, then run again.")
            return

    data_loader = ImageDataGenerator(rescale=1.0 / 255)

    training_images = data_loader.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        color_mode="rgb",
    )

    testing_images = data_loader.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        color_mode="rgb",
        shuffle=False,
    )

    model = build_CNN(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        training_images,
        validation_data=testing_images,
        epochs=EPOCHS,
    )

    model.save(SAVE_PATH)
    print(f"\nTraining complete & Model saved to:\n  {SAVE_PATH}")


if __name__ == "__main__":
    main()
