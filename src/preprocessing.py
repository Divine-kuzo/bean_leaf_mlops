import os
import zipfile
import shutil
from io import BytesIO
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)
CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]


def preprocess_single_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0)


def extract_and_organize_zip(zip_bytes: bytes, extract_dir: str = "data/retrain_db") -> str:
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)

    temp_zip_path = os.path.join(extract_dir, "upload.zip")
    with open(temp_zip_path, "wb") as f:
        f.write(zip_bytes)

    with zipfile.ZipFile(temp_zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)
    os.remove(temp_zip_path)

    items = [d for d in os.listdir(extract_dir) if not d.startswith("__MACOSX")]
    if len(items) == 1 and os.path.isdir(os.path.join(extract_dir, items[0])):
        nested_dir = os.path.join(extract_dir, items[0])
        sub_items = os.listdir(nested_dir)
        if any(cls in sub_items for cls in CLASS_NAMES):
            for sub in sub_items:
                shutil.move(os.path.join(nested_dir, sub), os.path.join(extract_dir, sub))
            os.rmdir(nested_dir)

    return extract_dir


def create_tf_eval_dataset_from_dir(data_dir: str, batch_size: int = 16):
    eval_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        shuffle=False,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )

    preprocess_layer = tf.keras.applications.mobilenet_v2.preprocess_input
    eval_ds = eval_ds.map(lambda x, y: (preprocess_layer(x), y)).prefetch(tf.data.AUTOTUNE)
    return eval_ds


def create_tf_dataset_from_dir(data_dir: str, batch_size: int = 16, validation_split: float = 0.2):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )

    preprocess_layer = tf.keras.applications.mobilenet_v2.preprocess_input
    train_ds = train_ds.map(lambda x, y: (preprocess_layer(x), y)).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (preprocess_layer(x), y)).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds
