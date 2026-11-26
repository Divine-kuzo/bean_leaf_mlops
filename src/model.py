import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.preprocessing import IMG_SIZE, CLASS_NAMES, create_tf_dataset_from_dir, create_tf_eval_dataset_from_dir

MODEL_PATH = "models/_bean_classifier.h5"
METRICS_PATH = "models/metrics.json"
TEST_DIR = "data/test"


def build_mobilenetv2_model(num_classes: int = len(CLASS_NAMES), learning_rate: float = 1e-4) -> tf.keras.Model:
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model: tf.keras.Model, val_ds: tf.data.Dataset) -> dict:
    loss, _ = model.evaluate(val_ds, verbose=0)

    y_true = []
    y_pred = []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    metrics = {
        "loss": round(float(loss), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }
    return metrics


def retrain_existing_model(data_dir: str = "data/retrain_db", epochs: int = 5) -> dict:
    if not os.path.isdir(TEST_DIR) or not any(
        os.path.isdir(os.path.join(TEST_DIR, cls)) and os.listdir(os.path.join(TEST_DIR, cls))
        for cls in CLASS_NAMES
    ):
        raise FileNotFoundError(
            f"{TEST_DIR} is missing or empty; refusing to retrain without a held-out test set."
        )

    train_ds, val_ds = create_tf_dataset_from_dir(data_dir, batch_size=16, validation_split=0.2)

    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        model = build_mobilenetv2_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[early_stop],
        verbose=1,
    )

    test_ds = create_tf_eval_dataset_from_dir(TEST_DIR, batch_size=16)
    metrics = evaluate_model(model, test_ds)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    return metrics
