import os
import threading
import numpy as np
import tensorflow as tf
from src.preprocessing import preprocess_single_image, CLASS_NAMES
from src.model import MODEL_PATH, build_mobilenetv2_model

_model_instance = None
_model_lock = threading.Lock()


def get_model() -> tf.keras.Model:
    global _model_instance
    with _model_lock:
        if _model_instance is None:
            if os.path.exists(MODEL_PATH):
                _model_instance = tf.keras.models.load_model(MODEL_PATH)
            else:
                _model_instance = build_mobilenetv2_model()
        return _model_instance


def reload_model() -> None:
    global _model_instance
    with _model_lock:
        if os.path.exists(MODEL_PATH):
            _model_instance = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_bytes: bytes) -> dict:
    model = get_model()
    processed_tensor = preprocess_single_image(image_bytes)
    predictions = model.predict(processed_tensor, verbose=0)[0]

    predicted_idx = int(np.argmax(predictions))
    predicted_label = CLASS_NAMES[predicted_idx]
    confidence = round(float(predictions[predicted_idx]) * 100, 2)

    all_probs = {
        CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
        for i in range(len(CLASS_NAMES))
    }

    return {
        "predicted_class": predicted_label,
        "confidence": confidence,
        "probabilities": all_probs,
    }
