from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "keras_model.h5"
LABELS_PATH = BASE_DIR / "labels.txt"
TFLITE_PATH = BASE_DIR / "model.tflite"
QUANT_TFLITE_PATH = BASE_DIR / "model_quant.tflite"
IMAGE_SIZE = (224, 224)


def load_labels(path=LABELS_PATH):
    with Path(path).open("r", encoding="utf-8") as file:
        return [
            line.strip().split(" ", 1)[1]
            for line in file
            if line.strip()
        ]


def preprocess_image(image_file):
    image = Image.open(image_file).convert("RGB")
    image = ImageOps.fit(image, IMAGE_SIZE, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    return data


def synthetic_image():
    image = Image.new("RGB", IMAGE_SIZE, color=(80, 140, 90))
    data = np.asarray(image)
    normalized_image_array = (data.astype(np.float32) / 127.5) - 1
    batch = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    batch[0] = normalized_image_array
    return batch


def top_result(prediction, labels):
    scores = np.asarray(prediction)[0]
    index = int(np.argmax(scores))
    return {
        "index": index,
        "class_name": labels[index],
        "confidence": float(scores[index]),
    }


def format_size(path):
    size = Path(path).stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
