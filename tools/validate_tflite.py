from pathlib import Path

import numpy as np
import tensorflow as tf

from convert_to_tflite import load_h5_model
from model_common import (
    BASE_DIR,
    QUANT_TFLITE_PATH,
    TFLITE_PATH,
    load_labels,
    preprocess_image,
    synthetic_image,
    top_result,
)


def predict_h5(model, data):
    return model.predict(data, verbose=0)


def predict_tflite(path, data):
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_data = data.astype(input_details["dtype"], copy=False)
    interpreter.set_tensor(input_details["index"], input_data)
    interpreter.invoke()
    return interpreter.get_tensor(output_details["index"])


def validation_samples():
    samples = [("synthetic", synthetic_image())]
    for path in sorted((BASE_DIR / "static" / "cajas").glob("*.png")):
        samples.append((path.name, preprocess_image(path)))
    return samples


def validate_model(path, h5_model, labels):
    if not Path(path).exists():
        print(f"Saltando {Path(path).name}: no existe")
        return True

    ok = True
    print(f"\nValidando {Path(path).name}")
    for name, data in validation_samples():
        h5_result = top_result(predict_h5(h5_model, data), labels)
        tflite_result = top_result(predict_tflite(path, data), labels)
        matches = h5_result["index"] == tflite_result["index"]
        ok = ok and matches
        status = "OK" if matches else "ERROR"
        print(
            f"{status} {name}: "
            f"H5={h5_result['class_name']} ({h5_result['confidence']:.4f}) "
            f"TFLite={tflite_result['class_name']} ({tflite_result['confidence']:.4f})"
        )

    return ok


def main():
    labels = load_labels()
    h5_model = load_h5_model()
    required_ok = validate_model(TFLITE_PATH, h5_model, labels)
    quant_ok = validate_model(QUANT_TFLITE_PATH, h5_model, labels)

    if not quant_ok:
        print("\nAviso: model_quant.tflite no conserva top-1 en todas las muestras; no usarlo como default.")

    if not required_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
