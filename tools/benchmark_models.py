import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from convert_to_tflite import load_h5_model
from model_common import (
    MODEL_PATH,
    QUANT_TFLITE_PATH,
    TFLITE_PATH,
    format_size,
    load_labels,
    synthetic_image,
    top_result,
)


def benchmark_h5(data, labels):
    start = time.perf_counter()
    model = load_h5_model()
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    prediction = model.predict(data, verbose=0)
    infer_seconds = time.perf_counter() - start
    result = top_result(prediction, labels)

    print(
        f"H5 {format_size(MODEL_PATH)} | "
        f"load={load_seconds:.3f}s infer={infer_seconds:.3f}s | "
        f"{result['class_name']} {result['confidence']:.4f}"
    )


def benchmark_tflite(path, data, labels):
    if not Path(path).exists():
        print(f"{Path(path).name}: no existe")
        return

    start = time.perf_counter()
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    load_seconds = time.perf_counter() - start

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_data = data.astype(input_details["dtype"], copy=False)

    start = time.perf_counter()
    interpreter.set_tensor(input_details["index"], input_data)
    interpreter.invoke()
    prediction = interpreter.get_tensor(output_details["index"])
    infer_seconds = time.perf_counter() - start
    result = top_result(prediction, labels)

    print(
        f"{Path(path).name} {format_size(path)} | "
        f"load={load_seconds:.3f}s infer={infer_seconds:.3f}s | "
        f"{result['class_name']} {result['confidence']:.4f}"
    )


def main():
    labels = load_labels()
    data = synthetic_image()
    benchmark_h5(data, labels)
    benchmark_tflite(TFLITE_PATH, data, labels)
    benchmark_tflite(QUANT_TFLITE_PATH, data, labels)


if __name__ == "__main__":
    main()
