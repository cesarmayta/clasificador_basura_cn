import shutil
import tempfile

import tensorflow as tf

from model_common import MODEL_PATH, QUANT_TFLITE_PATH, TFLITE_PATH, format_size

try:
    from tf_keras.layers import DepthwiseConv2D
    from tf_keras.models import load_model
except ImportError:
    from tensorflow.keras.layers import DepthwiseConv2D
    from tensorflow.keras.models import load_model


class TeachableMachineDepthwiseConv2D(DepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        config.pop("groups", None)
        return super().from_config(config)


def load_h5_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No se encontro {MODEL_PATH}")

    return load_model(
        str(MODEL_PATH),
        compile=False,
        custom_objects={"DepthwiseConv2D": TeachableMachineDepthwiseConv2D},
    )


def convert_from_model(model, quantize=False):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    return converter.convert()


def convert_from_saved_model(model, quantize=False):
    temp_dir = tempfile.mkdtemp(prefix="tm_saved_model_")
    try:
        model.save(temp_dir, save_format="tf")
        converter = tf.lite.TFLiteConverter.from_saved_model(temp_dir)
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        return converter.convert()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def write_tflite(model, output_path, quantize=False):
    try:
        model_bytes = convert_from_model(model, quantize=quantize)
    except Exception as exc:
        print(f"Conversion directa fallo para {output_path.name}: {exc}")
        print("Intentando conversion via SavedModel...")
        model_bytes = convert_from_saved_model(model, quantize=quantize)

    output_path.write_bytes(model_bytes)
    print(f"Generado {output_path.name}: {format_size(output_path)}")


def main():
    print(f"Cargando modelo H5: {MODEL_PATH.name}")
    model = load_h5_model()

    write_tflite(model, TFLITE_PATH, quantize=False)

    try:
        write_tflite(model, QUANT_TFLITE_PATH, quantize=True)
    except Exception as exc:
        print(f"No se pudo generar {QUANT_TFLITE_PATH.name}: {exc}")


if __name__ == "__main__":
    main()
