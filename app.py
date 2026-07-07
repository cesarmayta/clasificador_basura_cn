import base64
import binascii
import os
from io import BytesIO
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

try:
    from gtts import gTTS
except ImportError:
    gTTS = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "keras_model.h5"
TFLITE_MODEL_PATH = BASE_DIR / "model.tflite"
LABELS_PATH = BASE_DIR / "labels.txt"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
AUDIO_FOLDER = BASE_DIR / "static" / "audio"
CONTAINER_FOLDER = BASE_DIR / "static" / "cajas"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = (224, 224)
WINNER_THRESHOLD = 0.9
APP_TFLITE_ONLY = os.environ.get("APP_TFLITE_ONLY") == "1"
DEFAULT_MODEL_ENGINE = os.environ.get("MODEL_ENGINE", "tflite" if APP_TFLITE_ONLY else "h5")
SPOKEN_CLASS_NAMES = {
    "plastico": "plástico",
    "vidrio": "vidrio",
    "metal": "metal",
    "papel": "papel",
    "organico": "orgánico",
}
CONTAINER_COLORS = {
    "organico": "cafe",
    "metal": "rojo",
    "papel": "azul",
    "plastico": "amarillo",
    "vidrio": "verde",
}


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
AUDIO_FOLDER.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_labels(path):
    if not path.exists():
        raise FileNotFoundError(f"No se encontro el archivo de etiquetas: {path.name}")

    labels = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            parts = line.split(" ", 1)
            labels.append(parts[1] if len(parts) == 2 else parts[0])

    if not labels:
        raise ValueError("El archivo labels.txt no contiene etiquetas validas.")

    return labels


def load_h5_model(path):
    if APP_TFLITE_ONLY:
        raise RuntimeError("El despliegue actual solo permite usar TFLite.")

    if not path.exists():
        raise FileNotFoundError(f"No se encontro el modelo: {path.name}")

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

    return load_model(
        str(path),
        compile=False,
        custom_objects={"DepthwiseConv2D": TeachableMachineDepthwiseConv2D},
    )


def load_tflite_interpreter(path):
    if not path.exists():
        raise FileNotFoundError(f"No se encontro el modelo: {path.name}")

    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except ImportError:
            from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    return interpreter


def preprocess_image(image_file):
    try:
        image = Image.open(image_file).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("El archivo enviado no es una imagen valida.") from exc

    image = ImageOps.fit(image, IMAGE_SIZE, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    return data


class H5Classifier:
    engine = "h5"
    label = "H5 original"

    def __init__(self, path):
        self.path = path
        self.model = None

    def predict(self, data):
        if self.model is None:
            self.model = load_h5_model(self.path)
        return self.model.predict(data, verbose=0)


class TFLiteClassifier:
    engine = "tflite"
    label = "TFLite ligero"

    def __init__(self, path):
        self.path = path
        self.interpreter = None
        self.input_details = None
        self.output_details = None

    def predict(self, data):
        if self.interpreter is None:
            self.interpreter = load_tflite_interpreter(self.path)
            self.input_details = self.interpreter.get_input_details()[0]
            self.output_details = self.interpreter.get_output_details()[0]

        input_data = data.astype(self.input_details["dtype"], copy=False)
        self.interpreter.set_tensor(self.input_details["index"], input_data)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_details["index"])


classifiers = {}


def get_available_engines():
    if APP_TFLITE_ONLY:
        return [{"value": "tflite", "label": "TFLite ligero"}]

    engines = [{"value": "h5", "label": "H5 original"}]
    if TFLITE_MODEL_PATH.exists():
        engines.append({"value": "tflite", "label": "TFLite ligero"})
    return engines


def normalize_engine(engine):
    available = {item["value"] for item in get_available_engines()}
    requested = (engine or DEFAULT_MODEL_ENGINE or "h5").lower()
    if requested in available:
        return requested
    if "h5" in available:
        return "h5"
    return "tflite"


def get_classifier(engine):
    engine = normalize_engine(engine)
    if engine not in classifiers:
        if engine == "tflite":
            classifiers[engine] = TFLiteClassifier(TFLITE_MODEL_PATH)
        else:
            classifiers[engine] = H5Classifier(MODEL_PATH)
    return classifiers[engine]


def predict_image(image_file, engine=None):
    data = preprocess_image(image_file)
    classifier = get_classifier(engine)
    prediction = classifier.predict(data)
    index = int(np.argmax(prediction))
    confidence_score = float(prediction[0][index])

    probabilities = [
        {
            "class_name": class_name,
            "confidence": float(prediction[0][class_index]),
            "confidence_percent": f"{float(prediction[0][class_index]) * 100:.2f}%",
        }
        for class_index, class_name in enumerate(class_names)
    ]

    predicted_class = class_names[index]

    return {
        "class_name": predicted_class,
        "confidence": confidence_score,
        "confidence_percent": f"{confidence_score * 100:.2f}%",
        "probabilities": probabilities,
        "is_winner": confidence_score >= WINNER_THRESHOLD,
        "audio_url": url_for("class_audio", class_name=predicted_class),
        "container_color": get_container_color(predicted_class),
        "container_image_url": get_container_image_url(predicted_class),
        "deposit_message": get_deposit_message(predicted_class),
        "engine": classifier.engine,
        "engine_label": classifier.label,
    }


def decode_data_url(data_url):
    if not data_url or not isinstance(data_url, str):
        raise ValueError("No se recibio una imagen de la camara.")

    header, separator, encoded = data_url.partition(",")
    if separator != "," or not header.startswith("data:image/"):
        raise ValueError("El frame recibido no tiene formato de imagen valido.")

    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("No se pudo decodificar la imagen de la camara.") from exc

    return BytesIO(image_bytes)


def get_spoken_class_name(class_name):
    return SPOKEN_CLASS_NAMES.get(class_name, class_name)


def get_container_color(class_name):
    return CONTAINER_COLORS.get(class_name, "indicado")


def get_container_image_url(class_name):
    image_path = CONTAINER_FOLDER / f"{class_name}.png"
    if not image_path.exists():
        return None

    return url_for("static", filename=f"cajas/{class_name}.png")


def get_deposit_message(class_name):
    return f"Depositar en el contenedor {get_container_color(class_name)}"


def build_audio_file(class_name):
    if class_name not in class_names:
        raise ValueError("La clase solicitada no existe.")

    if gTTS is None:
        raise RuntimeError("La libreria gTTS no esta instalada.")

    audio_path = AUDIO_FOLDER / f"{secure_filename(class_name)}_contenedor.mp3"
    if audio_path.exists() and audio_path.stat().st_size > 0:
        return audio_path
    if audio_path.exists():
        audio_path.unlink()

    phrase = (
        f"El residuo es {get_spoken_class_name(class_name)}, "
        f"depositar en el contenedor {get_container_color(class_name)}"
    )
    tts = gTTS(text=phrase, lang="es", tld="com")
    tts.save(str(audio_path))
    return audio_path


class_names = load_labels(LABELS_PATH)


@app.route("/", methods=["GET"])
def index():
    selected_engine = normalize_engine(request.args.get("engine"))
    return render_template(
        "index.html",
        labels=class_names,
        winner_threshold=int(WINNER_THRESHOLD * 100),
        available_engines=get_available_engines(),
        selected_engine=selected_engine,
        app_tflite_only=APP_TFLITE_ONLY,
    )


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files.get("image")
    selected_engine = normalize_engine(request.form.get("engine"))

    if uploaded_file is None or uploaded_file.filename == "":
        return render_template(
            "index.html",
            labels=class_names,
            winner_threshold=int(WINNER_THRESHOLD * 100),
            available_engines=get_available_engines(),
            selected_engine=selected_engine,
            app_tflite_only=APP_TFLITE_ONLY,
            error="Selecciona una imagen antes de clasificar.",
        ), 400

    filename = secure_filename(uploaded_file.filename)
    if not allowed_file(filename):
        return render_template(
            "index.html",
            labels=class_names,
            winner_threshold=int(WINNER_THRESHOLD * 100),
            available_engines=get_available_engines(),
            selected_engine=selected_engine,
            app_tflite_only=APP_TFLITE_ONLY,
            error="Formato no permitido. Usa PNG, JPG, JPEG o WEBP.",
        ), 400

    try:
        result = predict_image(uploaded_file, engine=selected_engine)
    except ValueError as exc:
        return render_template(
            "index.html",
            labels=class_names,
            winner_threshold=int(WINNER_THRESHOLD * 100),
            available_engines=get_available_engines(),
            selected_engine=selected_engine,
            app_tflite_only=APP_TFLITE_ONLY,
            error=str(exc),
        ), 400
    except Exception:
        return render_template(
            "index.html",
            labels=class_names,
            winner_threshold=int(WINNER_THRESHOLD * 100),
            available_engines=get_available_engines(),
            selected_engine=selected_engine,
            app_tflite_only=APP_TFLITE_ONLY,
            error="Ocurrio un error durante la prediccion.",
        ), 500

    return render_template(
        "index.html",
        labels=class_names,
        winner_threshold=int(WINNER_THRESHOLD * 100),
        available_engines=get_available_engines(),
        selected_engine=selected_engine,
        app_tflite_only=APP_TFLITE_ONLY,
        result=result,
    )


@app.route("/predict-frame", methods=["POST"])
def predict_frame():
    payload = request.get_json(silent=True) or {}
    selected_engine = normalize_engine(payload.get("engine"))

    try:
        image_file = decode_data_url(payload.get("image"))
        result = predict_image(image_file, engine=selected_engine)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Ocurrio un error durante la prediccion."}), 500

    return jsonify(result)


@app.route("/audio/<class_name>", methods=["GET"])
def class_audio(class_name):
    try:
        audio_path = build_audio_file(class_name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception:
        return jsonify({"error": "No se pudo generar el audio de la clase."}), 503

    return send_file(audio_path, mimetype="audio/mpeg")


if __name__ == "__main__":
    app.run(
        host=os.environ.get("FLASK_RUN_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_RUN_PORT", "5000")),
        debug=False,
    )
