# AGENTS.md

## Objetivo del proyecto

Construir una aplicacion web local con Flask para clasificar nuevas imagenes usando el modelo exportado desde Google Teachable Machine.

Este proyecto ya contiene los artefactos del modelo:

- `keras_model.h5`: modelo Keras entrenado.
- `labels.txt`: etiquetas de salida del modelo.

No reentrenar el modelo. La aplicacion debe consumir estos archivos tal como estan.

## Datos del modelo

- Archivo real del modelo: `keras_model.h5`
- Archivo real de etiquetas: `labels.txt`
- Clases esperadas:
  - `plastico`
  - `vidrio`
  - `metal`
  - `papel`
  - `organico`
- Entrada del modelo: imagen RGB de `224x224` pixeles.
- Salida del modelo: 5 probabilidades con activacion `softmax`.

Importante: el codigo de ejemplo de Teachable Machine usa `keras_Model.h5`, pero en este proyecto el archivo existente se llama `keras_model.h5` en minusculas. No renombrar el archivo; usar exactamente `keras_model.h5` en el codigo.

## Estructura esperada

La aplicacion debe quedar con esta estructura minima:

```text
proyecto_web/
  AGENTS.md
  app.py
  keras_model.h5
  labels.txt
  requirements.txt
  templates/
    index.html
  static/
    audio/
    cajas/
    uploads/
```

## Dependencias

Crear un entorno virtual e instalar las dependencias desde `requirements.txt`.

Contenido minimo recomendado para `requirements.txt`:

```text
flask
gTTS
tensorflow
pillow
numpy
```

Comandos sugeridos:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Comportamiento requerido

La app Flask debe implementar:

- `GET /`: mostrar un formulario web simple para subir una imagen.
- `POST /predict`: recibir una imagen, procesarla, ejecutar la prediccion y mostrar el resultado.
- `POST /predict-frame`: recibir un frame de la camara en formato data URL/base64 y devolver JSON con la clase ganadora y probabilidades.

El resultado debe incluir:

- clase predicha;
- confianza de la clase predicha como porcentaje con 2 decimales;
- lista o tabla con todas las probabilidades por clase.
- imagen del contenedor correcto donde debe depositarse el residuo.
- audio en espanol anunciando la clase ganadora y el color del contenedor cuando una prediccion supere el 90%.

La interfaz principal debe ofrecer dos modos:

- Modo tiempo real: el usuario inicia el modo una vez, la camara se activa y la app estima si un objeto ocupa suficiente parte de la zona central. Solo cuando la cobertura supera el umbral configurado envia el frame al modelo. Cuando una clase supera el 90%, muestra el resultado, reproduce el audio, pausa el escaneo por los segundos configurados y reinicia automaticamente para clasificar el siguiente residuo sin presionar otro boton.
- Modo escaneo: el usuario controla manualmente el flujo con botones para activar camara, iniciar escaneo, detener y reiniciar.

Mantener tambien la subida manual como respaldo. No agregar autenticacion, base de datos ni funciones de entrenamiento en la primera version.

## Audio de clase ganadora

Usar `gTTS` para generar audios MP3 en espanol con Text-to-Speech de Google. Los audios deben guardarse en `static/audio/` y reutilizarse si ya existen.

Cada audio debe decir exactamente:

```text
El residuo es <clase>, depositar en el contenedor <color>
```

## Contenedores

Las imagenes de contenedores estan en `static/cajas/` y deben mostrarse cuando haya una clase ganadora o una clasificacion manual.

Mapeo requerido:

- `organico`: contenedor cafe, imagen `static/cajas/organico.png`.
- `metal`: contenedor rojo, imagen `static/cajas/metal.png`.
- `papel`: contenedor azul, imagen `static/cajas/papel.png`.
- `plastico`: contenedor amarillo, imagen `static/cajas/plastico.png`.
- `vidrio`: contenedor verde, imagen `static/cajas/vidrio.png`.

Para mejorar la pronunciacion, usar nombres hablados con tildes cuando corresponda:

- `plastico` -> `plástico`
- `organico` -> `orgánico`

Si `gTTS` no puede generar el audio por falta de red o por ausencia de la libreria, la interfaz puede usar como respaldo `speechSynthesis` del navegador con idioma `es-ES`, prefiriendo voces espanolas o de Google cuando esten disponibles.

## Carga del modelo y etiquetas

El modelo debe cargarse una sola vez al iniciar la aplicacion:

```python
from keras.models import load_model

model = load_model("keras_model.h5", compile=False)
```

Las etiquetas deben leerse desde `labels.txt`. El archivo contiene lineas con indice y clase, por ejemplo:

```text
0 plastico
1 vidrio
```

El codigo debe remover el prefijo numerico y conservar solo el nombre de clase. Una forma valida:

```python
with open("labels.txt", "r", encoding="utf-8") as file:
    class_names = [line.strip().split(" ", 1)[1] for line in file if line.strip()]
```

## Preprocesamiento obligatorio

Usar el mismo preprocesamiento del codigo base de Teachable Machine:

```python
from PIL import Image, ImageOps
import numpy as np

size = (224, 224)
image = Image.open(image_file).convert("RGB")
image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

image_array = np.asarray(image)
normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
data[0] = normalized_image_array
```

Despues de preprocesar:

```python
prediction = model.predict(data)
index = int(np.argmax(prediction))
class_name = class_names[index]
confidence_score = float(prediction[0][index])
```

## Validacion de archivos

Aceptar solo imagenes con extensiones comunes:

- `png`
- `jpg`
- `jpeg`
- `webp`

La app debe manejar con mensajes claros estos casos:

- no se envio ningun archivo;
- el archivo tiene extension no permitida;
- la imagen no puede abrirse o no es valida;
- falta `keras_model.h5`;
- falta `labels.txt`;
- ocurre un error durante la prediccion.

No guardar archivos subidos de forma permanente salvo que sea necesario para mostrar una vista previa. Si se guardan en `static/uploads/`, usar nombres seguros y evitar sobrescribir archivos existentes.

## Recomendaciones para `app.py`

Usar constantes para las rutas y configuracion:

```python
MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = (224, 224)
```

Separar la logica en funciones pequenas:

- `allowed_file(filename)`
- `load_labels(path)`
- `preprocess_image(image_file)`
- `predict_image(image_file)`
- `decode_data_url(data_url)`
- `build_audio_file(class_name)`
- `get_container_color(class_name)`
- `get_container_image_url(class_name)`
- `get_deposit_message(class_name)`

El endpoint `/predict` debe validar el archivo antes de llamar al modelo.
El endpoint `/predict-frame` debe validar y decodificar el frame antes de llamar al modelo, y responder errores en JSON.
El endpoint `/audio/<class_name>` debe servir el MP3 de la clase o generarlo con `gTTS` si todavia no existe.

## Pruebas de aceptacion

Antes de considerar terminada la app, verificar:

- `python app.py` inicia Flask sin errores.
- `GET /` muestra el formulario de carga.
- `GET /` muestra selector de `Modo tiempo real` y `Modo escaneo`.
- En modo tiempo real, al encontrar ganador la app se reinicia automaticamente despues de mostrar y anunciar el resultado.
- En modo tiempo real, debe existir un control configurable para la cobertura minima del objeto. Valor inicial recomendado: `66%`.
- En modo tiempo real, debe existir un control configurable para la pausa posterior a una clasificacion. Valor inicial requerido: `5` segundos.
- En modo escaneo, se muestran controles manuales para activar camara, iniciar escaneo, detener y reiniciar.
- `POST /predict-frame` acepta un frame base64 valido y responde JSON con `class_name`, `confidence_percent`, `probabilities` e `is_winner`.
- `GET /audio/plastico` responde `audio/mpeg`.
- Al clasificar, la respuesta incluye `container_color`, `container_image_url` y `deposit_message`.
- Subir una imagen valida devuelve una clase entre `plastico`, `vidrio`, `metal`, `papel` y `organico`.
- La confianza se muestra como porcentaje con 2 decimales.
- Se muestran todas las probabilidades por clase.
- El escaneo se detiene cuando la confianza maxima llega a 90% o mas.
- En modo tiempo real, no se debe llamar al modelo si el objeto no supera la cobertura minima configurada.
- En modo tiempo real, despues del ganador se prepara automaticamente una nueva lectura al terminar la pausa configurable.
- Al detenerse por clase ganadora, se muestra la imagen del contenedor y se reproduce un audio en espanol anunciando la clase y el color del contenedor.
- Subir un archivo no permitido muestra un error controlado.
- Subir un archivo vacio o corrupto muestra un error controlado.
- Si falta `keras_model.h5`, la app falla con un mensaje claro.
- Si falta `labels.txt`, la app falla con un mensaje claro.
- El preprocesamiento coincide con el codigo original de Teachable Machine.

## Restricciones

- No cambiar ni eliminar `keras_model.h5`.
- No cambiar ni eliminar `labels.txt`.
- No modificar el orden de etiquetas salvo que se reemplace tambien el modelo.
- No agregar dependencias innecesarias.
- No implementar entrenamiento ni subida de datasets.
- No asumir que TensorFlow, Pillow o Flask ya estan instalados.
