# Clasificador de residuos

Aplicacion web local con Flask para clasificar residuos usando un modelo exportado desde Google Teachable Machine.

La app permite:

- subir una imagen manualmente;
- usar camara en modo escaneo manual;
- usar camara en modo tiempo real;
- comparar el modelo H5 original contra TFLite cuando ambos estan disponibles;
- reproducir audio en espanol con la clase detectada y el color del contenedor.

## Archivos del modelo

El proyecto usa estos archivos en la raiz:

```text
keras_model.h5       Modelo Keras original de Teachable Machine
model.tflite         Modelo TFLite ligero para CPU
labels.txt           Etiquetas del modelo
```

No renombrar `keras_model.h5` ni `labels.txt`.

## Requisitos para Docker

Instalar y abrir Docker Desktop antes de ejecutar los comandos.

Verificar que Docker este activo:

```bash
docker compose version
```

## Version standard con TensorFlow

Esta version usa:

- `Dockerfile`
- `docker-compose.yml`
- `requirements.txt`
- `keras_model.h5`
- `model.tflite` si existe, para permitir comparacion desde la UI

Construir y levantar:

```bash
docker compose up --build
```

Abrir en el navegador:

```text
http://127.0.0.1:7000/
```

Detener:

```bash
docker compose down
```

Esta version instala TensorFlow y `tf-keras`, por eso es mas pesada. Es la adecuada para desarrollo o para comparar `H5 original` contra `TFLite ligero` desde el selector de la interfaz.

## Version lite solo TFLite

Esta version usa:

- `Dockerfile.tflite`
- `docker-compose.tflite.yml`
- `requirements-tflite.txt`
- `model.tflite`
- `labels.txt`

Construir y levantar:

```bash
docker compose -f docker-compose.tflite.yml up --build
```

Abrir en el navegador:

```text
http://127.0.0.1:7000/
```

Detener:

```bash
docker compose -f docker-compose.tflite.yml down
```

Esta version define:

```text
APP_TFLITE_ONLY=1
MODEL_ENGINE=tflite
```

Por eso la app oculta el selector de motor y usa siempre `TFLite ligero`. Esta es la opcion recomendada para laptops con pocos recursos, por ejemplo Core i3 con 4 GB de RAM.

## Diferencias entre versiones

| Version | Motor principal | Dependencias | Uso recomendado |
| --- | --- | --- | --- |
| Standard | H5 original y TFLite opcional | TensorFlow, tf-keras | Desarrollo y comparacion |
| Lite | Solo TFLite | tflite-runtime, numpy<2 | Laptop con pocos recursos |

## Generar model.tflite

Si `model.tflite` no existe, generarlo en una maquina con mas recursos:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-convert.txt
python tools/convert_to_tflite.py
python tools/validate_tflite.py
python tools/benchmark_models.py
```

La validacion debe confirmar que `model.tflite` conserva la misma clase top-1 que `keras_model.h5`.

`model_quant.tflite` puede generarse para pruebas, pero no debe usarse como default si cambia la clase ganadora frente al H5.

## Verificar la configuracion Docker

Validar compose standard:

```bash
docker compose config
```

Validar compose lite:

```bash
docker compose -f docker-compose.tflite.yml config
```

## Ver logs

Standard:

```bash
docker compose logs -f
```

Lite:

```bash
docker compose -f docker-compose.tflite.yml logs -f
```

## Cambiar puerto local

Ambas versiones publican por defecto:

```text
7000:5000
```

Si el puerto `7000` esta ocupado, cambiarlo en el archivo compose correspondiente:

```yaml
ports:
  - "7001:5000"
```

Luego abrir:

```text
http://127.0.0.1:7001/
```

## Camara web

La camara funciona desde `localhost` o `127.0.0.1`. El navegador pedira permiso para usar la camara.

Si no aparece la imagen:

- revisar permisos de camara del navegador;
- cerrar otras aplicaciones que esten usando la camara;
- recargar la pagina;
- confirmar que se esta usando `http://127.0.0.1:7000/`.

## Audios

Los audios se guardan en:

```text
static/audio/
```

Los compose montan este volumen:

```text
./static/audio:/app/static/audio
```

Esto permite conservar los MP3 generados aunque se reconstruya el contenedor.

## Problemas comunes

### Docker no esta corriendo

Error:

```text
Cannot connect to the Docker daemon
```

Solucion: abrir Docker Desktop y volver a ejecutar el comando.

### Falta model.tflite en version lite

Error esperado si falta el archivo:

```text
No se encontro el modelo: model.tflite
```

Solucion:

```bash
python tools/convert_to_tflite.py
```

### Error _ARRAY_API not found en version lite

Este error ocurre si `tflite-runtime` se instala con NumPy 2.x:

```text
AttributeError: _ARRAY_API not found
```

La version lite debe instalar `numpy<2`. Si aparece ese error, reconstruir:

```bash
docker compose -f docker-compose.tflite.yml up --build
```

### La version standard consume mucha memoria

Usar la version lite:

```bash
docker compose -f docker-compose.tflite.yml up --build
```

## Comandos rapidos

Standard:

```bash
docker compose up --build
```

Lite:

```bash
docker compose -f docker-compose.tflite.yml up --build
```

Abrir:

```text
http://127.0.0.1:7000/
```
