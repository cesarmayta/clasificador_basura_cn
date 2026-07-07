#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

APP_URL="http://127.0.0.1:5000/"

echo "== Clasificador de residuos =="
echo "Proyecto: $PROJECT_DIR"

if [[ ! -f "keras_model.h5" ]]; then
  echo "ERROR: No se encontro keras_model.h5 en la carpeta del proyecto."
  exit 1
fi

if [[ ! -f "labels.txt" ]]; then
  echo "ERROR: No se encontro labels.txt en la carpeta del proyecto."
  exit 1
fi

find_python() {
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      "$candidate" - <<'PY' >/dev/null 2>&1 && {
import sys
raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 12) else 1)
PY
        echo "$candidate"
        return 0
      }
    fi
  done

  return 1
}

PYTHON_BIN="$(find_python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: Se necesita Python 3.11 o 3.12 para TensorFlow."
  echo "Instala Python 3.12 y vuelve a ejecutar este script."
  exit 1
fi

echo "Python seleccionado: $("$PYTHON_BIN" --version)"

if [[ ! -d ".venv" ]]; then
  echo "Creando entorno virtual .venv..."
  "$PYTHON_BIN" -m venv .venv
fi

echo "Instalando dependencias..."
".venv/bin/python" -m pip install --upgrade pip
".venv/bin/pip" install -r requirements.txt

mkdir -p static/uploads static/audio static/cajas

echo "Verificando aplicacion..."
".venv/bin/python" -m py_compile app.py

echo "Iniciando servidor Flask..."
echo "Para detenerlo, cierra esta ventana o presiona Ctrl+C."

if command -v open >/dev/null 2>&1; then
  (sleep 3 && open "$APP_URL" >/dev/null 2>&1 || true) &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 3 && xdg-open "$APP_URL" >/dev/null 2>&1 || true) &
else
  echo "Abre manualmente: $APP_URL"
fi

".venv/bin/python" app.py
