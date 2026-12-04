#!/usr/bin/env bash
# Arma un Python 3.11 en Colab. esp-ppq no entra en 3.13.
set -euo pipefail

VENV="${1:-/content/venv311}"
PY="${VENV}/bin/python"

python3 -m pip install -q uv

if [[ ! -x "$PY" ]]; then
  uv python install 3.11
  uv venv "$VENV" --python 3.11
fi

echo "Usando $($PY -c 'import sys; print(sys.version)')"

# Torch con CUDA para la T4, dentro del 3.11.
uv pip install --python "$PY" --torch-backend=cu124 torch
uv pip install --python "$PY" -r requirements.txt
uv pip install --python "$PY" \
  "esp-ppq @ git+https://github.com/espressif/esp-ppq.git@41687222823d42e43d0dadd67011c75d361b0c2c"

"$PY" - <<'PY'
import sys
import torch
print("python", sys.version)
print("cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
assert sys.version_info < (3, 13), "esp-ppq necesita Python < 3.13"
import esp_ppq  # noqa: F401
print("esp_ppq ok")
PY

echo "VENV_PYTHON=${PY}"
