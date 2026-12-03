# cifar100-optimization

Compresión del baseline ResNet-56 de CIFAR-100 para el TP de IA Embebida.
Cada paso deja una medición para comparar con la anterior.

## Paso 0 — baseline, sin optimizar

Carga `baseline_resnet56.pth`, corre una inferencia float32 y anota tamaño,
MACs, pico de activaciones, latencia en esta máquina y accuracy de validación.

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/medir_baseline.py
python scripts/ver_salida.py
```

El informe queda en `resultados/baseline_local.txt` y `resultados/baseline_local.json`.

La accuracy es sobre las 5 000 imágenes de validación que arma `datos.py`
(semilla fija). El test de 10 000 no se usa. La primera corrida descarga
CIFAR-100 a `.cache/`.

Esta medición no reemplaza a `evaluar.py`. El entorno es Python 3.11,
la última versión que acepta el TP (`requires-python < 3.12`).
