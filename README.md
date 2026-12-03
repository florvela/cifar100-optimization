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
python scripts/run_optimizations.py
```

`run_optimizations.py` corre las pruebas en serie. Elige solo CUDA, si no Metal, y si no CPU. En CUDA usa batch 128 y float16. Por defecto son 2 épocas. Cada cantidad de épocas tiene su carpeta en `resultados/optimizaciones/` (`fecha_epocas-N`). Si esa carpeta ya tiene un modelo medido, no lo vuelve a entrenar y sigue con el que falta. Otra cantidad de épocas crea una carpeta nueva. Una sola prueba:

```bash
python scripts/run_optimizations.py --solo poda --epocas 5
```

El informe queda en `resultados/baseline_local.txt` y `resultados/baseline_local.json`.

La accuracy es sobre las 5 000 imágenes de validación que arma `datos.py`
(semilla fija). El test de 10 000 no se usa. La primera corrida descarga
CIFAR-100 a `.cache/`.

Esta medición no reemplaza a `evaluar.py`. El entorno local es Python 3.11,
la última versión que acepta el TP (`requires-python < 3.12`).

Lo del enunciado que usa este repo está copiado en `curso/` (datos, modelo,
evaluador y baseline). El archivo original de la materia no se mueve.

## Colab, con GPU

[Correr las optimizaciones](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/correr_optimizaciones.ipynb)

[Ver métricas e imágenes](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/visualizar_resultados.ipynb)

El enlace abre el notebook cuando esos archivos están en `main`. En Colab conviene una T4: el notebook clona el repo, corre `scripts/run_optimizations.py` y, si hay un token de GitHub, sube cada modelo apenas termina. Si no hay token, o el push falla, descarga un zip con los JSON, los `.pth` y los `.onnx`.

## Segunda tanda

La poda y la factorización de la primera tanda no bajan el pico de 48 KB ni entran en los MACs de Bronce. La segunda tanda no modifica esos archivos ni escribe en `resultados/optimizaciones`. Entrena tres redes nuevas con destilación, en `resultados/tanda2/`:

- `destilacion_oro.py`: ancho 4-8-16, 1.75 M MACs, 12 KB de pico.
- `destilacion_plata.py`: la red chica de la primera tanda, 6.78 M MACs, 24 KB, con muchas más épocas.
- `destilacion_bronce.py`: el mismo ancho y el doble de bloques, 13.9 M MACs, 24 KB.

```bash
python scripts/run_tanda2.py --epocas 80
```

[Correr la segunda tanda](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/correr_tanda2.ipynb)

## Tercera tanda

La segunda tanda se quedó corta de accuracy con esas formas. Esta no las modifica y escribe en `resultados/tanda3/`:

- `tanda3_oro.py`: stem con stride 2 y ancho 8-16-24, 1.78 M MACs, 6 KB de pico.
- `tanda3_plata.py`: la etapa de 8×8 pasa a 40 canales, 7.86 M MACs, 24 KB.
- `tanda3_bronce.py`: la etapa de 32×32 pasa a 10 canales, 19.2 M MACs, 30 KB.

```bash
python scripts/run_tanda3.py --epocas 100
```

[Correr la tercera tanda](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/correr_tanda3.ipynb)

## Cuarta tanda

Tres podas de la ResNet-56 del baseline, una por nivel, en `resultados/tanda4/`. La profundidad no cambia. No usa las redes de las tandas 2 y 3.

- `tanda4_bronce.py`: la ResNet-56 podada a 8-13-24 canales, 50 épocas. 23.6 M MACs, 24 KB.
- `tanda4_plata.py`: la misma red podada a 4-8-16, 70 épocas. 7.94 M MACs, 12 KB.
- `tanda4_oro.py`: la misma red podada a 2-4-7, 90 épocas. 1.86 M MACs, 6 KB.

```bash
python scripts/run_tanda4.py
```

[Correr la cuarta tanda](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/correr_tanda4.ipynb)

## Quinta tanda

Barrido sobre la misma ResNet-56, en `resultados/tanda5/`. Varía el ancho de cada etapa, la poda de canales internos (30, 50 y 70 %), Tucker sobre las 3×3, la destilación (alpha 0, 0.5 y 0.9) y las épocas. Tres recetas además proyectan los pesos a int8 y ajustan unas épocas, que es la idea de TQT de ESP-DL y de la poda estructurada seguida de QAT. Al terminar escribe `niveles.json`: accuracy de validación float y tamaño estimado, no el int8 del test.

```bash
python scripts/run_tanda5.py
```

[Correr la quinta tanda](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/correr_tanda5.ipynb)
