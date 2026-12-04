# cifar100-optimization

Compresión del baseline ResNet-56 de CIFAR-100 para el TP de IA Embebida.
Una sola búsqueda, en dos tandas. Sin anchos escritos a mano.

## Qué hace

Parte de la ResNet-56 del baseline. La **tanda 1** aplica técnicas que cambian el grafo: poda estructurada (magnitud y activaciones), Tucker-2, SVD de la FC, BatchNorm folding y NAS (bloques depthwise o inverted residual). El corte de cada poda o factorización sale del salto de importancia o de la energía singular.

La **tanda 2** se apila sobre esos modelos (no sobre el baseline pelado): destilación por logits y por features, QAT, poda no estructurada, y el registro de Winograd, FFT, im2col y SIMD. Se guardan los dos: el de la tanda 1 y el de la tanda 2.

Cada experimento se mide con `curso/evaluar.py` (tamaño del `.espdl`, pico, MACs, accuracy int8). Si cumple una fila, se copia a `bronce/`, `plata/` u `oro/`.

## Cómo correrlo

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "esp-ppq @ git+https://github.com/espressif/esp-ppq.git@41687222823d42e43d0dadd67011c75d361b0c2c"
python scripts/medir_baseline.py
python scripts/run_busqueda.py
```

Colab (T4):

[Correr el experimento](https://colab.research.google.com/github/florvela/cifar100-optimization/blob/main/notebooks/experimento.ipynb)

`esp-ppq` pide Python `<3.13`. Colab hoy usa 3.13. El notebook hace `git reset --hard origin/main` y corre `scripts/setup_colab.sh`, que arma un venv 3.11 con torch/CUDA y `esp-ppq`. La búsqueda usa ese intérprete, no el Python 3.13 del kernel.

Si existe el secret `GITHUB_TOKEN`, sube la carpeta de la corrida al terminar cada tanda. Si Colab se corta, `--reanudar` sigue desde la última.

## Resultados

Quedan en `resultados/busqueda/<fecha>/`:

- `tanda1/` — modelos que parten del baseline
- `tanda2/<origen>/` — técnicas apiladas sobre cada modelo de la tanda 1
- `bronce/`, `plata/`, `oro/` — copias de los que cumplen esa fila
- `tabla.txt` / `tabla.json` — comparación de todos

Lo del enunciado que usa este repo está en `curso/` (datos, modelo, evaluador y baseline). El original de la materia no se mueve.
