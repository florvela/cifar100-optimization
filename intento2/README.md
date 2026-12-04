# Intento 2 — arquitecturas dirigidas a entrar en un nivel

Segundo intento del TP CIFAR-100 / ESP32-S3. **No modifica** el flujo original
(`experimento.ipynb`, `busqueda/`, `resultados/busqueda/`): todo es código nuevo
que reutiliza en modo lectura `construir`, `entrenar`, la destilación y el
evaluador oficial, y escribe en `resultados/intento2/`.

## Por qué

En la búsqueda original ningún modelo entró en un nivel: lo chico era impreciso
(`nas_dws`: 16.9 % int8) y lo preciso era grande (`nas_ir` 72 %, pero 534 KB /
65 M MACs / 144 KB de pico). Faltaba el punto intermedio.

Umbrales (de `curso/reglas.json`), que hay que cumplir **los 4 a la vez**:

| Nivel  | pesos `.espdl` | pico activ. | MACs   | acc int8 |
|--------|----------------|-------------|--------|----------|
| Bronce | ≤ 160 KB       | ≤ 32 KB     | ≤ 30 M | ≥ 63 %   |
| Plata  | ≤ 128 KB       | ≤ 24 KB     | ≤  8 M | ≥ 62 %   |
| Oro    | ≤  64 KB       | ≤ 16 KB     | ≤  2 M | ≥ 52 %   |

Los niveles son independientes (un modelo que cabe en uno estricto y llega a la
accuracy de uno más laxo entra en **ambos**).

## Estrategia

- **Stem stride 2 (32→16) + stage1 stride 2 (→8×8)**: el ensanche de los bloques
  ocurre a baja resolución → el pico cae a 12–20 KB (vs 42–48 KB sin
  downsamplear). Ataca la pista "las primeras capas a 32×32 dominan MACs y pico".
- **Bloques `ir` (MobileNetV2)** para accuracy que cuantiza bien; `basic` como
  camino alternativo; `dws` para el tamaño mínimo de Oro.
- **Canales finales moderados** (en `ir` los pesos crecen ~cuadrático con los
  canales) para no pasarse del presupuesto de peso.
- **Destilación del baseline** (KD por logits T=4 + features/FitNets) para
  recuperar accuracy.

## Candidatos (presupuesto medido con `evaluar.py`, sin entrenar)

Cada uno **ya cabe** estructuralmente en su nivel; lo único abierto es la
accuracy, que la decide el entrenamiento.

| candidato       | camino   | params | pesos   | pico   | MACs   | cabe en            |
|-----------------|----------|--------|---------|--------|--------|--------------------|
| `bronce_ir`     | A (ir)   | 122k   | 151 KB  | 20 KB  | 1.9 M  | Bronce             |
| `bronce_resnet` | B (basic)| 101k   | 138 KB  | 12 KB  | 6.4 M  | Bronce             |
| `plata_ir`      | A (ir)   | 87k    | 116 KB  | 16 KB  | 1.4 M  | Bronce + Plata     |
| `oro_dws`       | A (dws)  | 36k    | 55 KB   | 7 KB   | 0.4 M  | Bronce+Plata+Oro   |

Sobra presupuesto de MACs (se usan 1–6 M de 30 M). Si la accuracy queda corta,
hay margen para ensanchar o downsamplear menos (subiendo el pico hasta su tope)
sin romper el peso. Editar `arquitecturas.py` y volver a correr.

## Cómo se corre

En Colab: abrir `notebooks/experimento_intento_2.ipynb` (T4 GPU) y ejecutar las
celdas. Local:

```bash
.venv/bin/python scripts/run_intento2.py                 # device auto, todos
.venv/bin/python scripts/run_intento2.py --reanudar      # sigue la última corrida
.venv/bin/python scripts/run_intento2.py --solo-nivel bronce
```

- Device de entrenamiento: `auto` (CUDA/MPS/CPU). Evaluación oficial: CPU.
- Es idempotente: un candidato ya medido se saltea (se puede reanudar).
- Resultados en `resultados/intento2/<timestamp>/`: `.onnx`/`.pth`/`.json` por
  candidato, `tabla.txt`, y copias en `bronce/ plata/ oro/` de los que entren.

## Entrega

Se entregan los `.onnx` **float** que entren (p.ej. `bronce_ir.onnx` como
`bronce.onnx`); la cuantización int8 la hace el evaluador. Ver `tabla.txt` y los
`.json` para los números oficiales por candidato.
