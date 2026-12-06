# Informe — Optimización CIFAR-100 para ESP32-S3

Resumen claro y ordenado de qué se hizo, por qué, y qué se entrega.
(El detalle cronológico completo está en `BITACORA.md`; esto es la versión fácil de leer.)

---

## 1. Qué pedía el trabajo

Entrenar una red para CIFAR-100 (100 clases) que corra en un ESP32-S3 y "entre"
en alguno de los tres niveles del leaderboard. Cada nivel exige cumplir **4
condiciones a la vez**. La accuracy que se mide es siempre la del modelo
**cuantizado a int8** (lo hace el evaluador oficial; nosotros entregamos el `.onnx`
en float).

| Nivel  | Pesos (.espdl) | Pico activaciones | MACs   | Accuracy int8 |
|--------|----------------|-------------------|--------|---------------|
| Bronce | ≤ 160 KB       | ≤ 32 KB           | ≤ 30 M | ≥ 63 %        |
| Plata  | ≤ 128 KB       | ≤ 24 KB           | ≤ 8 M  | ≥ 62 %        |
| Oro    | ≤ 64 KB        | ≤ 16 KB           | ≤ 2 M  | ≥ 52 %        |

Los niveles son **independientes**: un modelo puede cumplir más de uno. La nota va
por **cuántos niveles** se cubren en total: **1 nivel = 6, 2 = 8, 3 = 10**.

**Resultado final: los 3 niveles → nota 10.**

---

## 2. De dónde salió el código

- **`curso/`** — provisto por la cátedra. No se tocó. Incluye:
  - `curso/modelos.py`: define las redes de forma declarativa con `construir(cfg)`
    (bloques `ir` = inverted-residual de MobileNetV2, `basic` = ResNet, `dws` =
    depthwise-separable) y el baseline ResNet-56 (que se usa como "profesor").
  - `curso/evaluar.py`: el **evaluador oficial**. Cuantiza a int8 con esp-ppq y
    mide accuracy, pesos, pico y MACs. Es el que dice en qué nivel entra cada modelo.
  - `curso/datos.py`, `curso/reglas.json`, `curso/baseline_resnet56.pth`.
- **`busqueda/`** — plomería preexistente del repo (entrenamiento, destilación,
  cuantización). **No se tocó.** De acá sale `entrenar.py` (SGD + OneCycle + KD).
- **`intento2/` y `scripts/`** — **nuestro trabajo nuevo** (no toca nada de lo
  anterior; solo lo importa en modo lectura):
  - `intento2/arquitecturas.py`: la lista de modelos candidatos (los `cfg`).
  - `intento2/correr.py`: entrena cada candidato con destilación y lo mide con el
    evaluador oficial.
  - `scripts/run_intento2.py`: lanza el entrenamiento desde la línea de comandos.
  - `scripts/chequeo_arqui.py`: **verifica el presupuesto de una arquitectura SIN
    entrenar** (mide pesos/pico/MACs en segundos). Clave para no malgastar horas.

La técnica de fondo es **destilación de conocimiento (KD)**: el modelo chico aprende
imitando al baseline ResNet-56, lo que le sube la accuracy.

---

## 3. El punto de partida y los dos problemas que resolvimos

El mejor modelo previo (**exp6**) daba **62.76 % int8** entrenado en Colab —
**a 0.24 puntos de Bronce**, sin entrar en ningún nivel. Para cerrarlo aparecieron
dos problemas:

### Problema A — entrenar localmente daba resultados basura (35 %, 10 %)
Al mover el entrenamiento de Colab a la Mac (M2, GPU "MPS"), los modelos daban 35 %
y 10 %. **Causa:** `busqueda/dispositivo.py` usa **batch 128 en Colab (CUDA) pero 64
en la Mac (MPS)**. Con el mismo learning rate, bajar el batch a la mitad equivale a
duplicar el LR efectivo → el entrenamiento no converge y el "early-stop" lo cortaba
antes de tiempo.
**Solución:** forzar `--batch 128` (igual que Colab) y apagar el early-stop
(`--paciencia` alta) para que el entrenamiento **complete siempre el annealing
final** del OneCycle, que es de donde sale la accuracy.

### Problema B — el modelo estaba "sobre-reducido" (el hallazgo clave)
exp6 hacía demasiado downsampling: terminaba en un mapa de **2×2** usando solo
**1.9 M de los 30 M de MACs** permitidos. Estaba tirando resolución espacial (que es
accuracy) teniendo presupuesto de cómputo de sobra.
**Solución:** como en `curso/modelos.py` **el stride no cambia la cantidad de
parámetros**, se le devolvió resolución (dejar una etapa trabajando a **8×8** y
terminar en **4×4**) **sin subir los pesos**. La accuracy saltó de **62.76 % a
65.67 %**. Ese fue el desbloqueo.

A partir de ahí, un **único "molde"** (esa topología de resolución) **escalado en
canales** entró en los tres niveles. Cada candidato se verificó primero con
`chequeo_arqui.py` (gratis, sin entrenar) y recién después se entrenó.

---

## 4. Los experimentos, en orden

| Exp   | Qué se probó                                  | Resultado int8 | Conclusión |
|-------|-----------------------------------------------|----------------|------------|
| exp6  | Modelo base (Colab)                           | 62.76 %        | A 0.24 de Bronce; no entra |
| exp11 | Correr exp6 local (semillas)                  | 35 % / 10 %    | ❌ bug del batch (Problema A) |
| exp12 | exp6 local con **batch 128** + anneal completo | 61.79 %        | ✔️ ya converge; techo local ~1 pt bajo Colab |
| **exp13** | **Resolución: stage2 a 8×8, termina en 4×4** (mismos params) | **65.67 %** | 🥉 **BRONCE** — el hallazgo clave |
| **exp14** | exp13 achicado a 97k params                | **63.82 %**    | 🥈 **PLATA** (y además cumple Bronce) |
| **exp15** | exp13 achicado a 37k params                | **53.02 %**    | 🥇 **ORO** |

(exp3–exp10 fueron pruebas previas descartadas: más épocas, más/menos destilación,
QAT de pesos, ReLU6 — ninguna cruzó. Están en `BITACORA.md`.)

---

## 5. Lo que se entrega — un modelo por nivel

| Nivel  | Archivo `.onnx`                                        | int8    | pesos | pico | MACs  |
|--------|--------------------------------------------------------|---------|-------|------|-------|
| 🥉 Bronce | `resultados/intento2/exp13_r4/modelos/bronce_r4.onnx` | 65.67 % | 152 KB | 24.5 KB | 4.39 M |
| 🥈 Plata  | `resultados/intento2/exp14_plata/modelos/plata_r4.onnx` | 63.82 % | 126 KB | 18 KB | 3.24 M |
| 🥇 Oro    | `resultados/intento2/exp15_oro/modelos/oro_r4.onnx`     | 53.02 % | 63.7 KB | 12 KB | 1.35 M |

Los tres están confirmados por el evaluador oficial (`evaluar.py`), cada uno
entrando en su nivel. Cubren **los 3 niveles → nota 10**.
(El modelo de Plata, además, cumple la fila de Bronce, así que es doblemente seguro.)

Las tres arquitecturas son el mismo diseño escalado en canales:

```
stem (stride 2: 32→16)
  → etapa 1 (ir, stride 2: 16→8)
  → etapa 2 (ir, stride 1: se queda en 8×8)   ← la resolución que da la accuracy
  → etapa 3 (ir, stride 2: 8→4)
  → pooling global + capa lineal (100 clases)

                      canales (stem/e1/e2/e3)   params
  Bronce (bronce_r4)      20 / 28 / 56 / 88       125 k
  Plata  (plata_r4)       18 / 26 / 52 / 80        97 k
  Oro    (oro_r4)         16 / 18 / 36 / 52        37 k
```

---

## 6. Cómo reproducir cada modelo

Siempre con el venv local (`.venv/bin/python`), en la Mac:

```bash
# Bronce
.venv/bin/python scripts/run_intento2.py --solo-nombre bronce_r4 \
    --batch 128 --max-epocas 250 --paciencia 250 --alpha 0.7 --beta-hint 0.2 \
    --checkpoint-cada 50 --nombre exp13_r4

# Plata
.venv/bin/python scripts/run_intento2.py --solo-nombre plata_r4 \
    --batch 128 --max-epocas 250 --paciencia 250 --alpha 0.7 --beta-hint 0.2 \
    --checkpoint-cada 50 --nombre exp14_plata

# Oro
.venv/bin/python scripts/run_intento2.py --solo-nombre oro_r4 \
    --batch 128 --max-epocas 250 --paciencia 250 --alpha 0.7 --beta-hint 0.2 \
    --checkpoint-cada 50 --nombre exp15_oro
```

Cada corrida tarda ~75 min en la M2. Parámetros de la receta:
- `--batch 128`: igual que Colab (imprescindible en la Mac, ver Problema A).
- `--max-epocas 250 --paciencia 250`: 250 épocas, sin early-stop (anneal completo).
- `--alpha 0.7`: peso de la destilación por logits. `--beta-hint 0.2`: destilación
  por features (FitNets). Son los valores que mejor funcionaron.

Para **verificar una arquitectura sin entrenar** (pesos/pico/MACs en segundos):

```bash
.venv/bin/python scripts/chequeo_arqui.py          # MACs y pico (rápido)
.venv/bin/python scripts/chequeo_arqui.py --pesos  # + tamaño .espdl exacto (cuantiza)
```

---

## 7. En una frase

El modelo original desperdiciaba resolución espacial teniendo presupuesto de cómputo
de sobra; devolvérsela (sin subir los pesos) subió la accuracy lo justo para entrar
en Bronce, y después el mismo diseño achicado en canales entró también en Plata y
Oro. **Tres modelos, tres niveles, nota 10.**
