# Bitácora de decisiones — TP CIFAR-100 / ESP32-S3

Registro de todo lo que fuimos probando para que **algún modelo entre en algún
nivel** del leaderboard, con el razonamiento detrás de cada decisión, qué tema de
clase / qué ejemplo lo inspiró, y qué archivos se tocaron en cada paso.

> Las clases y ejemplos citados están en el repo de la materia, un nivel por
> encima de esta carpeta: `../clases/*.html` y `../ejemplos/*/`.

---

## Reglas del juego (de `curso/reglas.json`)

Para "entrar" en un nivel hay que cumplir **las 4 condiciones a la vez**. Los
niveles son **independientes** (frontera de Pareto, no acumulativos): un modelo
que cabe en un nivel estricto y además llega a la accuracy de uno más laxo entra
en **ambos**. La accuracy que se mide es SIEMPRE la **int8 simulada** (el PTQ lo
hace el propio evaluador con esp-ppq; nosotros entregamos el `.onnx` float).

| Nivel  | pesos `.espdl` | pico activ. | MACs   | acc int8 |
|--------|----------------|-------------|--------|----------|
| Bronce | ≤ 160 KB       | ≤ 32 KB     | ≤ 30 M | ≥ 63 %   |
| Plata  | ≤ 128 KB       | ≤ 24 KB     | ≤  8 M | ≥ 62 %   |
| Oro    | ≤  64 KB       | ≤ 16 KB     | ≤  2 M | ≥ 52 %   |

Nota: 1 nivel = 6, 2 = 8, 3 = 10. No se permiten pesos preentrenados externos.

---

## Experimento 1 — búsqueda original ("fuerza bruta") — *lo hiciste vos*

**Qué es.** `notebooks/experimento.ipynb` corre **exactamente 2 tandas** a través
de `scripts/run_busqueda.py`:

- `busqueda/tanda1.py`: parte del baseline (ResNet-56 del curso) y le cambia el
  **grafo** (NAS con bloques `dws`/`ir`, factorización Tucker, poda por magnitud…).
- `busqueda/tanda2.py`: **apila técnicas** sobre cada modelo de la tanda 1 (p. ej.
  destilación por logits / por features, QAT, BN-folding).

Cada modelo se exporta a ONNX, se mide con el evaluador oficial y se vuelca a una
tabla; los que pasan algún nivel se copian a `resultados/busqueda/.../bronce|plata|oro/`.

**Resultado.** En la última corrida **ningún modelo entró en ningún nivel**:

| modelo (busqueda) | int8 | float | pesos KB | pico KB | MACs M | problema |
|---|---|---|---|---|---|---|
| nas_dws | 16.9 % | 33.9 % | 130.6 | 32.0 | 9.5 | float bajo + colapso int8 (−17 pt) |
| nas_ir | 61.2 % (con feat: 72 %) | — | 533.5 | 144.0 | 65.1 | pesos + pico + MACs altos |
| poda_magnitud | 59.6 % (QAT: 64.7 %) | 61.3 % | 618.8 | 23.2 | 61.4 | pesos + MACs altos |
| bn_folding | 71.8 % | — | 950.3 | 48.0 | 125.8 | baseline casi crudo, todo alto |
| tucker | 38.6 % | — | 350.6 | 48.0 | 15.0 | acc baja |

**Diagnóstico.** Había un **hueco**: lo chico (`nas_dws`) era impreciso y lo
preciso (`nas_ir`, `poda_magnitud`, `bn_folding`) era grande. Faltaba el **punto
intermedio**. Observaciones útiles:

- La accuracy de Bronce (63 %) **ya estaba demostrada** (nas_ir con features 72 %;
  poda+QAT 64.7 %) → el problema no era "aprender CIFAR-100", era **comprimir sin
  perder accuracy**.
- `poda_magnitud` cuantiza casi sin pérdida (−1.6 pt) → su receta int8 es sana.
- `nas_dws` **colapsa** en int8 (−17 pt): las depthwise separables son difíciles
  de cuantizar.
- El **pico** lo dominan las capas tempranas a 32×32 (coincide con la pista del
  enunciado).

**Archivos (tuyos, NO se tocan — deben quedar reproducibles):**
`notebooks/experimento.ipynb`, `scripts/run_busqueda.py`, `busqueda/*`,
`curso/*`, `cifar100_opt/*`.

---

## Experimento 2 — "intento 2": arquitecturas dirigidas a un nivel — *lo hice yo*

**Objetivo.** Diseñar el punto intermedio que faltaba: redes **chicas a propósito**
(no podadas desde el baseline) dimensionadas para caber en un nivel ANTES de
gastar GPU, y recuperar accuracy con destilación.

**Regla de oro autoimpuesta:** no modificar nada de lo que usa el experimento 1.
Todo el código nuevo **reutiliza en modo lectura** `construir`, `entrenar`, la
destilación y el evaluador oficial, y escribe en una carpeta aparte
(`resultados/intento2/`).

### Decisiones de diseño y de dónde salieron

1. **Usar bloques `ir` (inverted-residual, MobileNetV2) y `dws` (depthwise
   separable) en vez de convoluciones densas.**
   - *Por qué:* dan buena accuracy por parámetro y por MAC.
   - *Inspiración:* clase `../clases/compresion_nas.html` (arquitecturas
     eficientes / NAS) y `../clases/compresion_factorizacion.html` (factorización
     y depthwise separable); ejemplos `../ejemplos/nas/` y `../ejemplos/factorization/`.
   - *En el repo:* ya existían como tipos de bloque en `curso/modelos.py`, y se
     arman declarativamente con `construir(cfg)` — así que **no escribí clases
     nuevas**, solo `cfg` dicts.

2. **Downsampling temprano: stem con stride 2 (32→16) y stages con stride 2.**
   - *Por qué:* el **pico** y los **MACs** viven en las capas a alta resolución.
     Bajar la resolución temprano los recorta ~4× por paso. Con esto el pico
     cayó a 12–20 KB (vs 144 KB de `nas_ir`, que tenía stem stride 1).
   - *Inspiración:* pista del enunciado ("las primeras capas a 32×32 dominan MACs
     y pico") + `../clases/compresion_nas.html` y `../ejemplos/nas/script02.py`.
   - *Aviso que tuve en cuenta:* el bloque `ir` **expande** canales ×exp y puede
     **subir** el pico aunque baje MACs (`../clases/compresion_factorizacion.html`).
     Por eso la expansión del bloque ocurre **a baja resolución**.

3. **Canales finales moderados (≤ 88) y expansión 3.**
   - *Por qué:* en `ir` los pesos crecen ~**cuadrático** con los canales (los 1×1
     de expand/project). Pasarse de canales rompe el presupuesto de **peso**, que
     resultó ser el cuello de botella de Bronce/Plata.

4. **Destilación de conocimiento desde el baseline (KD por logits T=4 + features
   / FitNets).**
   - *Por qué:* recuperar accuracy en una red chica entrenada desde cero. Es lo
     que llevó a `nas_ir` a 72 % en el experimento 1.
   - *Inspiración:* clase `../clases/compresion_kd.html`, ejemplos
     `../ejemplos/knowledge_distillation/`.
   - *En el repo:* `busqueda/entrenar.py` (parámetros `alpha`, `temperatura`,
     `beta_hint`) + `busqueda/destilacion.py` (proyector GAP→Linear para el hint).
   - *Matiz del enunciado:* KD ayuda a modelos medianos (~+1.4 pt) pero puede
     **perjudicar** a los muy chicos (~−3 pt). Por eso `oro_dws` usa KD **más
     suave** (`alpha=0.3, beta_hint=0.05`).

5. **La cuantización int8 la hace el evaluador (PTQ con esp-ppq); nosotros solo
   verificamos la caída.**
   - *Inspiración:* clase `../clases/compresion_cuantizacion.html`, ejemplos
     `../ejemplos/quantization/`. BN-folding lo hace esp-ppq solo
     (`../clases/compresion_optimizacion_algoritmica.html`, `../ejemplos/optimization/`).

6. **Por qué NO poda estructurada (lo que hace el experimento 1).**
   - El ratio de poda del repo es adaptativo y subirlo exigía tocar `busqueda/`
     (prohibido). Diseñar la red chica desde cero da el mismo efecto (menos pesos,
     MACs y pico) con control total. Pruning estructurado: `../clases/compresion_pruning.html`.

### Candidatos resultantes (presupuesto medido con `evaluar.py`, sin entrenar)

| candidato | camino | cfg (resumen) | params | pesos | pico | MACs | cabe en |
|---|---|---|---|---|---|---|---|
| `bronce_ir` | A (ir) | stem20/s2 · ir28×2 · ir56×2 · ir88×2 (e3) | 122k | 151 KB | 20 KB | 1.9 M | Bronce |
| `bronce_resnet` | B (basic) | stem16/s2 · basic16×3 · basic24×3 · basic32×3 | 101k | 138 KB | 12 KB | 6.4 M | Bronce |
| `plata_ir` | A (ir) | stem16/s2 · ir24×2 · ir48×2 · ir72×2 (e3) | 87k | 116 KB | 16 KB | 1.4 M | Bronce + Plata |
| `oro_dws` | A (dws) | stem16/s2 · dws32×2 · dws64×2 · dws96×2 | 36k | 55 KB | 7 KB | 0.4 M | Bronce + Plata + Oro |

Cada uno **ya cabía** estructuralmente en su nivel antes de entrenar; lo único
abierto era la accuracy.

### Archivos creados en el experimento 2 (ninguno del experimento 1 se modificó)

| archivo | qué es / qué hace |
|---|---|
| `intento2/__init__.py` | marca el paquete |
| `intento2/arquitecturas.py` | lista `CANDIDATOS` = `cfg` + receta de entrenamiento por candidato |
| `intento2/correr.py` | driver: construye → entrena con KD → exporta ONNX → evalúa oficial → tabla, en `resultados/intento2/<timestamp>/` |
| `scripts/run_intento2.py` | CLI (`--device auto`, `--reanudar`, `--solo-nivel`, `--eval-device`) + push a git |
| `notebooks/experimento_intento_2.ipynb` | notebook espejo del original, para correr en Colab (T4) |
| `intento2/README.md` | documento de estrategia / semilla del informe |

**Pushea igual que el original.** Copié la función `subir()` y el patrón de
callbacks de `run_busqueda.py`: por cada candidato hace un commit **"intento2
pesos: …"** (al exportar) y **"intento2 medido: …"** (al evaluar), y al final
**"intento2 completo, con tabla."**. Solo hace `git add` de `resultados/intento2/`,
así que **nunca commitea** nada de `resultados/busqueda/` ni del experimento 1. Si
Colab se corta, lo ya hecho quedó pusheado y se reanuda con `--reanudar`.

### Resultados de la corrida en Colab (`resultados/intento2/20261204-224502/`)

| modelo | **int8** | float | espdl | pico | MACs | ¿entra? | le falta |
|---|---|---|---|---|---|---|---|
| **bronce_ir** | **61.32 %** | 62.84 % | 152 KB ✓ | 20 KB ✓ | 1.9 M ✓ | ninguno | **+1.68 pt** de acc |
| plata_ir | 59.52 % | 60.74 % | 117 KB ✓ | 16 KB ✓ | 1.4 M ✓ | ninguno | acc |
| bronce_resnet | 58.56 % | 59.11 % | 140 KB ✓ | 12 KB ✓ | 6.4 M ✓ | ninguno | acc |
| oro_dws | 34.59 % | 34.75 % | 55 KB ✓ | 7 KB ✓ | 0.4 M ✓ | ninguno | acc (lejos) |

**Diagnóstico post-resultados.**
- Los 4 **caben de sobra** en presupuesto → el diseño estructural funcionó
  exactamente como lo medimos. Lo único que falta es **accuracy**.
- `bronce_ir` quedó a **1.68 pt** de Bronce.
- La caída int8 es chica (−1.5 pt: 62.84 → 61.32) → **no es problema de
  cuantización**, el modelo rinde poco en **float**.
- Hay muchísimo margen sin usar: **MACs 1.9 M de 30 M**, **pico 20 KB de 32 KB**.

### Variante descartada: "downsamplear menos" (medida, sin entrenar)

Idea: usar el margen de MACs/pico manteniendo más resolución espacial (poner el
stage 1 en stride 1 para no bajar de 16×16 tan pronto), a ver si sube la accuracy
gratis. **Medición:**

| variante | pesos | pico | MACs | cabe |
|---|---|---|---|---|
| `bronce_ir` actual | 151 KB | **20 KB** | 1.9 M | Bronce |
| stage1 stride1 (más resolución) | 151 KB | **49 KB** ✗ | 6.3 M | ninguno |

**Descartada:** al no downsamplear, el `ir` expande ×3 **a 16×16** y el pico salta
a **49 KB** (> 32 KB de Bronce). Confirma el aviso de clase sobre `ir` subiendo el
pico. Conclusión: con el peso casi en el tope y el pico atado al downsampling, la
palanca de accuracy que queda **no es arquitectónica, es de entrenamiento**.

---

## Experimento 3 — entrenar más y frenar solo, foco en Bronce — *próximo*

**Hallazgo que lo motiva.** Mirando la curva de `bronce_ir` (en su `meta.json`):

- Entrenó las **120 épocas completas** (no cortó por early-stop).
- `mejor_val` = **63.08 %** → en validación llegó a tocar 63 %.
- Las últimas épocas seguían **subiendo** (118: 62.72 %, 119: 62.82 %, 120: 63.08 %).
  La curva **no hizo plateau**; se cortó porque el schedule **OneCycle** terminó ahí
  con el LR ya en ~0.

→ El modelo quedó **sub-entrenado, no saturado**. La palanca más confiable y
barata (sin tocar arquitectura ni romper presupuestos) es **entrenar más épocas**.

### Sobre "que las épocas frenen solas" (tu pregunta)

**Sí, el early-stopping ya existe y funciona** igual que en tus experimentos
originales. En `busqueda/entrenar.py`:

- Corta cuando la validación **no mejora `paciencia` épocas seguidas** (líneas
  142–150), y además **restaura el mejor checkpoint** (`mejor_estado`), no se
  queda con la última época.
- **Pero** el scheduler OneCycle ata el LR a `max_epocas` (`total_steps =
  max_epocas × pasos_por_época`, línea 82). Con `max_epocas` bajo, la val mejora
  de a poco **hasta el final del schedule**, así que nunca llega a `paciencia`
  épocas sin mejorar → corre todas. Por eso `bronce_ir` hizo las 120.

**Conclusión:** hay que hacer **las dos cosas** — subir `max_epocas` (para estirar
el OneCycle y darle aire) **y** dejar la `paciencia` para que frene solo si de
verdad hace plateau. Se queda con el mejor checkpoint de todos modos.

### Decisiones del experimento 3

1. **Foco en Bronce** (el aprobado, nota 6). Se corren los candidatos que apuntan
   a Bronce; `bronce_ir` es el favorito (a 1.68 pt) y `bronce_resnet` queda de red
   de seguridad (camino B, bloques `basic`, cuantiza distinto).
2. **Subir las épocas y frenar solo:** `max_epocas` alto (p. ej. 250) con
   `paciencia` ~30. El OneCycle anneala más lento → suele sumar 1–2 pt en redes
   chicas, justo lo que falta.
3. **No se toca la arquitectura** → sigue cabiendo igual en presupuesto.

### Archivos cambiados en el experimento 3

| archivo | cambio | por qué no rompe el experimento 2 |
|---|---|---|
| `intento2/correr.py` | `correr(...)` acepta overrides opcionales `max_epocas` / `paciencia` (default `None` = usar la receta) | sin pasarlos, se comporta idéntico al experimento 2 |
| `scripts/run_intento2.py` | flags nuevos `--max-epocas` / `--paciencia`, que se pasan al driver | aditivos; sin ellos, igual que antes |
| `notebooks/experimento_intento_3.ipynb` | notebook nuevo que corre `run_intento2.py --solo-nivel bronce --max-epocas 250 --paciencia 30` | corrida nueva con su propio timestamp; no pisa `20261204-224502` |

Los resultados del experimento 2 quedan intactos (están en git y en su carpeta con
timestamp). El experimento 3 es una corrida nueva.

### Cómo se corre

```bash
# experimento 2 (como estaba): todos los candidatos, receta por defecto
.venv/bin/python scripts/run_intento2.py

# experimento 3: foco Bronce, más épocas, frena solo
.venv/bin/python scripts/run_intento2.py --solo-nivel bronce --max-epocas 250 --paciencia 30
```

En Colab: abrir `notebooks/experimento_intento_3.ipynb` (T4 GPU) y ejecutar.

### Si aún así no cruza el 63 % (ideas de reserva)

- Afinar la KD (subir `alpha` a 0.6–0.7 para pesar más los logits del teacher).
- Reasignar capacidad dentro del presupuesto de peso (más bloques a baja
  resolución, donde el pico no sube).
- `plata_ir` también cabe en Bronce: entrenarlo largo y ver si llega a 63 %.
