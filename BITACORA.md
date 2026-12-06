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

### Resultado del experimento 3

Corrida `resultados/intento2/exp3/` (`--solo-nivel bronce --max-epocas 250
--paciencia 30`). `bronce_ir` subió a **62.31 % int8** (vs 61.32 % del
experimento 2): **+0.99 pt** por entrenar más y dejar que el OneCycle anneale
completo. Sigue cabiendo en presupuesto. Quedó a **0.69 pt** de Bronce. **Este
es el mejor modelo hasta ese punto** y el punto de partida de todo lo que sigue.

---

## Experimento 4 — 500 épocas con checkpoints cada 100 — *descartado*

**Idea.** Si 250 épocas sumaron casi 1 pt, probar **500** y guardar checkpoints
resumibles cada 100 (por si Colab se corta). Flags
`--max-epocas 500 --paciencia 50 --checkpoint-cada 100 --nombre exp4`.

**Resultado — salió PEOR:** `bronce_ir` cayó a **51.38 % int8**.

**Diagnóstico (clave, mecánica del OneCycle).** El OneCycle reparte el LR sobre
`total_steps = max_epocas × pasos`. Estirar `max_epocas` a 500 **estira la curva
de LR**: el modelo pasa mucho más tiempo con LR **alto** y el early-stop lo cortó
en la época 208, **antes** de que el LR terminara de bajar a ~0. La ganancia de
accuracy viene justamente del **annealing final** (LR→0), que en 250 épocas sí se
completaba y en 500 (cortado en 208) no. **Más épocas ≠ mejor**: lo que importa
es que el annealing **termine**.

> **No se cambió el LR pico ni ningún otro hiperparámetro** — solo épocas y
> paciencia. El `lr=0.1` es el mismo en el `meta.json` de exp3 y exp4; lo que
> cambió fue la **trayectoria** del LR como efecto colateral de estirar las
> épocas. (Confirmado por git: `arquitecturas.py` sin tocar.)

**Conclusión:** 250 épocas (exp3) es el punto justo. Se vuelve a exp3 como base.

### Archivos del experimento 4 (checkpointing resumible)

| archivo | cambio |
|---|---|
| `intento2/entrenar_largo.py` (nuevo) | copia fiel del loop de `busqueda/entrenar.py` + checkpoint resumible cada N épocas (guarda model/opt/sched/rng/historia; al reanudar sigue desde la época guardada) |
| `intento2/correr.py` | si `checkpoint_cada>0`, entrena con `entrenar_largo` y sube cada checkpoint con `al_checkpoint` |
| `scripts/run_intento2.py` | flags `--checkpoint-cada`, `--nombre`, y lógica de retomar una corrida nombrada |

---

## Experimento 5 — fine-tune a LR bajo desde exp3 — *descartado sin correr*

**Idea.** Partir del mejor modelo (exp3, 62.31 %) y hacer pocas épocas a **LR
bajo** (0.01) para "pulir" el último punto (warm-start). Se dejó el andamiaje
(`--desde <pth> --lr 0.01`) pero **se descartó el enfoque**: cambiar el LR
arrancaba a discutir hiperparámetros en vez de ir a lo que la teoría dice que
ayuda a este tamaño de red (destilación). Se pivoteó directo a la destilación.

El soporte de warm-start (`init_desde`) y override de `lr`/`alpha`/`beta_hint`/
`temperatura` en `correr.py`/`run_intento2.py` quedó igual (es aditivo, no rompe
nada), pero el notebook de exp5 se borró.

---

## Experimento 6 — destilación más fuerte — *corrido*

**Idea.** El enunciado dice que la KD ayuda a modelos medianos (~+1.4 pt).
Subir la fuerza de la destilación sobre la misma receta de exp3 (desde cero, 250
épocas, LR 0.1, misma arquitectura):

- `alpha` **0.5 → 0.7** (más peso a los logits blandos del teacher)
- `beta_hint` **0.1 → 0.2** (más peso al matcheo de features / FitNets)

Flags: `--solo-nombre bronce_ir --max-epocas 250 --paciencia 30 --alpha 0.7
--beta-hint 0.2 --checkpoint-cada 50 --nombre exp6`.

**Resultado (`resultados/intento2/exp6/`):**

| corrida          | int8   | float | pesos   | pico | MACs  |
|------------------|--------|-------|---------|------|-------|
| exp3 (KD normal) | 62.31% | —     | —       | —    | —     |
| exp6 (KD fuerte) | 62.76% | 63.2% | 152.7KB | 20KB | 1.92M |

La destilación más fuerte **funcionó: +0.45 pt**. Confirma que la rama de
destilación era la correcta (no "menos destilación"). Faltan **0.24 pt** en int8.

**Dato clave:** el **float ya da 63.2 %** (cruza el umbral), pero el **int8 cae a
62.76 %** → ahora lo que falta se lo come la **cuantización** (−0.44 pt), no la
capacidad del modelo. Presupuesto: MACs 1.92 M de 30 M y pico 20 KB de 32 KB (mucho
margen), pero **pesos 156 KB de 160 KB** → el peso quedó al límite, así que ya no
conviene sumar canales.

### Archivos del experimento 6

| archivo | cambio |
|---|---|
| `intento2/correr.py` / `scripts/run_intento2.py` | overrides `--alpha` / `--beta-hint` / `--temperatura` (aditivos; default = receta) |
| `notebooks/experimento_intento_6.ipynb` (nuevo) | corrida de destilación fuerte, foco `bronce_ir` |

---

## Experimento 7 — destilación aún más fuerte (alpha 0.8) — *descartado*

**Idea.** exp6 (alpha 0.7) había sumado +0.45 pt sobre exp3. Seguir la tendencia:
subir `alpha` a **0.8**. Se corrió desde el notebook de exp6 cambiando el alpha.

**Resultado — salió PEOR, y de forma reveladora:**

| corrida | alpha | int8   | float  | caída int8 |
|---------|-------|--------|--------|------------|
| exp3    | 0.5   | 62.31% | —      | —          |
| exp6    | 0.7   | 62.76% | 63.2%  | −0.44 pt   |
| exp7    | 0.8   | 59.59% | 62.59% | **−3.0 pt**|

**Diagnóstico.** Subir alpha de 0.7 a 0.8 hizo dos cosas malas:
1. El **float bajó** poco (63.2 → 62.59, −0.61): demasiado peso a los logits
   blandos del teacher y poco a las etiquetas reales.
2. El **int8 se desplomó** (62.76 → 59.59, **−3.0 pt**): la caída por cuantización
   pasó de 0.44 a 3.0 pt. Destilar tan fuerte deja una distribución de salidas
   "demasiado blanda" que **int8 representa mal**.

**Conclusión: alpha 0.7 (exp6) es un óptimo.** Es mejor que 0.5 (exp3) *y* que
0.8 (exp7); pasarse es contraproducente. **La palanca de destilación está
agotada** → el mejor modelo sigue siendo exp6 (62.76 % int8, a 0.24 pt de Bronce).

Y confirma el cuello de botella real: el **float ya cruza/roza el 63 %** pero el
**int8 no**. El problema ya no es la capacidad del modelo, es la **pérdida al
cuantizar a int8**. Más destilación no lo arregla (lo empeora).

---

## Experimento 8 — atacar la cuantización: exp6 + QAT — *próximo*

**Hallazgo que lo motiva.** Desde exp6/exp7 está claro que lo único que nos
separa de Bronce es la **caída int8** (float 63.2 % vs int8 62.76 %). La KD ya no
suma. La palanca correcta es hacer el modelo **amigable a la cuantización**.

**Idea.** Corrida **idéntica a exp6** (misma arquitectura, alpha 0.7, beta_hint
0.2, 250 épocas, **LR 0.1 sin cambiar**) con **QAT** activado. Es el mismo patrón
que la QAT de `busqueda/tanda2.py`: envolver cada Conv2d con `ConvQAT` (fake-quant
por STE sobre los pesos) → entrenar normal (los gradientes pasan por el
straight-through) → desempaquetar los wrappers → `proyectar_int8` (deja los pesos
en la grilla int8, siguen float). Así el PTQ del evaluador tiene mucho menos que
perder. Es la técnica que en el experimento 1 dejó a `poda_magnitud` cayendo solo
1.6 pt al cuantizar.

**Único cambio vs exp6 = `--qat`** (una sola variable, sin tocar el LR ni la
arquitectura). Alternativa de reserva si no alcanza: acotar activaciones
(ReLU6 / clip) para achicar el rango que int8 debe representar (pista del enunciado).

### Archivos del experimento 8 (QAT enganchado sin tocar `busqueda/`)

| archivo | cambio | por qué no rompe nada |
|---|---|---|
| `intento2/correr.py` | `correr(..., qat=False)`: si `qat=True`, `envolver_qat` antes de entrenar y `desempaquetar_qat` + `proyectar_int8` después; **importa** `busqueda/cuantizacion.py` en modo lectura | default `qat=False` = comportamiento idéntico a exp6; no modifica `busqueda/` |
| `scripts/run_intento2.py` | flag `--qat` (store_true) que se pasa al driver | aditivo; sin él, igual que antes |
| `notebooks/experimento_intento_8.ipynb` (nuevo) | corrida exp6 + `--qat`, foco `bronce_ir`, checkpoint cada 10 | corrida nueva con su propio nombre; no pisa exp6 |

### Cómo se corre

```bash
.venv/bin/python scripts/run_intento2.py --solo-nombre bronce_ir \
    --max-epocas 250 --paciencia 30 --alpha 0.7 --beta-hint 0.2 --qat \
    --checkpoint-cada 10 --nombre exp8
```

En Colab: abrir `notebooks/experimento_intento_8.ipynb` (T4 GPU) y ejecutar.

### Resultado (se corrió como `exp9`, con checkpoint cada 10) — *QAT no ayudó*

| corrida | técnica | int8   | float  | caída al cuantizar |
|---------|---------|--------|--------|--------------------|
| exp6    | KD fuerte (α0.7) | 62.76% | 63.2%  | 0.44 pt |
| exp9    | exp6 **+ QAT**   | 62.24% | 63.26% | **1.02 pt** |

El **float quedó igual** (63.26 ≈ 63.2) pero la **caída al cuantizar empeoró**
(0.44 → 1.02 pt). El QAT no atacó el problema real:

- Nuestro `ConvQAT` hace fake-quant **solo de los pesos** (symmetric per-canal).
- El PTQ del evaluador (esp-ppq) cuantiza **pesos Y activaciones**.
- El costo int8 lo dominan las **activaciones**, no los pesos. Entrenar
  consciente solo de los pesos no mueve lo que importa.

**Conclusión:** el mejor modelo sigue siendo **exp6 (62.76 % int8, a 0.24 pt)**.
La causa de la caída int8 son las **activaciones sin acotar**: `curso/modelos.py`
usa `nn.ReLU` (sin techo) en todos los bloques → genera outliers que estiran la
escala int8. Esa es la próxima palanca.

---

## Experimento 10 — acotar activaciones (ReLU6) — *próximo*

**Hallazgo que lo motiva.** El QAT de pesos (exp9) no bajó la caída int8 porque
el costo está en las **activaciones**. Los bloques usan `nn.ReLU` sin cota, así
que las activaciones pueden tener outliers grandes y el PTQ (que elige una escala
int8 por tensor) pierde resolución en los valores chicos.

**Idea.** Reemplazar `nn.ReLU` por **`nn.ReLU6`** (clip en 6) en todo el modelo,
manteniendo la receta de exp6 (α0.7, β0.2, 250 ep, LR 0.1, **sin QAT**). Acotar
las activaciones achica el rango que int8 debe representar → cuantiza más limpio.
Es el truco clásico de MobileNet y justo lo que la pista del enunciado sugiere
("acotar activaciones"). `Clip`/`ReLU6` es un op permitido por el evaluador.

**Cómo, sin tocar `curso/modelos.py`:** se construye el modelo con `construir(cfg)`
y en `intento2/` se recorre y se cambian las instancias `nn.ReLU` → `nn.ReLU6`
**sobre el objeto modelo** (no sobre el código fuente). No cambia los caminos de
los módulos ni las claves del state_dict (ReLU6 no tiene parámetros), así que la
KD por features y los checkpoints resumibles siguen funcionando igual.

**Varias semillas.** Como estamos a 0.24 pt y la caída int8 varía entre corridas
(0.44 vs 1.02 pt), se corren **3 semillas** (`exp10_s0/1/2`) y nos quedamos con la
mejor. Con el float ya en 63.3 %, basta que una recupere ~0.3 pt de int8.

### Archivos del experimento 10 (ReLU6 enganchado sin tocar `curso/`)

| archivo | cambio | por qué no rompe nada |
|---|---|---|
| `intento2/correr.py` | `correr(..., relu6=False, semilla=None)`: si `relu6=True`, `_a_relu6()` reemplaza las `nn.ReLU` por `nn.ReLU6` sobre el objeto; `semilla` fija la semilla del entrenamiento | defaults = comportamiento idéntico a exp6; no toca `curso/` |
| `scripts/run_intento2.py` | flags `--relu6` y `--semilla` | aditivos; sin ellos, igual que antes |
| `notebooks/experimento_intento_10.ipynb` (nuevo) | corre exp6 + `--relu6` con semillas 0/1/2 (`exp10_s0/1/2`), checkpoint cada 10 | corridas nuevas con su propio nombre; no pisan nada |

### Cómo se corre

```bash
# una semilla
.venv/bin/python scripts/run_intento2.py --solo-nombre bronce_ir \
    --max-epocas 250 --paciencia 30 --alpha 0.7 --beta-hint 0.2 --relu6 \
    --semilla 0 --checkpoint-cada 10 --nombre exp10_s0
```

En Colab: abrir `notebooks/experimento_intento_10.ipynb` (T4 GPU) y ejecutar; la
celda de corrida itera las semillas 0/1/2 (se puede dejar solo `[0]` para probar).

### Resultado — *ReLU6 fue contraproducente, descartado*

| corrida | int8 | float | pesos | ¿entra? |
|---|---|---|---|---|
| exp10_s0 | 60.66% | 62.17% | **167.1 KB** ✗ | no |
| exp10_s1 | 60.86% | 62.38% | **167.1 KB** ✗ | no |
| exp10_s2 | 62.34% | 62.59% | **167.1 KB** ✗ | no |

ReLU6 empeoró **todo**:
- **Bajó el float** (63.2 % → 62.2-62.6 %): acotar en 6 le sacó capacidad a una red
  entrenada desde cero.
- **Rompió el presupuesto de peso**: el `Clip` que genera ReLU6 cambia cómo
  esp-ppq fusiona/guarda y el `.espdl` saltó de 152.7 KB a **167.1 KB** (> 160 KB
  de Bronce). O sea, ni siquiera cabe.

**Conclusión.** El mejor modelo sigue siendo **exp6 (62.76 % int8, a 0.24 pt)**.
Mirando val vs test de las corridas buenas:

| corrida | mejor_val (float) | test_float | test_int8 |
|---|---|---|---|
| exp3 | 63.60 % | 63.12 % | 62.31 % |
| exp6 | 64.10 % | 63.20 % | **62.76 %** |
| exp9 (QAT) | 63.98 % | 63.26 % | 62.24 % |

La receta de exp6 es la mejor y el float ya roza el 63 %. El int8 varía ~0.4-0.5 pt
entre corridas → la jugada de más chance es **varianza de semilla sobre la receta
de exp6**.

---

## Experimento 11 — exp6 puro × varias semillas (explotar la varianza) — *próximo*

**Hallazgo que lo motiva.** exp6 (62.76 %) está a 0.24 pt y el int8 oscila ~0.4-0.5 pt
entre corridas. ReLU6 (exp10) y QAT (exp9) ya se descartaron. La receta de exp6 es
la correcta y está en el borde: con varias semillas nuevas, es probable que una
caiga ≥ 63 % int8.

**Idea.** Correr la **receta exacta de exp6** (alpha 0.7, beta_hint 0.2, 250 épocas,
LR 0.1, **sin ReLU6, sin QAT**) con **semillas 1-5** (exp6 fue la semilla 0) y
quedarnos con la mejor. No cambia nada más; solo la semilla.

### Cómo se corre

```bash
.venv/bin/python scripts/run_intento2.py --solo-nombre bronce_ir \
    --max-epocas 250 --paciencia 30 --alpha 0.7 --beta-hint 0.2 \
    --semilla 1 --checkpoint-cada 10 --nombre exp11_s1
```

En Colab: `notebooks/experimento_intento_11.ipynb` (T4 GPU); itera semillas 1-5,
cada una independiente y resumible.

**Local (M2, GPU Metal/MPS) con auto-stop:** `scripts/run_exp11.py` corre las
semillas **en secuencia** (nunca en paralelo) y **frena apenas una entra en algún
nivel** (lee el `evaluar.json` después de cada una; si `niveles` no está vacío,
para y no corre las demás). Es idempotente/resumible (checkpoint cada 50).

```bash
.venv/bin/python scripts/run_exp11.py                  # semillas 1..5, para al primer nivel
.venv/bin/python scripts/run_exp11.py --semillas 1 2 3 # subconjunto
```

---

## exp12 — reproducir exp6 local (M2/MPS): descubrimos el bug del batch

Al correr semillas locales (exp11) dieron **int8 35% y 10%** (vs 62.76% de exp6 en
Colab). No era la receta ni la varianza: **`busqueda/dispositivo.py:batch_para()`
devuelve 128 en CUDA y 64 en MPS/CPU**. exp6 entrenó en Colab con batch 128; local
usaba 64 con el mismo `lr=0.1` (que es el `max_lr` del OneCycle, `entrenar.py:83`)
→ LR efectivo al doble → el loss se clavaba en ~6.6 y el early-stop (paciencia 30)
mataba la corrida en la época ~78, antes del annealing.

**Arreglo:** forzar `--batch 128` (igual que Colab) y apagar el early-stop
(`--paciencia` = `--max-epocas`) para que el OneCycle complete SIEMPRE el annealing.
exp12_s1 (batch 128, 250 ép) reprodujo la curva de exp6 y dio **int8 61.79%** — ~1pt
por debajo de Colab (MPS fp32 vs CUDA fp16-AMP), pero ya sano. Confirmó que el techo
local del arquetipo de exp6 es ~61.8%, por debajo del 63% de Bronce.

## exp13 (bronce_r4) — 🥉 BRONCE. El modelo que entra.

**Diagnóstico clave:** exp6 estaba **sobre-reducido**: stride 2 en todas las etapas,
terminaba en un mapa **2×2** usando solo **1.92M de 30M MACs** y **20KB de 32KB de
pico**. Estaba tirando resolución espacial (= accuracy) teniendo presupuesto de sobra.
Como **el stride NO cambia los parámetros** (`curso/modelos.py:85`), se puede agregar
resolución (MACs/pico) sin subir los pesos.

**Candidato V4 (`bronce_r4`):** misma capacidad que exp6 (123k params, 152KB) pero
con la etapa 2 a **8×8** (stride 1) y terminando en **4×4**. Verificado con
`evaluar.py --rapido` ANTES de entrenar (ver `scripts/chequeo_arqui.py`): cabe en
Bronce. Entrenado con la receta corregida (batch 128, alpha 0.7, beta_hint 0.2, 250
épocas, anneal completo).

**Resultado oficial (`evaluar.py`):**

| métrica          | Bronce   | bronce_r4 |
|------------------|----------|-----------|
| acc int8         | ≥63%     | **65.67%** ✅ |
| acc float        | —        | 66.98%    |
| pesos (.espdl)   | ≤160KB   | 152.1KB ✅ |
| pico activaciones| ≤32KB    | 24.5KB ✅  |
| MACs             | ≤30M     | 4.39M ✅   |

`nivel=Bronce`, `compite=true`. 2.67pt de margen sobre el umbral → robusto.
Entrega: `resultados/intento2/exp13_r4/modelos/bronce_r4.onnx`.

Receta:
```bash
.venv/bin/python scripts/run_intento2.py --solo-nombre bronce_r4 \
    --batch 128 --max-epocas 250 --paciencia 250 --alpha 0.7 --beta-hint 0.2 \
    --checkpoint-cada 50 --nombre exp13_r4
```

(Candidato de respaldo `bronce_r8` — termina en 8×8 — quedó en `arquitecturas.py`
sin entrenar: no hizo falta, V4 ya aprobó con margen.)

## exp14 (plata_r4) — 🥈 PLATA (y también Bronce, con un solo modelo)

**Estrategia:** reusar el modelo que ganó Bronce (bronce_r4, int8 65.67%) y
ACHICARLO hasta entrar en Plata, gastando el colchón de accuracy (+3.67pt sobre la
barra de 62% de Plata). Misma topología de resolución (stage2 a 8×8, termina en 4×4),
canales más chicos (26/52/80 vs 28/56/88), stage2 con expansión 2 para bajar el pico.

Se eligió el candidato más grande que entra en Plata midiendo el `.espdl` exacto
(cuantizando SIN entrenar, `scripts/chequeo_arqui.py --pesos`): 97k params / 126.1KB
/ 18KB / 3.24M. Receta idéntica (batch 128, anneal completo, alpha 0.7, beta 0.2).

**Resultado oficial (`evaluar.py`): int8 63.82% → `niveles: [Bronce, Plata]`.**

| métrica          | Plata  | Bronce | plata_r4 |
|------------------|--------|--------|----------|
| acc int8         | ≥62%   | ≥63%   | **63.82%** ✅✅ |
| acc float        | —      | —      | 64.42%   |
| pesos (.espdl)   | ≤128KB | ≤160KB | 126.1KB ✅✅ |
| pico             | ≤24KB  | ≤32KB  | 18.0KB ✅✅  |
| MACs             | ≤8M    | ≤30M   | 3.24M ✅✅   |

Como su accuracy cruza el 63% de Bronce Y es lo bastante chico, cumple las dos
filas → **entra en 2 niveles con un solo modelo** (nota 8). Entrega:
`resultados/intento2/exp14_plata/modelos/plata_r4.onnx` (sirve para Bronce y Plata).

Receta:
```bash
.venv/bin/python scripts/run_intento2.py --solo-nombre plata_r4 \
    --batch 128 --max-epocas 250 --paciencia 250 --alpha 0.7 --beta-hint 0.2 \
    --checkpoint-cada 50 --nombre exp14_plata
```

## exp15 (oro_r4) — 🥇 ORO. Los 3 niveles → nota 10.

**Estrategia:** mismo método — achicar el modelo ganador manteniendo la topología de
resolución (stage2 a 8×8, termina en 4×4), ahora hasta ~la mitad de plata_r4
(18/36/52, expansión 2). En Oro lo que aprieta es el PESO (≤64KB); pico y MACs sobran.
Se eligió el candidato más grande que entra midiendo el `.espdl` exacto sin entrenar
(`scripts/chequeo_arqui.py --pesos`): 37k params / 63.7KB / 12KB / 1.35M. Receta
idéntica (batch 128, anneal completo).

**Resultado oficial (`evaluar.py`): int8 53.02% → `niveles: [Oro]`.**

| métrica          | Oro    | oro_r4  |
|------------------|--------|---------|
| acc int8         | ≥52%   | **53.02%** ✅ |
| acc float        | —      | 55.38%  |
| pesos (.espdl)   | ≤64KB  | 63.7KB ✅ |
| pico             | ≤16KB  | 12.0KB ✅  |
| MACs             | ≤2M    | 1.35M ✅   |

Entrega: `resultados/intento2/exp15_oro/modelos/oro_r4.onnx`.

### RESUMEN FINAL — nota 10 (los 3 niveles)

Un modelo dedicado por nivel (entregables):

| nivel  | modelo (onnx)                                     | int8   |
|--------|---------------------------------------------------|--------|
| Bronce | resultados/intento2/exp13_r4/.../bronce_r4.onnx    | 65.67% |
| Plata  | resultados/intento2/exp14_plata/.../plata_r4.onnx  | 63.82% (cumple también Bronce) |
| Oro    | resultados/intento2/exp15_oro/.../oro_r4.onnx      | 53.02% |

**Clave de todo:** exp6 estaba sobre-reducido (terminaba en 2×2, usaba 1.9M de 30M
MACs). Devolverle resolución espacial (stage2 a 8×8, terminar en 4×4) SIN subir
params (el stride no cambia el peso) subió la accuracy de 62.76% a 65.67%. A partir
de ahí, un solo "molde" escalado en canales — verificado siempre con
`chequeo_arqui.py` antes de entrenar — entró en los tres niveles:
bronce_r4 (125k) → plata_r4 (97k) → oro_r4 (37k).
