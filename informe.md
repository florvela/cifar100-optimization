# Informe — Optimización CIFAR-100 para ESP32-S3

Resumen claro y ordenado de todo lo que se hizo en este proyecto, en orden, con el
porqué de cada paso. (El detalle cronológico completo, con fragmentos de código y
mediciones, está en `BITACORA.md`; esto es la versión fácil de leer.)

---

## 1. Qué pedía el trabajo

Entrenar una red para CIFAR-100 (100 clases) que corra en un ESP32-S3 y "entre" en
alguno de los tres niveles del leaderboard. Cada nivel exige cumplir **4 condiciones
a la vez**. La accuracy que se mide es siempre la del modelo **cuantizado a int8** (lo
hace el evaluador oficial; se entrega el `.onnx` en float).

| Nivel  | Pesos (.espdl) | Pico activaciones | MACs   | Accuracy int8 |
|--------|----------------|-------------------|--------|---------------|
| Bronce | ≤ 160 KB       | ≤ 32 KB           | ≤ 30 M | ≥ 63 %        |
| Plata  | ≤ 128 KB       | ≤ 24 KB           | ≤ 8 M  | ≥ 62 %        |
| Oro    | ≤ 64 KB        | ≤ 16 KB           | ≤ 2 M  | ≥ 52 %        |

Los niveles son **independientes**: un modelo puede cumplir más de uno. La nota va
por **cuántos niveles** se cubren en total: **1 nivel = 6, 2 = 8, 3 = 10**.

**Resultado final: los 3 niveles → nota 10.**

---

## 2. Qué es material de la cátedra y qué se construyó en el proyecto

**Lo provisto por la cátedra** (no es trabajo del proyecto):
- `curso/` — el baseline **ResNet-56** (`baseline_resnet56.pth`, que se usa como
  "profesor" para la destilación), el **evaluador oficial** `curso/evaluar.py` (es el
  que cuantiza a int8 con esp-ppq y dice en qué nivel entra cada modelo), el
  constructor de redes `curso/modelos.py` (`construir(cfg)` y los tipos de bloque
  `ir`/`dws`/`basic`), `curso/datos.py` y `curso/reglas.json`.
- El material teórico y de ejemplos de la materia (`../clases/*.html`,
  `../ejemplos/*/`), citado como inspiración de cada decisión.

**Lo construido en este repo** (el trabajo del proyecto):
- `busqueda/`, `notebooks/experimento.ipynb`, `scripts/run_busqueda.py`,
  `cifar100_opt/` — la **búsqueda inicial** (Experimento 1): el motor que arma
  variantes del baseline, las entrena/comprime y las mide. A partir del Experimento
  2 **no se volvió a tocar**, para que esa búsqueda quede reproducible.
- `intento2/` (`arquitecturas.py`, `correr.py`, `entrenar_largo.py`),
  `scripts/run_intento2.py`, `scripts/chequeo_arqui.py`, `notebooks/experimento_intento_*.ipynb`
  — el **diseño dirigido** de redes chicas a medida (Experimentos 2 en adelante,
  hasta los modelos finales). Todo esto **reutiliza en modo lectura** el constructor,
  el entrenador y el evaluador; nunca modifica la búsqueda inicial ni `curso/`.

La técnica de fondo en todo el proyecto es **destilación de conocimiento (KD)**: la
red chica aprende imitando al baseline ResNet-56, lo que le levanta la accuracy.

---

## 3. El camino, paso a paso

La historia tiene tres tramos: la búsqueda inicial (no entró en ningún nivel), una
larga cadena de diagnóstico afinando entrenamiento y cuantización (se acercó pero no
cruzó), y el desbloqueo final (un cambio de arquitectura que entró en los tres).

### Tramo 1 — La búsqueda inicial (Exp 1): nada entró, pero mostró el hueco
La búsqueda por "fuerza bruta" (`experimento.ipynb` → `tanda1` + `tanda2`) arma
variantes del baseline (NAS con bloques `dws`/`ir`, factorización, poda) y les apila
técnicas (destilación, QAT, BN-folding). **Ningún modelo entró en ningún nivel:** lo
chico era impreciso (`nas_dws` 16.9 %) y lo preciso era enorme (`nas_ir` 61→72 % pero
534 KB; `bn_folding` 71.8 % pero 950 KB). **Conclusión:** la accuracy de Bronce ya
estaba demostrada; el problema no era *aprender* CIFAR-100 sino **comprimir sin perder
accuracy**. Faltaba un punto intermedio.

### Tramo 2 — Arquitecturas dirigidas y la cadena de diagnóstico (Exp 2–10)
En vez de podar el baseline, se diseñaron redes **chicas a propósito** (bloques `ir`,
downsampling temprano para controlar pico y MACs) y se recuperó accuracy con
destilación. Cada candidato se dimensionó para **caber en su nivel ANTES de entrenar**.
A partir de ahí, una serie de experimentos fue aislando qué palanca movía la accuracy:

| Exp | Qué se probó | int8 | Conclusión |
|-----|--------------|------|------------|
| 2  | Primeras redes dirigidas (`bronce_ir`, etc.) | 61.32 % | Caben de sobra; falta accuracy (a 1.68 pt) |
| 3  | Entrenar 250 épocas y dejar completar el OneCycle | 62.31 % | +1 pt; el modelo estaba sub-entrenado |
| 4  | 500 épocas | 51.38 % | ❌ peor: estirar épocas corta el annealing antes de LR→0. Lo que importa es que el annealing **termine**, no "más épocas" |
| 5  | Fine-tune a LR bajo | — | Descartado sin correr (abría a discutir hiperparámetros) |
| 6  | Destilación más fuerte (alpha 0.5→0.7) | **62.76 %** | +0.45 pt. Mejor modelo del tramo. Float ya daba 63.2 %: lo que falta se lo come la cuantización |
| 7  | Destilación aún más fuerte (alpha 0.8) | 59.59 % | ❌ peor: pasarse de KD desploma el int8. alpha 0.7 es el óptimo |
| 8/9| QAT (cuantización consciente de pesos) | 62.24 % | ❌ no ayudó: el costo int8 lo dominan las **activaciones**, no los pesos |
| 10 | Acotar activaciones con ReLU6 | 60–62 % | ❌ bajó el float y encima rompió el presupuesto de peso (167 KB) |

Al final del tramo 2, el mejor seguía siendo **exp6: 62.76 % int8, a solo 0.24 pt de
Bronce**, pero todas las palancas de *entrenamiento* y *cuantización* estaban agotadas.

### Tramo 3 — El tramo local y el desbloqueo (Exp 11–15)

**Exp 11 — mudanza a la Mac, y un bug.** Al pasar el entrenamiento de Colab a la Mac
(M2, GPU "MPS") los modelos daban **35 % y 10 %**. **Causa:** `busqueda/dispositivo.py`
usa **batch 128 en Colab (CUDA) pero 64 en la Mac (MPS)**; con el mismo learning rate,
medio batch equivale a duplicar el LR efectivo → no converge y el early-stop lo cortaba
antes del annealing.

**Exp 12 — el arreglo.** Forzar `--batch 128` (igual que Colab) y apagar el early-stop
(`--paciencia` alta) para que el OneCycle **complete siempre el annealing**. Así el
entrenamiento local reprodujo la curva de Colab (**61.79 %**, ~1 pt por debajo por
diferencias numéricas MPS vs CUDA). Ya sano, pero todavía bajo 63 %.

**Exp 13 — el desbloqueo (🥉 Bronce).** El hallazgo clave: exp6 estaba
**sobre-reducido** — hacía tanto downsampling que terminaba en un mapa de **2×2**,
usando solo **1.9 M de los 30 M de MACs** permitidos. Estaba tirando resolución
espacial (que es accuracy) teniendo presupuesto de cómputo de sobra. Como en
`curso/modelos.py` **el stride no cambia la cantidad de parámetros**, se le devolvió
resolución (una etapa trabajando a **8×8**, terminando en **4×4**) **sin subir los
pesos**. La accuracy saltó de **62.76 % a 65.67 %** → **entró en Bronce** con margen.

**Exp 14 y 15 — Plata y Oro con el mismo molde.** Con el 65.67 % había mucho colchón
de accuracy. Se tomó ese mismo diseño y se lo **achicó en canales** para entrar en los
niveles más estrictos, verificando siempre el presupuesto sin entrenar
(`chequeo_arqui.py`): `plata_r4` (97k params) dio **63.82 %** → entró en **Plata** (y
también en Bronce), y `oro_r4` (37k params) dio **53.02 %** → entró en **Oro**.

---

## 4. Los dos aprendizajes que lo resolvieron

1. **El annealing tiene que terminar.** La accuracy de estas redes sale del final del
   schedule OneCycle (LR→0). Early-stop o "más épocas" que cortan ese tramo lo arruinan
   (Exp 3 vs 4). Y en la Mac hay que fijar `--batch 128` o el LR efectivo se dispara
   (Exp 11 vs 12).
2. **Primero resolución, después capacidad.** El modelo desperdiciaba resolución
   espacial teniendo MACs y pico de sobra. Devolvérsela (sin subir los pesos, que eran
   el cuello de botella real) fue lo que cruzó Bronce. Después, el mismo molde achicado
   en canales entró en Plata y Oro (Exp 13→14→15).

---

## 5. Lo que se entrega — un modelo por nivel

| Nivel  | Archivo `.onnx`                                        | int8    | pesos | pico | MACs  |
|--------|--------------------------------------------------------|---------|-------|------|-------|
| 🥉 Bronce | `resultados/intento2/exp13_r4/modelos/bronce_r4.onnx` | 65.67 % | 152 KB | 24.5 KB | 4.39 M |
| 🥈 Plata  | `resultados/intento2/exp14_plata/modelos/plata_r4.onnx` | 63.82 % | 126 KB | 18 KB | 3.24 M |
| 🥇 Oro    | `resultados/intento2/exp15_oro/modelos/oro_r4.onnx`     | 53.02 % | 63.7 KB | 12 KB | 1.35 M |

Los tres confirmados por el evaluador oficial (`curso/evaluar.py`), cada uno entrando
en su nivel. Cubren **los 3 niveles → nota 10**. (El de Plata, además, cumple la fila
de Bronce, así que es doblemente seguro.)

Las tres arquitecturas son el **mismo diseño escalado en canales**:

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
- `--batch 128`: igual que Colab (imprescindible en la Mac, ver Tramo 3 / Exp 11-12).
- `--max-epocas 250 --paciencia 250`: 250 épocas, sin early-stop (anneal completo).
- `--alpha 0.7 --beta-hint 0.2`: pesos de la destilación (logits + features). Son los
  valores que mejor funcionaron (Exp 6-7).

Para **verificar una arquitectura sin entrenar** (pesos/pico/MACs en segundos), que
fue clave para no malgastar GPU:

```bash
.venv/bin/python scripts/chequeo_arqui.py          # MACs y pico (rápido)
.venv/bin/python scripts/chequeo_arqui.py --pesos  # + tamaño .espdl exacto (cuantiza sin entrenar)
```

---

## 7. En una frase

La búsqueda inicial mostró que el problema no era aprender CIFAR-100 sino comprimir
sin perder accuracy; tras agotar las palancas de entrenamiento y cuantización, el
desbloqueo fue darse cuenta de que el modelo desperdiciaba resolución espacial teniendo
cómputo de sobra. Devolvérsela (sin subir los pesos) cruzó Bronce, y el mismo diseño
achicado en canales entró también en Plata y Oro. **Tres modelos, tres niveles, nota 10.**
