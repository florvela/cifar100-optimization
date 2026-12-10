<p align="center"><img src="docs/img/logo_fiuba.png" alt="FIUBA" width="260"></p>

<p align="center">
Universidad de Buenos Aires, Facultad de Ingeniería<br>
Maestría en Inteligencia Artificial<br>
<b>Inteligencia Artificial Embebida</b>
</p>

# Optimización de una red para CIFAR-100 en ESP32-S3

**Estudiante:** Florencia Priscilla Vela
Diciembre de 2026

---

## 1. Punto de partida

CIFAR-100: imágenes de 32×32 píxeles en color, 100 clases.

![Muestras de CIFAR-100](docs/img/cifar100_muestras.png)

La cátedra nos dio una ResNet-56 ya entrenada que llega a 71.8 % en int8, pero pesa 950 KB (casi seis veces el límite de Bronce) y hace 126 M de MACs. No la achiqué: la usé como profesora para la destilación y diseñé una red alumna chica desde cero. En la Figura 1 está la profesora y en la Figura 2 la alumna, para compararlas.

![Figura 1](docs/img/fig1_profesora_resnet56.png)

*Figura 1. ResNet-56 de la cátedra, usada como profesora. La altura de cada etapa representa su resolución espacial; debajo se indican canales y parámetros.*

## 2. Cómo lo encaré

- **Destilación de conocimiento (KD):** la red chica aprende imitando al ResNet-56. Se usaron pesos alpha = 0.7 (logits) y beta-hint = 0.2 (features).
- **Entrenamiento con OneCycle:** 250 épocas, batch 128, sin early-stop, para que el learning rate complete su annealing hasta cero.
- **Diseño con presupuesto previo:** cada arquitectura se dimensionó para caber en su nivel antes de entrenar, con un chequeo rápido de pesos, pico y MACs (`scripts/chequeo_arqui.py`).
- **Evaluación:** con el evaluador oficial sobre el modelo cuantizado a int8.
- **Convoluciones separables:** los bloques ir usan una convolución depthwise (un filtro 3×3 por canal) más convoluciones pointwise (1×1). Es mucho más barato que la 3×3 completa de los bloques basic, y por eso pasé de 860 k a 125 k parámetros.
- **Menos capas y canales:** bajé de 27 bloques a 6, y Plata y Oro son la misma red que Bronce con menos canales.
- **Poda:** la probé en el tramo 1, pero no alcanzó, así que pasé a diseñar la red desde cero.

## 3. Experimentos

### Tramo 1: búsqueda inicial (Experimento 1)

Se armaron variantes del baseline (NAS con bloques dws/ir, factorización, poda) combinadas con destilación, QAT y BN-folding.

Ningún modelo entró en ningún nivel. Lo chico era impreciso (`nas_dws`, 16.9 %) y lo preciso seguía siendo enorme (`nas_ir`, 72 % pero 534 KB; `bn_folding`, 71.8 % pero 950 KB). Ni la poda ni la factorización alcanzaban para achicar la ResNet-56 sin perder accuracy, así que cambié de estrategia: diseñar una red chica desde cero.

### Tramo 2: arquitecturas dirigidas y diagnóstico (Experimentos 2 a 10)

En vez de achicar la ResNet-56, diseñé redes chicas a propósito y fui cambiando una cosa por vez para ver qué movía la accuracy.

La alumna (Figura 2) cambia los bloques basic de la profesora por bloques ir (inverted residual, los de MobileNetV2): una 1×1 que expande los canales ×3, una depthwise 3×3 y otra 1×1 que los vuelve a comprimir, con conexión residual. Además tiene 6 bloques en lugar de 27.
Un stem 3×3 de 20 canales con stride 2 baja la imagen a 16×16, y tres etapas de dos bloques con stride 2 la llevan a 8×8, 4×4 y 2×2, con 28, 56 y 88 canales.

Queda en 125 k parámetros (152 KB), 1.9 M de MACs y 20 KB de pico: unas siete veces menos parámetros que la profesora. Ese mapa final de 2×2 fue el problema que resolví en el Tramo 3.

![Figura 2](docs/img/fig2_alumna_bronce_ir.png)

*Figura 2. Red alumna diseñada desde cero, base de los experimentos del Tramo 2. Cada etapa reduce la resolución a la mitad hasta llegar a 2×2.*

| Exp | Qué se probó | Accuracy int8 | Conclusión |
|---|---|---|---|
| 2 | Primeras redes dirigidas | 61.32 % | Caben de sobra; falta accuracy |
| 3 | 250 épocas, OneCycle completo | 62.31 % | +1 punto; estaba sub-entrenado |
| 4 | 500 épocas | 51.38 % | Peor: importa que el annealing termine, no más épocas |
| 5 | Fine-tune a LR bajo | no se corrió | Descartado |
| 6 | Destilación más fuerte (alpha 0.7) | 62.76 % | Mejor del tramo; la cuantización se come lo que falta |
| 7 | Destilación alpha 0.8 | 59.59 % | Peor: alpha 0.7 es el óptimo |
| 8 y 9 | QAT | 62.24 % | No ayudó: el costo int8 está en las activaciones |
| 10 | ReLU6 para acotar activaciones | 60 a 62 % | Bajó el float y se pasó de pesos (167 KB) |

Al cierre del tramo, el mejor modelo (Exp 6) quedaba a 0.24 puntos de Bronce, con las palancas de entrenamiento y cuantización agotadas.

### Tramo 3: entrenamiento local y desbloqueo (Exp 11 a 15)

Acá pasé a entrenar en mi Mac en vez de Colab.

- **Exp 11, un bug al pasar a la Mac:** los modelos daban 35 % y 10 %. El batch por defecto era 64 en la Mac (MPS) y 128 en Colab (CUDA); con el mismo learning rate, eso duplicaba el LR efectivo y el early-stop cortaba antes del annealing.
- **Exp 12, el arreglo:** forzar batch 128 y desactivar el early-stop. Se reprodujo la curva de Colab (61.79 %).
- **Exp 13, el desbloqueo (Bronce):** el modelo de Exp 6 estaba sobre-reducido, terminaba en un mapa de 2×2 y usaba solo 1.9 M de los 30 M de MACs permitidos. Como el stride no cambia la cantidad de parámetros, se le devolvió resolución (una etapa a 8×8, final en 4×4) sin subir los pesos. La accuracy saltó de 62.76 % a 65.67 %.
- **Exp 14 y 15, Plata y Oro:** la misma red de Bronce con menos canales (Figura 3). `plata_r4` (97k parámetros) dio 63.82 % y `oro_r4` (37k parámetros) dio 53.02 %.

![Figura 3](docs/img/fig3_diseno_final.png)

*Figura 3. Diseño final: la misma red en los tres niveles. Respecto de la alumna, una etapa conserva la resolución de 8×8; entre niveles solo cambia el ancho (canales por capa).*

## 4. Resultados

| Nivel | Modelo | Accuracy int8 | Pesos | Pico | MACs |
|---|---|---|---|---|---|
| Bronce | `bronce_r4` | 65.67 % (mín. 63 %) | 152 KB (máx. 160) | 24.5 KB (máx. 32) | 4.39 M (máx. 30) |
| Plata | `plata_r4` | 63.82 % (mín. 62 %) | 126 KB (máx. 128) | 18 KB (máx. 24) | 3.24 M (máx. 8) |
| Oro | `oro_r4` | 53.02 % (mín. 52 %) | 63.7 KB (máx. 64) | 12 KB (máx. 16) | 1.35 M (máx. 2) |

Los tres los confirmó el evaluador oficial, y el de Plata también cumple Bronce.

## 5. Aprendizajes

1. **El annealing tiene que terminar.** La accuracy sale del final del schedule OneCycle. Cortar ese tramo, por early-stop o por estirar las épocas, la arruina. En la Mac hay que fijar batch 128 o el LR efectivo se dispara.
2. **Primero resolución, después capacidad.** El modelo desperdiciaba resolución espacial teniendo MACs y pico de sobra. Devolvérsela sin subir los pesos, que eran el verdadero cuello de botella, fue lo que cruzó Bronce.
3. **La pérdida por cuantización viene de las activaciones, no de los pesos.** Por eso QAT de pesos no ayudó.
4. **Más destilación no siempre es mejor:** alpha 0.7 fue el punto óptimo; 0.8 desplomó el int8.

El problema no era aprender CIFAR-100 sino comprimir sin perder accuracy; el desbloqueo fue aprovechar el cómputo sobrante para recuperar resolución espacial, y el mismo diseño achicado entró en los tres niveles.

## 6. Cómo reproducir

Cada modelo se entrena con `scripts/run_intento2.py` usando `--batch 128 --max-epocas 250 --paciencia 250 --alpha 0.7 --beta-hint 0.2` (aproximadamente 75 minutos por corrida en una Mac M2).

Para verificar una arquitectura sin entrenar: `scripts/chequeo_arqui.py` (agregar `--pesos` para el tamaño `.espdl` exacto).
