# Diario de trabajo (copia íntegra de las notas del proyecto)

Estas son las 8 notas que se fueron guardando durante el trabajo en el Project "deep learning" de claude.ai (el asistente Claude las escribía y actualizaba tras cada fase, con mis decisiones y los resultados que yo le pasaba). Se copian sin cambios, en orden cronológico. Las fechas de creación y actualización que indica el Project están en UTC (en Madrid, +1 hora).

---

## Nota 1: `progreso_competicion_DL.md` (creada 07/12/2026 17:07 UTC, última actualización 26/12/2026 11:46 UTC)

# Competición Deep Learning (trabajo individual de Ignacio) – memoria del proceso

Última actualización: 2026-12-26 12:55 (hasta cv10)
(Este documento es la memoria completa: enunciado, entorno, decisiones, experimentos con su argumentación y plan. Sirve de base del informe.)

## 1. Enunciado (versión actualizada, 26/12/2026)
- Clasificación de caras con **solo MLPs**. **Prohibido: CNN, transformers, LSTM, modelos preentrenados Y ENSEMBLES.** Usar algo prohibido = último puesto. Solo lo visto en DL (máster) y Machine Learning.
- Train: X (240 × 5600, imágenes 70 ancho × 80 alto aplanadas), Y (240 etiquetas, 40 clases, 6 fotos por clase). Fotos con transformaciones aleatorias.
- **Entrega = modelo ONNX.** ZIP con SOLO `modelo.onnx` (sin carpetas) a Codabench (competición CUNEF_2627_MCD_RNA); mismo .onnx a Canvas; informe PDF máx. 3 págs.
  - Entrada n × 5600 píxeles tal cual; normalización dentro del modelo. Salida n × K probabilidades (filas suman 1; softmax dentro). Prob. 0 a la clase correcta → M2 infinito. Error de formato = último puesto.
  - Starter kit (tras aprobación): `exportar_onnx.py`, `ejemplo_ensemble.py` (ensembles prohibidos), `validar_onnx.py`. Requiere onnx, onnxruntime, onnxscript.
- **Fechas:** final sáb **16/01/2027, 8:00–20:00**, un solo intento (informe en Canvas hasta 20:00). Checkpoints OPCIONALES (1 envío cada uno): **lun 28/12/2026 y lun 04/01/2027, 9:00–21:00**.
- Codabench: una cuenta por grupo (`cunef_2627_mcd_rna_es|en_<n>`); la crea un compañero de Ignacio; cada uno trabaja por separado con su modelo. Requiere aprobación del profesor.
- Nota: 3 pt ranking (media de rankings M1 y M2) + 1 pt informe. M1 = 0.7·acc + 0.3·top-3 (↑). M2 = NLL (↓); ln 40 = 3.689. Nota mínima según actitud/esfuerzo (a 19/12/2026: 0 grupo español, 5 grupo inglés).
- Informe (máx. 3 págs, tablas y gráficas > texto): exploración y preprocesado; splits y justificación; procedimiento experimental (configuraciones, orden, resultados, interpretación razonada de por qué un cambio mejora o empeora); modelo final y su validación. Errores conceptuales penalizan.
- Si el profesor sospecha: pedirá un único script PyTorch que reproduzca todo (tablas, gráficas, modelo final y ONNX). Semillas fijas. IA permitida pero todo debe poder explicarse, justificarse y reproducirse; el profesor detecta si no se ha entrenado de verdad.
- Recomendaciones del profesor: registrar cada experimento desde el principio; guardar con `torch.save` los mejores pesos; el día final cargar el mejor y exportar; validar con `validar_onnx.py`; probar el proceso en los checkpoints; subir código limpio e informe a GitHub.
- Índice del curso (jmaronas.github.io): SGD, momentum, regresión/clasificación multiclase, autodiff, PyTorch, redes FC con dropout/batchnorm/conexiones residuales, ReLU/sigmoide/tanh, MultiStepLR, L2, normalización, validación cruzada.

## 2. Entorno y forma de trabajo
- Repo GitHub: ignaciochurru10/COMPETITION-DEEP-LEARNING (rama main; Ignacio trabaja solo en main, sin PRs: commit + Sync Changes en VS Code). Carpeta local (iCloud): `~/Library/Mobile Documents/com~apple~CloudDocs/ESTUDIOS/MASTER DATA SCIENCE AND IA/ASIGNATURAS CUATRI 1/deep learning/competition/COMPETITION-DEEP-LEARNING`.
- Mac, `python3` 3.14; ejecutar en el terminal de VS Code (no con el botón play). Instalado: numpy, matplotlib, scikit-learn, PyTorch, onnx, onnxruntime, onnxscript.
- Claude edita el `CONFIG` de `experimento_cv.py` en su carpeta cuando Ignacio lo pide; Ignacio ejecuta, hace commit y sincroniza. Si VS Code no muestra el cambio: cerrar y reabrir la pestaña.
- Preferencias: ir muy poco a poco, entender cada paso; antes de cada experimento Claude le pide predecir qué pasará; Claude interpreta los resultados y propone el siguiente. Mensajes de commit descriptivos (el historial de GitHub cuenta el proceso). Ignacio quiere que Claude guarde la memoria de cada paso, proceso, decisión y argumentación.
- Metodología acordada: tocar un hiperparámetro cada vez, probar lo visto en clase que el trabajo permita, comparar con validación cruzada y argumentar cada decisión.
- Presupuesto de experimentos (orientativo): 30–50 en fases (no 100). Razón: informe de 3 págs; riesgo de sobreajustar la validación al elegir la mejor entre muchas (maldición del ganador; ruido ±0.03 en M1) → confirmar finalistas con otra partición de folds.

## 3. Archivos
- Repo: `ver_dataset.py`, `paso1_preparar_datos.py`, `paso2_primer_mlp.py`, `paso2_curvas.png`, `dataset_completo.png`, datasets, `modelo.py` (MLP con normalización y softmax dentro, EPS=1e-6 para evitar prob. 0; opción `batchnorm`), `experimento.py` (fase 1: reparto único 160/80), `experimento_cv.py` (fase 2: CV), `exportar_onnx.py` (`python3 exportar_onnx.py <nombre>` → `entrega/modelo.onnx` + `modelo.zip` con solo modelo.onnx + comprobaciones onnxruntime; lee `batchnorm` del .pt, compatible con modelos antiguos), `.gitignore` (excluye `modelos/` y `entrega/`), carpeta `registro/` (CSV, logs, curvas; se sube a git).
- `experimento_cv.py`: CV estratificada de 6 folds (mismos folds en todos los experimentos, random_state=0; 200 train / 40 val por fold, 1 foto por persona en val), 3 semillas (0,1,2) → 18 entrenamientos por configuración; registra media ± desviación en `registro/experimentos_cv.csv` (desde cv10 incluye columna `batchnorm`; las filas antiguas se migraron con False); guarda logs medios y curvas; además entrena un modelo con las 240 fotos y lo guarda en `modelos/<nombre>.pt`. No permite repetir nombre. Salta lotes de 1 sola foto (necesario con batch norm).

## 4. Diario de decisiones y argumentación
1. **Preprocesado:** píxeles /255; estandarización con media/std solo de entrenamiento (si no, fuga de información); reparto estratificado. En el modelo final la normalización va dentro del modelo (requisito ONNX).
2. **Línea base (exp01):** MLP 5600→512→256→40 ReLU, SGD lr 0.01 mom 0.9, batch 32, 100 épocas, sin regularizar. Sobreajuste: train 100 %, val 82,5 % (hold-out 160/80): M1 0.866, M2 0.514.
3. **Exp02 dropout 0.5 (hold-out único):** M1 0.8625, M2 0.496: sin diferencia clara. Lección: con 80 fotos de validación 1 foto = 1,25 pts; el hold-out único no permite decidir.
4. **Decisión: validación cruzada (6 folds × 3 semillas)** para separar mejora real de ruido. Misma partición en todos los experimentos.
5. **Dropout 0.5 en CV (cv02): empeora claramente** (M1 −4 pts, M2 ×2). La val loss baja hasta ~época 20–40 y luego sube (red confiada en sus errores; M2 lo castiga). El hold-out daba una conclusión engañosa → buena frase del informe.
6. **Weight decay 0 → 1e-3 → 1e-2 → 1e-1:** hasta 1e-2 sin diferencias significativas (1e-2 el mejor numéricamente: M1 0.902, M2 0.456, menor desviación; train loss 0.018 en vez de 0.0007); 1e-1 sobrerregulariza (train loss atascada en 0.2; M1 0.876, M2 0.715).
7. **Meseta:** el modelo base está en M1 ≈ 0.90, M2 ≈ 0.45–0.48; regularizar más con dropout/L2 no basta.
8. **Capacidad (wd 0.01):** [512,256] → [256,128] → [128,64]: M1 0.902 → 0.898 → 0.897; M2 0.456 → 0.464 → 0.484 (dentro del ruido). Tiempos 58 → 30 → 16 s. Todas llegan a 100 % en train. El tamaño (128–512) no es el factor limitante.
9. **Base para las siguientes fases: [256,128], wd 0.01 (cv06):** mismo rendimiento que [512,256] con mitad de parámetros y tiempo.
10. **Learning rate (cv08, cv09):** lr 0.001 → M1 0.888, M2 0.551: con 100 épocas la red está infraentrenada (la val loss aún bajaba en la época 99); lr y nº de épocas están acoplados, así que 0.001 no es "peor" en general sino insuficiente con este presupuesto. lr 0.03 → M1 0.900, M2 0.474: igual que 0.01 (curva más irregular al principio). Conclusión: **lr 0.01 se mantiene** (0.01 ≈ 0.03 > 0.001).
11. **Batch normalization (cv10, tras cada Linear oculta, antes de ReLU), resultado mixto:**
    - M1 sube: 0.911 ± 0.043 frente a 0.898 ± 0.028 de cv06 (acc val 0.888 vs 0.872; top-3 0.965 vs ~0.96). Mejora de ~1.3 pts, menor que la desviación entre ejecuciones (±0.03–0.04), por tanto **no concluyente**; sí es la mejor M1 hasta ahora.
    - M2 empeora claramente: 0.765 ± 0.117 frente a 0.464 ± 0.095 (≈ +65 %), más que la desviación → **real**.
    - Curvas: BN aprende más rápido (val acc época 10: 0.887 vs 0.825; val loss época 10: 0.91 vs 0.62… la loss de BN es mayor aun con mejor acc), la val loss mínima es 0.68 en la época 36 y después **sube hasta 0.76** (en cv06 el mínimo es 0.462 en la época 84 y acaba en 0.464). Train loss final 0.058 (vs 0.018). Es decir: acierta más pero con probabilidades peor calibradas (sobreconfianza en los errores), el mismo patrón que el dropout 0.5 pero menos extremo.
    - Interpretación (hipótesis a verificar): BN con lotes de 32 introduce ruido y cambia la escala de los logits; en train usa estadísticas del lote y en inferencia las acumuladas, y con 200 fotos esa diferencia es grande. Se separan dos objetivos: M1 (acierto) y M2 (calibración). Cuidado al elegir: M1 y M2 pesan igual en el ranking (media de posiciones).
    - Posibles pasos: BN + parar antes (menos épocas ~40, early stopping si el profesor lo permite) o BN con lr menor; calibrar con temperature scaling (preguntar al profesor, no está claro que entre en "lo visto").

## 5. Tabla de experimentos
Fase 1 (hold-out único 160/80, `registro/experimentos.csv`):
| nombre | config | val acc | top-3 | M1 | M2 |
|---|---|---|---|---|---|
| exp01_base | [512,256], dropout 0, wd 0 | 0.825 | 0.9625 | 0.866 | 0.514 |
| exp02_dropout05 | dropout 0.5 | 0.825 | 0.950 | 0.8625 | 0.496 |

Fase 2 (CV 6 folds × 3 semillas, `registro/experimentos_cv.csv`; media ± desv. de 18 entrenamientos; SGD mom 0.9, batch 32, 100 épocas; valores de Ignacio):
| nombre | capas | dropout | wd | lr | BN | train acc | val acc | M1 | M2 | tiempo |
|---|---|---|---|---|---|---|---|---|---|---|
| cv01_base | [512,256] | 0 | 0 | 0.01 | no | 1.000 | 0.867 ± 0.039 | 0.897 ± 0.031 | 0.466 ± 0.163 | 50 s |
| cv02_dropout05 | [512,256] | 0.5 | 0 | 0.01 | no | 0.999 | 0.817 ± 0.065 | 0.854 ± 0.052 | 0.946 ± 0.357 | 50 s |
| cv03_wd1e-3 | [512,256] | 0 | 1e-3 | 0.01 | no | 1.000 | 0.865 ± 0.048 | 0.896 ± 0.037 | 0.442 ± 0.141 | 59 s |
| cv04_wd1e-2 | [512,256] | 0 | 1e-2 | 0.01 | no | 1.000 | 0.876 ± 0.039 | 0.902 ± 0.031 | 0.456 ± 0.102 | 58 s |
| cv05_wd1e-1 | [512,256] | 0 | 1e-1 | 0.01 | no | 0.998 | 0.844 ± 0.053 | 0.876 ± 0.044 | 0.715 ± 0.110 | 58 s |
| cv06_cap256_128 | [256,128] | 0 | 1e-2 | 0.01 | no | 1.000 | 0.872 ± 0.035 | 0.898 ± 0.028 | 0.464 ± 0.095 | 30 s |
| cv07_cap128_64 | [128,64] | 0 | 1e-2 | 0.01 | no | 1.000 | 0.868 ± 0.042 | 0.897 ± 0.033 | 0.484 ± 0.103 | 16 s |
| cv08_lr0.001 | [256,128] | 0 | 1e-2 | 0.001 | no | 1.000 | 0.858 ± 0.046 | 0.888 ± 0.037 | 0.551 ± 0.086 | 30 s |
| cv09_lr0.03 | [256,128] | 0 | 1e-2 | 0.03 | no | 0.9986 | 0.874 ± 0.034 | 0.900 ± 0.026 | 0.474 ± 0.145 | 30 s |
| cv10_batchnorm | [256,128] | 0 | 1e-2 | 0.01 | sí | 1.000 | 0.888 ± 0.054 | 0.911 ± 0.043 | 0.765 ± 0.117 | 35 s |
(Todos ejecutados y commiteados por Ignacio. Los números de Claude y los de Ignacio difieren ligeramente por no determinismo entre máquinas; las conclusiones son las mismas.)

## 6. Plan / próximos pasos
- [x] Fase 1 (dropout, wd), capacidad, learning rate y batch norm (cv10) hechos.
- [ ] **Siguiente (a proponer a Ignacio, pidiendo su predicción):** separar el efecto de la BN: p. ej. BN con menos épocas o lr menor, o profundidad (1 o 3 capas) sin BN. Una cosa cada vez.
- [ ] Luego: nº de épocas, batch size, profundidad, activación (tanh/sigmoide), scheduler (MultiStepLR), residuales (preguntar si cuentan como "fully connected"), combinaciones.
- [ ] Preguntar al profesor: data augmentation, PCA, label smoothing, temperature scaling, early stopping, residuales.
- [ ] Codabench: compañero crea la cuenta, profesor aprueba → descargar kit, validar ONNX con `validar_onnx.py` (tipo de dato de entrada), envío de prueba en checkpoint (28/12 o 04/01).
- [ ] Modelo final: elegir mejor configuración (confirmar finalistas con otra partición de folds; ojo con M1 vs M2), entrenar con las 240 fotos, `torch.save`, exportar ONNX, validar, ZIP solo con modelo.onnx.
- [ ] Informe de 3 págs (tabla de experimentos + curvas de `registro/curvas/`).
- [ ] Al final: un único script reproducible y código limpio en GitHub.

---

## Nota 2: `estrategia_y_decision_atrevida.md` (creada 26/12/2026 11:49 UTC)

# Estrategia y decisión "atrevida" (26/12/2026, 12:55) – complemento de progreso_competicion_DL.md

Estado al parar: todo ejecutado y commiteado hasta cv10_batchnorm (M1 0.911 ± 0.043, M2 0.765 ± 0.117). Retomar mañana (27/12) o más tarde. El documento principal (`progreso_competicion_DL.md`) tiene el diario y la tabla; este añade la valoración del plan y la decisión nueva. Si hay contradicción, manda este (más reciente).

## 1. Valoración del plan (honesta)
Lo que está bien: validación cruzada 6×3 con folds fijos, un cambio cada vez, registro completo, preprocesado sin fuga, normalización/softmax dentro del modelo, ONNX ya probado de extremo a extremo, todo argumentado y reproducible. Es justo lo que pide el informe y lo que protege ante una sospecha del profesor.

Lo que hay que vigilar:
1. **Rendimientos decrecientes de los hiperparámetros.** En 10 experimentos todo cae en M1 ≈ 0.90 y M2 ≈ 0.45–0.48 (la batch norm movió M1 +0.013 pero rompió M2). Seguir barriendo lr/épocas/batch/profundidad probablemente dé ±0.01, es decir, ruido. El cuello de botella son los datos (6 fotos por persona, red que memoriza 200 fotos al 100 %), no la arquitectura.
2. **Si todos los grupos hacen "MLP + barrido de hiperparámetros", acabarán todos en una zona parecida.** Diferenciarse requiere atacar el problema de fondo: pocos datos y calibración.
3. **Maldición del ganador:** elegir el mejor de muchos con ruido ±0.03 sobreestima. Confirmar finalistas con otra partición de folds.
4. **M2 pesa tanto como M1** en el ranking (media de posiciones). Hasta ahora casi todo el trabajo ha ido a la precisión; la calibración (M2) es palanca barata y apenas explotada.
5. Tiempo: quedan ~3 semanas (final 16/01/2027). Hay margen, pero no para 100 experimentos; reservar la última semana para modelo final, validación ONNX, script único e informe.

Veredicto: el plan es sólido y debería dar un resultado correcto (M1 ≈ 0.90, M2 ≈ 0.45), un informe bueno y un proceso defendible. Para estar por encima de la media hace falta la decisión de abajo.

## 2. Decisión atrevida (acordada en esta sesión, pendiente de confirmar con el profesor)
Dos ideas, ninguna descabellada, ambas dentro de "solo MLP":

**A. Data augmentation en entrenamiento (la palanca principal).**
- Qué: en cada época, a cada foto de entrenamiento aplicar transformaciones aleatorias suaves (desplazamientos de unos píxeles, pequeñas rotaciones/escala, volteo horizontal si procede, algo de ruido/brillo/contraste) antes de aplanarla. El modelo sigue siendo un MLP puro; la augmentation solo toca los datos de entrenamiento y NO va en el ONNX.
- Por qué: las fotos del dataset ya tienen transformaciones aleatorias (el test también), así que reproducirlas en train es coherente; un MLP no tiene invarianza traslacional y con 6 fotos por clase es donde más gana. Ataca el sobreajuste de verdad (train 100 % / val 90 %), cosa que dropout/L2/capacidad no han conseguido.
- Riesgo: la augmentation mal calibrada (volteos si las caras no son simétricas respecto a la identidad, rotaciones grandes) puede perjudicar. Se prueba en CV, una transformación cada vez, con el mismo protocolo.
- Regla: la augmentation se aplica solo a los folds de entrenamiento, nunca a validación.
- **Preguntar al profesor si está permitida** (no aparece prohibida; sí está en la lista de dudas).

**B. Calibración explícita para M2 (la palanca barata).**
- Qué: temperature scaling: dividir los logits por una temperatura T (un solo número) dentro del modelo antes del softmax. T se ajusta con las predicciones fuera de muestra de la CV (no con train, que está sobreajustado), minimizando la NLL. Opcional: label smoothing durante el entrenamiento.
- Por qué: M2 = NLL castiga la sobreconfianza (visto en dropout 0.5 y batch norm). Calibrar suele bajar la NLL sin tocar la precisión (no cambia el argmax → M1 igual). Es 1 parámetro, fácil de explicar, y va en el ONNX como un `div` antes del softmax.
- Riesgo: bajo. Cuidar que T se ajuste con datos que el modelo no ha visto (fuera de muestra), si no sale T ≈ 1 o engañoso.
- **Preguntar al profesor** si temperature scaling / label smoothing se consideran "visto en clase".

Combinación posible y diferenciadora: batch norm (que subió M1 a 0.911 pero descalibró M2) + temperature scaling para recuperar M2. Hipótesis a probar: BN da más acierto, T arregla la NLL.

## 3. Orden propuesto para retomar (de menos a más riesgo)
1. Preguntar al profesor: data augmentation, temperature scaling, label smoothing, early stopping, residuales. (Ignacio dijo que lo haría; el resultado condiciona el plan.)
2. Sin esperar respuesta, preparar el código de T: ajustar T sobre predicciones out-of-fold en la CV existente y ver cuánto baja M2 en cv06 y cv10 (es solo evaluar, no entrenar más).
3. Si augmentation está permitida: implementar una transformación cada vez (desplazamiento → +ruido/brillo → volteo → rotación pequeña) sobre la base [256,128], wd 0.01, lr 0.01; comparar con cv06 en CV.
4. Si no está permitida: plan B con lo visto en clase (profundidad, activación, MultiStepLR, épocas, BN con menos épocas) + calibración.
5. Confirmar finalistas con otra partición de folds; elegir con M1 y M2 a la vez.
6. Modelo final con las 240 fotos, ONNX, validar, ZIP; informe y script único.

## 4. Puntos de memoria para el informe
- Argumento: el hold-out único engañaba (dropout), de ahí la CV; M2 detecta sobreconfianza que la accuracy oculta (dropout 0.5, BN).
- La meseta M1 ≈ 0.90 con todos los hiperparámetros motivó atacar datos (augmentation) y calibración (T).
- Todo experimento, aunque falle, queda registrado en `registro/` (el profesor lo valora).

---

## Nota 3: `temario_y_reglas.md` (creada 27/12/2026 09:13 UTC)

# Temario (Master in Data Science > Deep Learning) y qué se puede usar – 27/12/2026

Fuente: https://jmaronas.github.io/Deep-Learning-and-Machine-Learning/course_material.html (solo el apartado Master in Data Science > Deep Learning; lo leído por Claude el 27/12, resumen de la página).

**Review Material:** Optimización (puntos críticos; descenso de gradiente/ascenso), Modelos lineales (regresión lineal, clasificación binaria) y sus assessments.
**Course Material:**
- Teoría: Gradient Descent with Momentum; Stochastic Gradient Descent; Multiclass Classification.
- Assessments: Automatic Differentiation; Delving deeper into PyTorch; Fully Connected Neural Networks; Convolutional Neural Networks (esta última, prohibida en la competición).

Observación: los títulos de la página no nombran data augmentation, calibración, label smoothing, temperature scaling, early stopping, scheduler ni residuales; dropout, batch norm, L2, MultiStepLR, etc. estarían dentro del assessment "Fully Connected Neural Networks" (a verificar abriendo el material). La lectura de Claude es de un resumen, no del contenido completo.

**Regla de trabajo acordada con Ignacio (27/12):** solo se usa lo que el enunciado permite y lo del temario; nunca nada de lo prohibido (CNN, transformers, LSTM, preentrenados, ensembles). Ignacio indica que, según las instrucciones, **data augmentation sí se puede utilizar**. Queda como duda a confirmar con el profesor (de forma barata, por escrito): temperature scaling, label smoothing, early stopping, residuales, PCA. Hasta que se confirmen, la prioridad es data augmentation (permitida según Ignacio) y, de lo demás, solo lo que esté claramente en el temario.

---

## Nota 4: `experimentos_augmentation.md` (creada 27/12/2026 09:23 UTC, última actualización 09:55 UTC)

# Fase 4: data augmentation y reajuste (desde 27/12/2026) – continuación de progreso_competicion_DL.md
(La tabla de cv01–cv10 y las decisiones 1–11 están en progreso_competicion_DL.md. Aquí se añade lo nuevo; si hay conflicto manda este.)

## Contexto
Ignacio confirma (27/12) que según las instrucciones data augmentation SÍ se puede usar. Temario leído: ver temario_y_reglas.md. Estrategia: estrategia_y_decision_atrevida.md.

## Implementación (experimento_cv.py)
- CONFIG: `aug_shift` (N píxeles; 0 = sin), `aug_ruido` (σ del ruido gaussiano; 0 = sin), `aug_volteo` (probabilidad de espejo; 0 = nunca), `aug_rot` (grados máximos; 0 = sin), `batchnorm` (True/False). Funciones `rotar()`, `desplazar()`, `aumentar()` (orden: volteo → rotación → desplazamiento → ruido). Huecos con el borde repetido, imagen 80 alto × 70 ancho. Solo en entrenamiento (también en el modelo final de 240 fotos); no se aplica a validación ni va en el ONNX.
- CSV: columnas `aug_shift`, `aug_ruido`, `aug_volteo`, `aug_rot`, `batchnorm` (filas antiguas = 0/False). Migración automática de columnas nuevas.
- Verificado visualmente. Reproducible entre máquinas.

## Resultados (base cv06: capas [256,128], lr 0.01, sin BN, dropout 0, wd 0.01 salvo indicado; resultados de Ignacio)
| nombre | cambio respecto a la base | train acc | val acc | top-3 | M1 | M2 | val loss mín. (época) | val loss final | tiempo |
|---|---|---|---|---|---|---|---|---|---|
| cv06 | sin augmentation | 1.000 | 0.872 ± 0.035 | ~0.96 | 0.898 ± 0.028 | 0.464 ± 0.095 | 0.462 (84) | 0.464 | 30 s |
| cv10 | BN, sin augmentation | 1.000 | 0.888 ± 0.054 | 0.9653 | 0.911 ± 0.043 | 0.765 ± 0.117 | 0.680 (36) | 0.764 | 35 s |
| cv11 | shift ±3 | 1.000 | 0.910 ± 0.037 | 0.9625 | 0.926 ± 0.030 | 0.360 ± 0.122 | 0.345 (78) | 0.360 | 35 s |
| **cv12** | **shift ±5** | 1.000 | 0.924 ± 0.037 | 0.9639 | 0.936 ± 0.033 | **0.360 ± 0.145** | 0.359 (97) | 0.362 | 36 s |
| cv13 | shift ±8 | 0.992 | 0.889 ± 0.041 | 0.9611 | 0.911 ± 0.032 | 0.460 ± 0.148 | 0.454 (89) | 0.473 | 35 s |
| cv14 | ±5, 200 épocas | 1.000 | 0.917 ± 0.038 | 0.9694 | 0.933 ± 0.032 | 0.352 ± 0.132 | 0.342 (117) | 0.353 | 70 s |
| cv15 | ±5 + ruido σ=10 | 1.000 | 0.904 ± 0.046 | 0.9639 | 0.922 ± 0.039 | 0.381 ± 0.135 | 0.363 (97) | 0.382 | 57 s |
| cv16 | ±5 + volteo p=0.5 | 0.995 | 0.890 ± 0.056 | 0.9736 | 0.915 ± 0.043 | 0.403 ± 0.177 | 0.382 (85) | 0.403 | 36 s |
| cv17 | ±5 + rotación ±5° | 0.999 | 0.922 ± 0.046 | 0.9639 | 0.935 ± 0.038 | 0.382 ± 0.159 | 0.367 (97) | 0.384 | 55 s |
| cv18 | ±5, wd 0.03 | 0.998 | 0.893 ± 0.042 | 0.9569 | 0.912 ± 0.038 | 0.443 ± 0.123 | 0.407 (90) | 0.444 | 36 s |
| cv19 | ±5, wd 0.003 | 1.000 | 0.910 ± 0.048 | 0.9639 | 0.926 ± 0.038 | 0.423 ± 0.224 | 0.409 (97) | 0.455 | 36 s |
| cv20 | ±5, dropout 0.1 | 0.998 | 0.913 ± 0.046 | 0.9625 | 0.928 ± 0.037 | 0.403 ± 0.165 | 0.379 (91) | 0.410 | 37 s |
| cv21 | ±5, capas [256,128,64] | 1.000 | 0.904 ± 0.054 | 0.9639 | 0.922 ± 0.044 | 0.424 ± 0.200 | 0.429 (99) | 0.429 | 36 s |
| cv22 | ±5, capas [256] | 0.999 | 0.910 ± 0.043 | 0.9653 | 0.926 ± 0.035 | 0.367 ± 0.131 | 0.353 (92) | 0.372 | 34 s |
| **cv23** | **±5 + batch norm** | 1.000 | **0.939 ± 0.036** | **0.9736** | **0.949 ± 0.030** | 0.372 ± 0.100 | 0.346 (81) | 0.372 | 40 s |
| cv24 | BN + ±8 | 1.000 | 0.921 ± 0.030 | 0.9681 | 0.935 ± 0.027 | 0.431 ± 0.092 | 0.416 (86) | 0.431 | 40 s |
| cv25 | BN + ±5, lr 0.03 | 0.997 | 0.924 ± 0.038 | 0.9708 | 0.938 ± 0.038 | 0.451 ± 0.109 | 0.417 (87) | 0.451 | 40 s |

Interpretación:
- cv11: primera mejora que sale de la meseta (M1 ≈ 0.90, M2 ≈ 0.46). El desplazamiento enseña invariancia a traslaciones que un MLP no tiene.
- cv12 (±5): mejor hasta entonces. cv13 (±8) empeora: curva en U 0 → 3 → 5 → 8; óptimo ≈ ±5.
- cv14 (200 épocas): sin diferencia real; 100 épocas bastan.
- cv15 (ruido), cv16 (volteo), cv17 (rotación): ninguno mejora el desplazamiento solo. Lección: solo ayuda lo que imita la variación real.
- Weight decay con augmentation (cv18, cv12, cv19): curva en U, mínimo en 0.01. Dropout 0.1 (cv20) no ayuda. 3 capas (cv21) peor; 1 capa (cv22) equivalente: la profundidad no importa con 240 fotos.
- **cv23 (BN + ±5): mejor modelo.** M1 0.949 ± 0.030 (+1.3 pts sobre cv12), val acc 0.939, top-3 0.9736, M2 0.372 (≈ cv12; muy lejos de cv10: 0.765). Sin augmentation la BN rompía M2 por sobreconfianza; con augmentation la val loss toca fondo en 0.346 y apenas sube. Las dos técnicas son complementarias: la BN ayuda a acertar, el augmentation a calibrar.
- cv24 (BN + ±8): peor (M1 0.935, M2 0.431). Con BN sí llega a train acc 1.000 (sin BN no), pero valida peor: fotos demasiado desplazadas se alejan del test. Óptimo ±5 con y sin BN.
- cv25 (BN + lr 0.03): **peor** (M1 0.938, M2 0.451, train loss final 0.103 vs 0.061, train acc 0.997). Con pasos 3× mayores el entrenamiento es más ruidoso y no llega a ajustar igual de bien; la val loss no baja de 0.417. Sin BN (cv09) lr 0.03 era neutro; con BN y augmentation, empeora. lr 0.01 confirmado.
- Patrón de los últimos 8 experimentos (cv18–cv25): cada hiperparámetro movido alrededor de la base (wd, dropout, capas, desplazamiento con BN, lr con BN) empeora o no mejora; **cv23 es un óptimo local sólido**. Más barridos tienen rendimientos decrecientes y aumentan el riesgo de la maldición del ganador.
- Cautela: folds y semillas iguales en todos (comparación emparejada); confirmar finalistas con otra partición de folds.

## Decisiones
- **Base actual: cv23** = [256,128], batch norm, wd 0.01, lr 0.01, dropout 0, aug_shift 5, 100 épocas (M1 0.949, M2 0.372). cv12 (sin BN) alternativa (M1 0.936, M2 0.360).
- Se cierra el barrido de hiperparámetros salvo quizá lr menor (0.003 con BN), batch size y anchura.

## Plan inmediato
1. **Confirmación con otra partición de folds** (otra random_state de StratifiedKFold, p. ej. 1) de los finalistas: cv23, cv12, y como control cv06. Si cv23 sigue ganando, queda validado frente a la maldición del ganador. Requiere un parámetro `folds_semilla` en CONFIG (y registrarlo en el CSV).
2. Opcionales: batch size 16/64, anchura [512,256], lr 0.003 con BN.
3. Temperature scaling solo si el profesor lo confirma (para M2).
4. Modelo final: cv23 (o el ganador de la confirmación), entrenado con las 240 fotos, `torch.save`, ONNX, validar_onnx, ZIP solo con modelo.onnx.
5. Informe (3 págs) y script único reproducible; Codabench (checkpoints 28/12 y 04/01).

---

## Nota 5: `confirmacion_folds1.md` (creada 27/12/2026 09:57 UTC, última actualización 10:01 UTC)

# Fase 5: confirmación con otra partición de folds (27/12/2026) – continuación de experimentos_augmentation.md
(Objetivo: comprobar que la ventaja de cv23 no es un efecto de la partición concreta de folds ni de la "maldición del ganador" tras ~25 experimentos. Si hay conflicto con otros documentos, manda este.)

## Cambio de código
- CONFIG nuevo `folds_semilla` (0 = partición de cv01–cv25, `random_state=0`; 1 = partición distinta; comprobado que no coinciden). Columna `folds_semilla` en el CSV (filas antiguas = 0). El resto del procedimiento es idéntico: 6 folds × 3 semillas de entrenamiento.

## Experimentos (partición 1) y resultados (Ignacio)
| config | partición 0 (M1 / M2) | partición 1 (M1 / M2) | val acc p1 | top-3 p1 |
|---|---|---|---|---|
| BN + ±5 (cv23 / cv26) | 0.949 ± 0.030 / 0.372 ± 0.100 | **0.950 ± 0.026 / 0.376 ± 0.092** | 0.9375 | 0.9792 |
| ±5, sin BN (cv12 / cv27) | 0.936 ± 0.033 / 0.360 ± 0.145 | 0.926 ± 0.030 / 0.360 ± 0.131 | 0.907 | 0.9708 |
| sin aug, sin BN (cv06 / cv28) | 0.898 ± 0.028 / 0.464 ± 0.095 | 0.903 ± 0.024 / 0.469 ± 0.074 | 0.881 | 0.9556 |

Interpretación:
- **El orden se confirma en la partición nueva:** M1: cv26 (0.950) > cv27 (0.926) > cv28 (0.903); M2: cv27 (0.360) ≈ cv26 (0.376) ≪ cv28 (0.469).
- **El augmentation es la mejora grande:** +2.3 pts de M1 y −0.11 de M2 (cv28→cv27), consistente con la partición 0 (+3.8 pts de M1, −0.10 de M2).
- **La batch norm añade +2.4 pts de M1 sobre cv12 en la partición 1** (+1.3 en la 0), con M2 equivalente (0.376 vs 0.360, dentro del ruido): complementaria al augmentation.
- **cv23 es muy estable** entre particiones (M1 0.949 → 0.950; M2 0.372 → 0.376); cv06 también (0.898 → 0.903); cv12 algo más sensible (0.936 → 0.926). Los números del control cv06 se reproducen casi exactos, lo que valida el procedimiento.
- No hay señal de la maldición del ganador: la configuración elegida con la partición 0 rinde igual con la 1.

## Decisión
**Modelo final: cv23** = MLP [256,128], batch norm tras cada capa oculta, ReLU, sin dropout, wd 0.01, lr 0.01, SGD momentum 0.9, batch 32, 100 épocas, data augmentation por desplazamiento aleatorio ±5 px (sin ruido, volteo ni rotación), normalización y softmax dentro del modelo, EPS 1e-6. Rendimiento esperado (CV, 240 fotos): M1 ≈ 0.95, M2 ≈ 0.37 (acc ≈ 0.94, top-3 ≈ 0.975).

## Siguiente
1. Exportar `modelos/cv23_aug5_batchnorm.pt` (ya entrenado con las 240 fotos, semilla 0) a ONNX con `exportar_onnx.py` y validar (formato, probabilidades, ZIP con solo modelo.onnx). Probar también con `validar_onnx.py` cuando llegue el kit (Codabench).
2. Opcional (si queda tiempo): batch size, anchura, lr 0.003; temperature scaling solo si el profesor lo confirma.
3. Codabench: cuenta del grupo (compañero) y aprobación del profesor; checkpoints 28/12 y 04/01 (9:00–21:00).
4. Informe (3 págs) y script único reproducible (pasos 1–4 + CV + modelo final + ONNX), con semillas fijas; subir a GitHub.
5. Entrega final: sábado 16/01/2027, 8:00–20:00 (un solo intento); informe en Canvas hasta las 20:00.

---

## Nota 6: `fase6_scheduler_y_mas.md` (creada 27/12/2026 10:06 UTC, última actualización 10:21 UTC)

# Fase 6: scheduler y nuevas ideas (27/12/2026) – continuación de confirmacion_folds1.md
(Si hay conflicto con otros documentos, manda este.)

## Cambios de código
- `lr_hitos` / `lr_gamma` (scheduler MultiStepLR, en el temario; `sched.step()` al final de cada época). Columnas en el CSV.
- `norm_foto` (True/False) en CONFIG, `modelo.py` y `exportar_onnx.py`: normalización por foto dentro del modelo. Columna `norm_foto` en el CSV. Desactivado por defecto.

## Resultados (Ignacio)
| nombre | cambio | partición | train acc | val acc | top-3 | M1 | M2 | val loss mín. (época) | val loss final | tiempo |
|---|---|---|---|---|---|---|---|---|---|---|
| cv23 | base (lr 0.01 constante, batch 32) | 0 | 1.000 | 0.939 ± 0.036 | 0.9736 | 0.949 ± 0.030 | 0.372 ± 0.100 | 0.346 (81) | 0.372 | 40 s |
| cv29 | MultiStepLR: ×0.1 en épocas 70 y 90 | 0 | 1.000 | 0.935 ± 0.038 | 0.9792 | 0.948 ± 0.032 | 0.303 ± 0.091 | 0.301 (94) | 0.302 | 41 s |
| cv31 | cv29 + normalización por foto | 0 | 1.000 | 0.928 ± 0.033 | 0.9764 | 0.942 ± 0.028 | 0.347 ± 0.109 | 0.346 (94) | 0.347 | 49 s |
| cv32 | cv29 con 150 épocas, hitos 105 y 135 | 0 | 1.000 | 0.940 ± 0.030 | 0.9778 | 0.9515 ± 0.025 | 0.306 ± 0.084 | 0.303 (136) | 0.306 | 60 s |
| **cv33** | cv29 con batch size 16 | 0 | 1.000 | 0.9486 ± 0.035 | 0.9847 | **0.9594 ± 0.028** | **0.286 ± 0.085** | 0.282 (95) | 0.286 | 64 s |
| cv34 | cv29 con batch size 8 | 0 | 1.000 | 0.9458 ± 0.039 | 0.9792 | 0.9558 ± 0.033 | 0.290 ± 0.093 | 0.285 (95) | 0.290 | 111 s |
| cv26 | = cv23 | 1 | 0.999 | 0.9375 ± 0.033 | 0.9792 | 0.950 ± 0.026 | 0.376 ± 0.092 | 0.364 (84) | 0.376 | 40 s |
| cv30 | = cv29 | 1 | 1.000 | 0.9417 ± 0.028 | 0.9833 | 0.954 ± 0.021 | 0.310 ± 0.077 | 0.307 (98) | 0.310 | 41 s |
| **cv35** | = cv33 | 1 | 1.000 | 0.9444 ± 0.026 | 0.9833 | **0.956 ± 0.021** | **0.283 ± 0.081** | 0.281 (98) | 0.283 | 64 s |

Interpretación:
- **Scheduler (cv29/cv30), confirmado en dos particiones:** M2 −18/−19 %, M1 igual o algo mejor.
- **Normalización por foto (cv31): peor.** Descartada.
- **150 épocas con scheduler (cv32): sin diferencia real.** 100 bastan.
- **Batch 16 (cv33), confirmado en la partición 1 (cv35):** M2 baja de nuevo (0.376/0.310 → 0.283 en la partición 1; 0.303 → 0.286 en la 0, −6 a −9 %), M1 sube poco pero en las dos (0.948 → 0.959 en la 0; 0.954 → 0.956 en la 1), con desviaciones pequeñas (M1 ±0.021, M2 ±0.081 en la 1). La mejora de M2 es reproducible; la de M1 es pequeña (≈ +0.2 a +1.1 pts), dentro del ruido.
- **Batch 8 (cv34): igual que 16** y casi el doble de lento: meseta; se queda 16.

## Decisión
**MODELO FINAL: cv33** = MLP [256,128], batch norm tras cada capa oculta, ReLU, sin dropout, weight decay 0.01, SGD momentum 0.9, lr 0.01 con MultiStepLR (×0.1 en las épocas 70 y 90), **batch 16**, 100 épocas, augmentation por desplazamiento aleatorio ±5 px (solo en train), normalización global y softmax dentro del modelo (EPS 1e-6). Rendimiento esperado (CV, 2 particiones): **M1 ≈ 0.956–0.959, M2 ≈ 0.283–0.286**, acc ≈ 0.945–0.949, top-3 ≈ 0.983–0.985.
Archivo de pesos: `modelos/cv33_batch16.pt` (entrenado con las 240 fotos, semilla 0; no está en git por .gitignore → guardar copia aparte).

## Historia de mejora (para el informe)
base cv06 (M1 0.898, M2 0.464) → desplazamiento ±5 (cv12: 0.936, 0.360) → + batch norm (cv23: 0.949, 0.372) → + MultiStepLR (cv29: 0.948, 0.303) → + batch 16 (cv33: 0.959, 0.286). Descartados con evidencia: dropout, wd distinto de 0.01, más capas, ruido, volteo, rotación, normalización por foto, más épocas, lr 0.03, batch 8.

## Plan
1. **Exportar cv33 a ONNX y validar** (ya) → `entrega/modelo.zip`; subir a Codabench en el checkpoint si hay cuenta (28/12 o 04/01).
2. Opcionales (rendimientos decrecientes): escala/zoom, anchura, hitos/gamma del scheduler; temperature scaling / label smoothing solo si el profesor los confirma.
3. Informe (3 págs), script único reproducible, subida a GitHub; entrega final 16/01/2027.

---

## Nota 7: `fase7_opcionales.md` (creada 27/12/2026 10:26 UTC, última actualización 10:29 UTC)

# Fase 7: experimentos opcionales sobre el modelo final cv33 (27/12/2026)
(Continúa fase6_scheduler_y_mas.md. Modelo final vigente: cv33. Si hay conflicto, manda este.)

## Cambio de código
- `aug_zoom` en CONFIG (0 = sin zoom; 0.1 = escala aleatoria entre ×0.9 y ×1.1 alrededor del centro, bordes repetidos). Función `zoom()` en `experimento_cv.py`; orden de las transformaciones: volteo → rotación → zoom → desplazamiento → ruido. Columna `aug_zoom` en el CSV.

| nombre | cambio respecto a cv33 | partición | train acc | val acc | top-3 | M1 | M2 | val loss mín. (época) | val loss final | tiempo |
|---|---|---|---|---|---|---|---|---|---|---|
| cv33 | (base final) | 0 | 1.000 | 0.9486 ± 0.035 | 0.9847 | 0.9594 ± 0.028 | 0.286 ± 0.085 | 0.282 (95) | 0.286 | 64 s |
| cv36 | capas [512,256] en vez de [256,128] | 0 | 1.000 | 0.9458 ± 0.035 | 0.9806 | 0.9562 ± 0.029 | 0.279 ± 0.079 | 0.278 (98) | 0.279 | 116 s |
| cv37 | + zoom ±10 % | 0 | 1.000 | 0.9431 ± 0.034 | 0.9764 | 0.9531 ± 0.029 | 0.276 ± 0.098 | 0.276 (99) | 0.276 | 85 s |

Interpretación:
- **cv36 (más ancha): sin diferencia real** (M1 0.9562, M2 0.279) y casi el doble de lento. La anchura no es el factor limitante, ni siquiera con augmentation y batch norm. Se mantiene [256,128] por parsimonia.
- **cv37 (zoom ±10 %): sin diferencia real** (M1 0.9531 vs 0.9594, M2 0.276 vs 0.286: una sube y la otra baja, ambas dentro del ruido); aprende algo más despacio (val loss ép. 10: 0.738 vs 0.650) y es más lento (85 s). Coherente con lo visto: de todas las transformaciones geométricas, solo el desplazamiento aporta; rotación, zoom y volteo no. Descartado: no se justifica la complejidad extra.
- **Conclusión de la fase:** el modelo está en un óptimo en todas las direcciones razonables probadas (arquitectura, regularización, optimización, augmentation). Los últimos 4 experimentos (cv34 batch 8, cv36 ancho, cv37 zoom, cv32 épocas) no mejoran a cv33 más allá del ruido → rendimientos decrecientes; se cierra la fase experimental salvo respuesta del profesor sobre temperature scaling / label smoothing.

## Siguiente
- Entrega: ONNX de cv33 ya exportado y validado en `entrega/`; Codabench (cuenta + aprobación; checkpoints 28/12 y 04/01); copia de seguridad de `modelos/cv33_batch16.pt`.
- Script único reproducible (datos → preparación → CV de los experimentos clave → entrenamiento del modelo final → ONNX → validación), con semillas fijas; informe de 3 páginas con la tabla de experimentos y las curvas; subir todo a GitHub.

---

## Nota 8: `fase8_script_unico_y_limpieza.md` (creada 27/12/2026 10:57 UTC)

# Fase 8 – Script único reproducible y limpieza del repo (27/12/2026)

## Decisión
Se paran los experimentos (cv01–cv37). Modelo final = **cv33** (MLP [256,128], BatchNorm, ReLU, wd 0,01, SGD mom. 0,9, lr 0,01 con MultiStepLR ×0,1 en épocas 70 y 90, batch 16, 100 épocas, augmentation por desplazamiento ±5 px). CV: M1 ≈ 0,959 ± 0,028, M2 ≈ 0,286 (confirmado con otra partición: 0,956 / 0,283).

## Script único: `reproducir_todo.py` (raíz del repo)
Fusiona modelo.py + experimento.py + experimento_cv.py + exportar_onnx.py + ver_dataset.py. Semillas fijas.
- `python3 reproducir_todo.py` (todo, ~40 min) · `--rapido` (~8 min) · `--solo-final` (~15 s, sin M1/M2 porque entrena con las 240 fotos) · `--experimentos <nombres>`.
- Salidas: `resultados/` (tabla_experimentos.csv, logs/, curvas/, figuras/), `modelos/modelo_final.pt`, `entrega/modelo.onnx` y `entrega/modelo.zip` (solo modelo.onnx), validación con onnxruntime.
- Lista `EXPERIMENTOS` con los 39 experimentos (exp01–02 hold-out 160/80; cv01–cv37). Para añadir uno: nueva línea con `dict(_cv33, cambio=...)`.
- Pruebas en la nube: exp01 y cv33 reproducen el registro con diferencias ≤0,003 (cv33: M1 0,9604, M2 0,2831 vs 0,9594/0,286 en el Mac; variación entre máquinas). `--solo-final` dos veces → ONNX idéntico byte a byte. ONNX válido (n×40, prob. en (0,1], filas suman 1).
- Aviso: `--experimentos` sobrescribe `tabla_experimentos.csv` con solo esos experimentos.

## Limpieza
Borrados (recuperables en git): paso1_preparar_datos.py, paso2_primer_mlp.py, paso2_curvas.png, experimento.py, experimento_cv.py, modelo.py, exportar_onnx.py, ver_dataset.py, dataset_completo.png, __pycache__, .DS_Store. Conservado: X_train.npz, Y_train.npz, registro/ (historial original), .gitignore, modelos/ y entrega/ (ignorados por git). Añadido: README.md. Commit sugerido: "Script unico reproducible, README y limpieza del repo".

## Pendiente / ideas
- Checkpoint lun 28/12 (9:00–21:00, 1 envío): subir `entrega/modelo.zip` (cv33) a Codabench; antes validar con `validar_onnx.py` del kit. Requiere cuenta de grupo creada y aprobada por el profesor.
- Copia aparte de `modelos/cv33_batch16.pt` (no está en git).
- Preguntar al profesor: temperature scaling, label smoothing, early stopping, PCA, residuales (la mejora posible está sobre todo en M2).
- Comprobar en el material de "Fully Connected Neural Networks" que dropout, batch norm, weight decay y scheduler aparecen (la lectura del temario fue solo de títulos).
- Idea opcional: reevaluar cv33 vs cv36 con 5 semillas. Los folds (6) y semillas son protocolo de medida, no modelo; épocas 150/200 ya probadas sin mejora.
- Informe (≤3 págs, Canvas) y entrega final sáb 16/01/2027 8:00–20:00.
