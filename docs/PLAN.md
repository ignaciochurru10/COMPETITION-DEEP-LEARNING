# Plan de trabajo

**Fechas:** test el vie 15/01/2027 8:00 → entrega 20:00 (predicciones `.npz` + informe PDF ≤ 3 págs).

## Reglas (resumen del enunciado)
- Solo MLPs (fully connected). **Prohibido:** CNN, transformers, LSTM, modelos preentrenados. Incumplir = último puesto.
- Solo técnicas vistas en Deep Learning (máster) y Machine Learning. Si dudas de una (augmentation, PCA, temperature scaling…) → preguntar al profesor.
- Fichero `predictions_group_<n>.npz`, clave `Y`, matriz `n_test × 40`, filas suman 1, **ningún 0 exacto** (`src/check_submission.py`).
- Debe existir un script único y reproducible (semillas fijas) que regenere tablas, gráficas, modelo final y predicciones.
- Métricas: M1 = 0.7·acc + 0.3·top3 (↑) y M2 = NLL (↓). Referencia NLL "sin información": ln 40 = 3.69.

## Contenido del curso (índice del curso, DL del máster)
SGD/momentum, regresión y clasificación (binaria/multiclase), autodiff, PyTorch, MLPs (ReLU/tanh/sigmoid, dropout, batchnorm, residuales, LR scheduler),
L2, normalización, validación cruzada (ML). **Por confirmar:** weight decay, early stopping, data augmentation, calibración, PCA.

## Experimentos (uno cada vez; anotar en `results/experiments.csv`, se rellena solo con `train_cv.py`)
1. Línea base: MLP pequeño sin regularizar → curvas que muestren el sobreajuste.
2. Tamaño/profundidad (1–3 capas ocultas; 128–1024 neuronas).
3. Regularización: dropout, weight decay (L2), batch norm, residuales.
4. Optimización: lr, momentum, batch size, scheduler (MultiStepLR), nº de épocas.
5. Activaciones (ReLU vs tanh).
6. (Si está permitido) data augmentation, calibración, label smoothing.
7. Ensemble de semillas (mejora M1 y sobre todo NLL).
8. Modelo final: entrenar con las 240 imágenes y n épocas fijas → `src/final.py`.

## Esquema del informe (3 páginas, tablas y gráficas > texto)
1. Exploración y preprocesado (balance 6 img/clase, transformaciones observadas, normalización).
2. Splits: CV estratificada (por qué: solo 6 img/clase).
3. Tabla de configuraciones probadas + curvas de aprendizaje + interpretación de cada cambio.
4. Modelo final y su rendimiento en validación (M1, acc, top-3, NLL, media±std entre folds).

## Checklist antes del 15/01
- [ ] Modelos guardados con `torch.save` y `final.py predict` probado con un test simulado
- [ ] `check_submission.py` pasa
- [ ] Script único reproducible + semillas
- [ ] Informe con cifras coherentes con las gráficas
