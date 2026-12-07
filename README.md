# Competición Deep Learning – clasificación de caras con MLP

40 personas, 240 imágenes de entrenamiento (6 por clase), 70×80 px en escala de grises (vectores de 5600). Solo MLPs.
Plan y reglas: [`docs/PLAN.md`](docs/PLAN.md).

## Puesta en marcha
```bash
pip install -r requirements.txt
# copia X_train.npz e Y_train.npz a data/ (no se suben a git)
python src/explore.py                                   # figuras en results/
python src/train_cv.py --name base --hidden 512 256     # CV 3 folds + curvas + fila en results/experiments.csv
python src/train_cv.py --name drop --hidden 512 256 --dropout 0.5 --wd 1e-3
```

## Estructura
| Fichero | Qué hace |
|---|---|
| `src/common.py` | carga, normalización (solo con train), métricas M1/M2, guardado y validación del `.npz` |
| `src/models.py` | MLP configurable (capas, dropout, batchnorm, activación) |
| `src/train_cv.py` | validación cruzada estratificada y registro de experimentos |
| `src/final.py` | entrena el ensemble final con las 240 imágenes y genera las predicciones |
| `src/check_submission.py` | valida el formato de entrega |
| `src/explore.py` | exploración de datos |

## Entrega
```bash
python src/final.py train --hidden 512 256 --dropout 0.5 --wd 1e-3 --epochs 100 --n-models 5
python src/final.py predict --test data/X_test.npz --group <n>
python src/check_submission.py predictions_group_<n>.npz
```
> Los hiperparámetros de arriba son solo un ejemplo: sustituidlos por los que salgan de la validación cruzada.
