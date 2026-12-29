# Competición Deep Learning (CUNEF): clasificación de caras con MLP

Clasificación de 40 personas (240 fotos de 80x70 píxeles) usando solo MLPs totalmente conectados.

## Cómo reproducir todo

Requisitos: `torch`, `numpy`, `scikit-learn`, `matplotlib`, `onnx`, `onnxruntime`, `onnxscript`.

```
python3 reproducir_todo.py                # todo: ~40 min (sin GPU)
python3 reproducir_todo.py --rapido       # experimentos clave + modelo final: ~8 min
python3 reproducir_todo.py --solo-final   # solo modelo final + ONNX: ~15 s
```

El script único (semillas fijas) hace:
1. Figuras de los datos y ejemplos de data augmentation.
2. Los 39 experimentos (exp01-02 con reparto 160/80; cv01-cv37 con validación cruzada de 6 folds x 3 semillas): tabla en `resultados/tabla_experimentos.csv`, logs por época en `resultados/logs/`, curvas en `resultados/curvas/`, resumen en `resultados/figuras/`.
3. Entrena el modelo final (cv33) con las 240 fotos y guarda los pesos en `modelos/modelo_final.pt`.
4. Exporta `entrega/modelo.onnx` y `entrega/modelo.zip` (solo `modelo.onnx`) y lo valida con onnxruntime.

## Modelo final (cv33)
MLP [256,128] con BatchNorm y ReLU, sin dropout; SGD con momentum 0,9, lr 0,01 (x0,1 en las épocas 70 y 90), weight decay 0,01, batch 16, 100 épocas; data augmentation por desplazamiento aleatorio de ±5 px (solo al entrenar). Normalización y softmax dentro del modelo.
Validación cruzada: M1 ≈ 0,959 ± 0,028, M2 ≈ 0,286 (confirmado con otra partición: 0,956 / 0,283).

## Estructura
- `X_train.npz`, `Y_train.npz`: datos.
- `reproducir_todo.py`: script único.
- `registro/`: historial original de los entrenamientos (tablas, logs, curvas) hecho durante el trabajo.
- `resultados/`, `modelos/`, `entrega/`: se generan al ejecutar el script.

Con otro ordenador o versión de PyTorch, los números pueden variar en las últimas cifras (<0,005).
