# Paquete de auditoría — grupo 5 (inglés) — cuenta de Codabench `cunef_2627_mcd_rna_en_5`

Contenido de este ZIP (29/12/2026):

| ruta | qué es |
|---|---|
| `borrador_memoria.pdf` | Borrador de la memoria: todos los experimentos (fecha, configuración, M1 y M2), interpretación de cada fase, modelo enviado y resultado del checkpoint 1. Las tablas se generan automáticamente a partir de `registro/` y `resultados/`. |
| `diario_de_trabajo.md` | Copia íntegra de las 8 notas que se fueron guardando durante el trabajo (con sus fechas de creación). |
| `codigo/original_del_modelo_enviado/` | `experimento_cv.py`, `modelo.py` y `exportar_onnx.py` tal y como estaban en el commit `dc21f7b` (27/12/2026 11:16), con los que se entrenó y exportó el modelo enviado (cv33). |
| `codigo/reproducir_todo.py` | Script único (PyTorch, semillas fijas) que reproduce todas las tablas y gráficas, entrena el modelo final y genera el ONNX. |
| `modelo_enviado/modelo.onnx` | El modelo subido al checkpoint 1 de Codabench. |
| `registro/` | Historial original de entrenamiento (CSV con fecha y hora de cada experimento, logs por época y curvas de cv01–cv37). |
| `resultados/` | Tabla, logs y curvas de los experimentos cv38–cv69 (posteriores al checkpoint) y figuras. |
| `historial_git.txt` | Todos los commits del repositorio con fecha y hora. |

## Cómo se generó el modelo enviado
1. `experimento_cv.py` con `CONFIG` = `cv33_batch16`: validación cruzada (6 folds × 3 semillas) y, al final, entrenamiento con las 240 fotos (semilla 0) → `modelos/cv33_batch16.pt` (`torch.save`).
2. `python3 exportar_onnx.py cv33_batch16` → `entrega/modelo.onnx` y `entrega/modelo.zip` (solo `modelo.onnx`). Comprobado con el `validar_onnx.py` del profesor.

## Cómo reproducirlo
Poner `X_train.npz` e `Y_train.npz` en la misma carpeta que `codigo/reproducir_todo.py` y ejecutar:

```
pip install torch numpy scikit-learn matplotlib onnx onnxruntime onnxscript
python3 reproducir_todo.py --solo-final   # modelo final + ONNX (unos segundos)
python3 reproducir_todo.py                # todas las tablas y gráficas (unos 40 min)
```

Con otro ordenador o versión de PyTorch, M1 y M2 pueden variar en las últimas cifras (diferencias menores de 0,005 en las pruebas hechas).

## Notas
- Uso de IA: el código y las notas se han hecho con ayuda de Claude (Anthropic); los experimentos los ha ejecutado el alumno en su ordenador, uno a uno (declarado también en el borrador de memoria).
- El modelo enviado usa data augmentation (desplazamiento aleatorio de ±5 píxeles, solo en entrenamiento). Los experimentos de label smoothing, estandarización por píxel, brillo/contraste, etc., no están en ningún modelo enviado.
