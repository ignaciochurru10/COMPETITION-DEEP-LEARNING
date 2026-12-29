"""Exporta un modelo entrenado a ONNX y comprueba que cumple el formato de la competición.
Uso:  python3 exportar_onnx.py exp01_base
Crea  entrega/modelo.onnx  y  entrega/modelo.zip (el ZIP contiene SOLO modelo.onnx, sin carpetas).
"""
import os, sys, zipfile
import numpy as np
import torch
import onnxruntime as ort
from modelo import MLP

if len(sys.argv) != 2:
    raise SystemExit("Uso: python3 exportar_onnx.py <nombre_del_experimento>")
nombre = sys.argv[1]
carpeta = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(carpeta, "entrega"), exist_ok=True)
ruta_onnx = os.path.join(carpeta, "entrega", "modelo.onnx")
ruta_zip = os.path.join(carpeta, "entrega", "modelo.zip")

# 1) Cargar el modelo guardado con torch.save
ck = torch.load(os.path.join(carpeta, "modelos", f"{nombre}.pt"), map_location="cpu")
cfg = ck["config"]
modelo = MLP(cfg["capas"], cfg["dropout"], 0.0, 1.0, cfg.get("batchnorm", False), cfg.get("norm_foto", False))   # media/desv reales vienen en el state_dict
modelo.load_state_dict(ck["state"])
modelo.eval()

# 2) Exportar a ONNX (entrada: n x 5600 píxeles tal cual; salida: n x 40 probabilidades)
ejemplo = torch.zeros(2, 5600)
torch.onnx.export(modelo, ejemplo, ruta_onnx, input_names=["X"], output_names=["probabilidades"],
                  dynamic_axes={"X": {0: "n"}, "probabilidades": {0: "n"}}, dynamo=False)

# 3) ZIP con SOLO modelo.onnx (sin carpetas)
with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ruta_onnx, arcname="modelo.onnx")
print("Contenido del ZIP:", zipfile.ZipFile(ruta_zip).namelist())

# 4) Comprobaciones con onnxruntime (sin PyTorch), con los datos de entrenamiento
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"].astype(np.float32)
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]
sesion = ort.InferenceSession(ruta_onnx)
P = sesion.run(None, {sesion.get_inputs()[0].name: X})[0]
with torch.no_grad():
    P_torch = modelo(torch.from_numpy(X)).numpy()

assert P.shape == (len(X), 40), f"forma incorrecta: {P.shape}"
assert np.isfinite(P).all(), "hay NaN o infinitos"
assert (P > 0).all() and (P <= 1).all(), "hay probabilidades 0 o fuera de [0,1]"
assert np.allclose(P.sum(1), 1, atol=1e-5), "alguna fila no suma 1"
print("Formato OK: forma", P.shape, "| prob. mínima", P.min(), "| máx. desvío de la suma", np.abs(P.sum(1) - 1).max())
print("Diferencia máxima ONNX vs PyTorch:", np.abs(P - P_torch).max())

acc = (P.argmax(1) == Y).mean()
top3 = (np.argsort(-P, axis=1)[:, :3] == Y[:, None]).any(axis=1).mean()
print(f"(Solo comprobación; incluye imágenes de entrenamiento) acc {acc:.3f} | M1 {0.7*acc+0.3*top3:.3f} | "
      f"M2 {-np.log(P[np.arange(len(Y)), Y]).mean():.3f}")
print("Listo:", ruta_zip)
