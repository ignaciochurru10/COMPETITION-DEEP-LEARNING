import os
import numpy as np
import matplotlib.pyplot as plt

print(">>> Empieza el programa")

# Carpeta de trabajo: donde está este archivo (o la carpeta actual si usas Jupyter/consola)
try:
    carpeta = os.path.dirname(os.path.abspath(__file__))
except NameError:
    carpeta = os.getcwd()
print(">>> Buscando los datos en:", carpeta)

ruta_X = os.path.join(carpeta, "X_train.npz")
ruta_Y = os.path.join(carpeta, "Y_train.npz")

# Si no encuentra los ficheros, lo dice claramente y enseña qué hay en la carpeta
if not (os.path.exists(ruta_X) and os.path.exists(ruta_Y)):
    print("!!! No encuentro X_train.npz / Y_train.npz en esa carpeta.")
    print("!!! Archivos que hay en la carpeta:", os.listdir(carpeta))
    raise SystemExit

# 1) Cargar los datasets
X = np.load(ruta_X)["X"]   # imágenes
Y = np.load(ruta_Y)["Y"]   # etiquetas
print(">>> Datos cargados")

# 2) Ver qué contienen
print("X (imágenes):", X.shape)    # (nº imágenes, 5600 píxeles)
print("Y (etiquetas):", Y.shape)   # (nº imágenes,)
print("Primeras etiquetas:", Y[:10])
print("Nº de clases:", len(np.unique(Y)))

# 3) Ver una imagen (el vector de 5600 se redimensiona a 80 alto x 70 ancho)
i = 0
plt.imshow(X[i].reshape(80, 70), cmap="gray")
plt.title(f"Imagen {i} - clase {Y[i]}")
plt.savefig(os.path.join(carpeta, "imagen.png"))   # también se guarda como archivo
print(">>> Imagen guardada como imagen.png en la misma carpeta")
plt.show()
