import os
import numpy as np
import matplotlib.pyplot as plt

# Carpeta donde está este archivo
carpeta = os.path.dirname(os.path.abspath(__file__))

# Cargar los datasets
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"]   # imágenes
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]   # etiquetas
print("Imágenes:", X.shape[0], "| Clases:", len(np.unique(Y)))

# Dibujar TODAS las imágenes en una cuadrícula de 15 filas x 16 columnas (= 240)
orden = np.argsort(Y, kind="stable")   # agrupadas por clase
fig, ejes = plt.subplots(15, 16, figsize=(16, 10))
for k, ax in zip(orden, ejes.ravel()):
    ax.imshow(X[k].reshape(80, 70), cmap="gray")
    ax.set_title(str(Y[k]), fontsize=6)   # número de clase
    ax.axis("off")
plt.tight_layout()

# Guardar la imagen y mostrarla
plt.savefig(os.path.join(carpeta, "dataset_completo.png"), dpi=200)
print("Imagen guardada: dataset_completo.png")
plt.show()
