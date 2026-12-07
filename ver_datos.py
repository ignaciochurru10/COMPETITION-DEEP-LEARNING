import os
import numpy as np
import matplotlib.pyplot as plt

print(">>> El programa ha empezado")

# Carpeta donde está este archivo (así encuentra los .npz aunque lo ejecutes desde otro sitio)
carpeta = os.path.dirname(os.path.abspath(__file__))

# 1) Cargar los datasets
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"]   # imágenes
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]   # etiquetas
print(">>> Datos cargados")

# 2) Ver qué contienen
print("X (imágenes):", X.shape)   # (nº imágenes, 5600 píxeles)
print("Y (etiquetas):", Y.shape)  # (nº imágenes,)
print("Primeras etiquetas:", Y[:10])
print("Nº de clases:", len(np.unique(Y)))

# 3) Ver una imagen (el vector de 5600 se redimensiona a 80 alto x 70 ancho)
i = 0
plt.imshow(X[i].reshape(80, 70), cmap="gray")
plt.title(f"Imagen {i} - clase {Y[i]}")

# Se guarda también como archivo, por si la ventana no se abre
plt.savefig(os.path.join(carpeta, "imagen.png"))
print(">>> Imagen guardada en:", os.path.join(carpeta, "imagen.png"))

plt.show()
