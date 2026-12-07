import numpy as np
import matplotlib.pyplot as plt

# 1) Cargar los datasets (los .npz deben estar en la misma carpeta que este archivo)
X = np.load("X_train.npz")["X"]   # imágenes
Y = np.load("Y_train.npz")["Y"]   # etiquetas

# 2) Ver qué contienen
print("X:", X.shape)   # (nº imágenes, 5600 píxeles)
print("Y:", Y.shape)   # (nº imágenes,)
print("Primeras etiquetas:", Y[:10])
print("Nº de clases:", len(np.unique(Y)))

# 3) Ver una imagen (hay que redimensionar el vector de 5600 a 80 alto x 70 ancho)
i = 0
plt.imshow(X[i].reshape(80, 70), cmap="gray")
plt.title(f"Imagen {i} - clase {Y[i]}")
plt.show()
