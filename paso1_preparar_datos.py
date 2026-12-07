import os
import numpy as np
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# PASO 1: preparar los datos (normalizar + separar entrenamiento y validación)
# ------------------------------------------------------------------
carpeta = os.path.dirname(os.path.abspath(__file__))

# 1) Cargar los datasets
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"]   # (240, 5600) valores 0..255
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]   # (240,)      clases 0..39
print("Datos originales:", X.shape, Y.shape)

# 2) Pasar los píxeles de 0..255 a 0..1
X = X.astype(np.float32) / 255.0

# 3) Separar en entrenamiento y validación (estratificado: cada persona
#    tiene 4 fotos en train y 2 en validación). random_state fija la separación.
X_train, X_val, Y_train, Y_val = train_test_split(
    X, Y, test_size=1/3, stratify=Y, random_state=0
)
print("Train:", X_train.shape, "| Validación:", X_val.shape)

# 4) Estandarizar (media 0, desviación 1) usando SOLO los datos de entrenamiento.
#    La validación se transforma con la media y desviación del train, nunca con las suyas.
media = X_train.mean()
desv = X_train.std()
X_train = (X_train - media) / desv
X_val = (X_val - media) / desv

# 5) Comprobaciones
print("Media y desviación del train tras estandarizar:", round(float(X_train.mean()), 3), round(float(X_train.std()), 3))
print("Fotos por clase en train:", np.unique(np.bincount(Y_train)), "| en validación:", np.unique(np.bincount(Y_val)))
print("Clases en train:", len(np.unique(Y_train)), "| en validación:", len(np.unique(Y_val)))
