import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# PASO 2: primer MLP (sin regularización) y curvas de aprendizaje
# ------------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)
carpeta = os.path.dirname(os.path.abspath(__file__))

# --- Preparar los datos (igual que en el paso 1) ---
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"].astype(np.float32) / 255.0
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=1/3, stratify=Y, random_state=0)
media, desv = X_train.mean(), X_train.std()
X_train = (X_train - media) / desv
X_val = (X_val - media) / desv

# Pasar a tensores de PyTorch
X_train, X_val = torch.from_numpy(X_train), torch.from_numpy(X_val)
Y_train, Y_val = torch.from_numpy(Y_train).long(), torch.from_numpy(Y_val).long()

# --- El modelo: MLP 5600 -> 512 -> 256 -> 40 ---
modelo = nn.Sequential(
    nn.Linear(5600, 512), nn.ReLU(),
    nn.Linear(512, 256), nn.ReLU(),
    nn.Linear(256, 40),          # 40 salidas = 40 personas (logits)
)
perdida = nn.CrossEntropyLoss()   # softmax + log-verosimilitud negativa
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.01, momentum=0.9)

# --- Entrenar ---
EPOCAS = 100
BATCH = 32
hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoca in range(EPOCAS):
    modelo.train()
    orden = torch.randperm(len(X_train))
    for i in range(0, len(orden), BATCH):
        idx = orden[i:i + BATCH]
        optimizador.zero_grad()
        perdida(modelo(X_train[idx]), Y_train[idx]).backward()
        optimizador.step()

    # Medir en cada época (sin entrenar)
    modelo.eval()
    with torch.no_grad():
        out_tr, out_va = modelo(X_train), modelo(X_val)
        hist["train_loss"].append(perdida(out_tr, Y_train).item())
        hist["val_loss"].append(perdida(out_va, Y_val).item())
        hist["train_acc"].append((out_tr.argmax(1) == Y_train).float().mean().item())
        hist["val_acc"].append((out_va.argmax(1) == Y_val).float().mean().item())
    if epoca % 10 == 0 or epoca == EPOCAS - 1:
        print(f"época {epoca:3d} | train loss {hist['train_loss'][-1]:.3f} acc {hist['train_acc'][-1]:.3f}"
              f" | val loss {hist['val_loss'][-1]:.3f} acc {hist['val_acc'][-1]:.3f}")

# --- Métricas de la competición en validación ---
with torch.no_grad():
    P = torch.softmax(modelo(X_val), dim=1).numpy()   # probabilidades
y = Y_val.numpy()
acc = (P.argmax(1) == y).mean()
top3 = (np.argsort(-P, axis=1)[:, :3] == y[:, None]).any(axis=1).mean()
M1 = 0.7 * acc + 0.3 * top3
M2 = -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, None)).mean()
print("\n--- Resultados en validación ---")
print(f"Accuracy: {acc:.3f} | Top-3: {top3:.3f} | M1 (más alto = mejor): {M1:.3f}")
print(f"M2 = NLL (más bajo = mejor): {M2:.3f}   (referencia 'no sé nada': ln(40) = {np.log(40):.3f})")

# --- Curvas de aprendizaje ---
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist["train_loss"], label="train")
ax[0].plot(hist["val_loss"], label="validación")
ax[0].set_title("Pérdida (cross-entropy)"); ax[0].set_xlabel("época"); ax[0].legend()
ax[1].plot(hist["train_acc"], label="train")
ax[1].plot(hist["val_acc"], label="validación")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("época"); ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(carpeta, "paso2_curvas.png"), dpi=120)
plt.show()
