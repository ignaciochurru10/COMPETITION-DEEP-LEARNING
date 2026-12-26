import os, time, csv, json, datetime
import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from modelo import MLP

# =====================================================================
#  CONFIGURACIÓN DEL EXPERIMENTO  (cambia SOLO esto entre un experimento y otro)
#  Cada nombre debe ser único: así el registro nunca se pisa.
# =====================================================================
CONFIG = {
    "nombre": "exp02_dropout05",
    "capas": [512, 256],        # neuronas de cada capa oculta
    "dropout": 0.5,
    "weight_decay": 0.0,        # regularización L2
    "lr": 0.01,
    "momentum": 0.9,
    "batch": 32,
    "epocas": 100,
    "semilla": 0,
    "notas": "Igual que exp01 pero con dropout 0.5 tras cada capa oculta",
}
# =====================================================================

carpeta = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(carpeta, "registro", "logs"), exist_ok=True)
os.makedirs(os.path.join(carpeta, "registro", "curvas"), exist_ok=True)
os.makedirs(os.path.join(carpeta, "modelos"), exist_ok=True)
ruta_csv = os.path.join(carpeta, "registro", "experimentos.csv")
nombre = CONFIG["nombre"]

# --- No permitir repetir un nombre (protege el registro) ---
if os.path.exists(ruta_csv):
    with open(ruta_csv, encoding="utf-8") as f:
        if nombre in [fila["nombre"] for fila in csv.DictReader(f)]:
            raise SystemExit(f"Ya existe un experimento llamado '{nombre}'. Cambia el nombre en CONFIG.")

# --- Semillas fijas (reproducibilidad) ---
torch.manual_seed(CONFIG["semilla"])
np.random.seed(CONFIG["semilla"])

# --- Datos: mismo reparto que en el paso 1 (160 train / 80 validación, estratificado) ---
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"].astype(np.float32)   # píxeles 0..255
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]
X_tr, X_va, Y_tr, Y_va = train_test_split(X, Y, test_size=1/3, stratify=Y, random_state=0)
media = (X_tr / 255.0).mean()      # estadísticas SOLO del train
desv = (X_tr / 255.0).std()
X_tr, X_va = torch.from_numpy(X_tr), torch.from_numpy(X_va)
Y_tr, Y_va = torch.from_numpy(Y_tr).long(), torch.from_numpy(Y_va).long()

# --- Modelo, loss y optimizador ---
modelo = MLP(CONFIG["capas"], CONFIG["dropout"], media, desv)
perdida = nn.CrossEntropyLoss()
opt = torch.optim.SGD(modelo.parameters(), lr=CONFIG["lr"], momentum=CONFIG["momentum"],
                      weight_decay=CONFIG["weight_decay"])

# --- Entrenamiento (se guarda cada época) ---
hist = []
t0 = time.time()
for ep in range(CONFIG["epocas"]):
    modelo.train()
    orden = torch.randperm(len(X_tr))
    for i in range(0, len(orden), CONFIG["batch"]):
        idx = orden[i:i + CONFIG["batch"]]
        opt.zero_grad()
        perdida(modelo.logits(X_tr[idx]), Y_tr[idx]).backward()
        opt.step()
    modelo.eval()
    with torch.no_grad():
        o_tr, o_va = modelo.logits(X_tr), modelo.logits(X_va)
        hist.append([ep, perdida(o_tr, Y_tr).item(), (o_tr.argmax(1) == Y_tr).float().mean().item(),
                     perdida(o_va, Y_va).item(), (o_va.argmax(1) == Y_va).float().mean().item()])
    if ep % 10 == 0 or ep == CONFIG["epocas"] - 1:
        h = hist[-1]
        print(f"época {ep:3d} | train loss {h[1]:.3f} acc {h[2]:.3f} | val loss {h[3]:.3f} acc {h[4]:.3f}")
segundos = time.time() - t0

# --- Métricas de la competición, calculadas con las probabilidades que daría el modelo exportado ---
with torch.no_grad():
    P = modelo(X_va).numpy()
y = Y_va.numpy()
acc = float((P.argmax(1) == y).mean())
top3 = float((np.argsort(-P, axis=1)[:, :3] == y[:, None]).any(axis=1).mean())
M1 = 0.7 * acc + 0.3 * top3
M2 = float(-np.log(P[np.arange(len(y)), y]).mean())
print(f"\nVALIDACIÓN -> acc {acc:.3f} | top-3 {top3:.3f} | M1 {M1:.3f} | M2 {M2:.3f} | {segundos:.0f} s")

# --- 1) Log época a época ---
with open(os.path.join(carpeta, "registro", "logs", f"{nombre}.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["epoca", "train_loss", "train_acc", "val_loss", "val_acc"])
    w.writerows(hist)

# --- 2) Curvas ---
h = np.array(hist)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(h[:, 1], label="train"); ax[0].plot(h[:, 3], label="validación")
ax[0].set_title("Pérdida"); ax[0].set_xlabel("época"); ax[0].legend()
ax[1].plot(h[:, 2], label="train"); ax[1].plot(h[:, 4], label="validación")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("época"); ax[1].legend()
fig.suptitle(nombre); plt.tight_layout()
plt.savefig(os.path.join(carpeta, "registro", "curvas", f"{nombre}.png"), dpi=120)

# --- 3) Pesos del modelo (borra los que no sirvan; guarda siempre los mejores) ---
torch.save({"state": modelo.state_dict(), "config": CONFIG}, os.path.join(carpeta, "modelos", f"{nombre}.pt"))

# --- 4) Una fila en el registro general ---
campos = ["fecha", "nombre", "capas", "dropout", "weight_decay", "lr", "momentum", "batch", "epocas",
          "semilla", "train_acc", "val_acc", "val_top3", "M1", "M2", "segundos", "notas"]
nuevo = not os.path.exists(ruta_csv)
with open(ruta_csv, "a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=campos)
    if nuevo:
        w.writeheader()
    w.writerow({"fecha": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "nombre": nombre,
                "capas": json.dumps(CONFIG["capas"]), "dropout": CONFIG["dropout"],
                "weight_decay": CONFIG["weight_decay"], "lr": CONFIG["lr"], "momentum": CONFIG["momentum"],
                "batch": CONFIG["batch"], "epocas": CONFIG["epocas"], "semilla": CONFIG["semilla"],
                "train_acc": round(hist[-1][2], 4), "val_acc": round(acc, 4), "val_top3": round(top3, 4),
                "M1": round(M1, 4), "M2": round(M2, 4), "segundos": round(segundos), "notas": CONFIG["notas"]})
print(f"Registrado en registro/experimentos.csv y modelos/{nombre}.pt")
