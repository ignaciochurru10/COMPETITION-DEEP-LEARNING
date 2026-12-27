import os, time, csv, json, datetime
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from modelo import MLP

# =====================================================================
#  CONFIGURACIÓN DEL EXPERIMENTO  (cambia SOLO esto entre un experimento y otro)
#  Cada nombre debe ser único: así el registro nunca se pisa.
# =====================================================================
CONFIG = {
    "nombre": "cv37_zoom10",
    "capas": [256, 128],        # neuronas de cada capa oculta
    "dropout": 0.0,
    "batchnorm": True,          # True = batch normalization tras cada capa oculta
    "norm_foto": False,         # True = normalizar cada foto con su propia media y desviación (False = media y desviación globales del entrenamiento)
    "aug_zoom": 0.1,            # data augmentation: cada foto de entrenamiento se escala al azar entre 1-N y 1+N (0.1 = ±10 %; 0 = sin zoom)
    "aug_ruido": 0,            # data augmentation: ruido gaussiano sumado a cada foto de entrenamiento (desviación en niveles de gris 0-255; 0 = sin ruido)
    "aug_volteo": 0,             # data augmentation: probabilidad de voltear cada foto de entrenamiento en espejo izquierda-derecha (0 = nunca)
    "aug_rot": 0,               # data augmentation: cada foto de entrenamiento se rota al azar hasta ±N grados (0 = sin rotación)
    "aug_shift": 5,             # data augmentation: cada foto de entrenamiento se desplaza al azar hasta ±N píxeles (0 = sin augmentation)
    "weight_decay": 0.01,        # regularización L2
    "lr": 0.01,
    "lr_hitos": [70, 90],       # scheduler MultiStepLR: épocas en las que el lr se multiplica por lr_gamma ([] = lr constante)
    "lr_gamma": 0.1,
    "momentum": 0.9,
    "batch": 16,
    "epocas": 100,
    "folds_semilla": 0,         # semilla que reparte las fotos en folds (0 = partición de todos los experimentos anteriores; otra = partición distinta para confirmar)
    "folds": 6,                 # validación cruzada: 6 partes (en cada una, 1 foto de cada persona valida)
    "semillas": [0, 1, 2],      # se repite todo con 3 semillas distintas (inicialización y orden de los datos)
    "notas": "Igual que cv33 (batch norm, desplazamiento 5, MultiStepLR 70 y 90, batch 16, capas 256-128, wd 0.01) pero anadiendo zoom aleatorio de +-10 % a las fotos de entrenamiento",
}
# =====================================================================

carpeta = os.path.dirname(os.path.abspath(__file__))
for sub in ["registro/logs", "registro/curvas", "modelos"]:
    os.makedirs(os.path.join(carpeta, sub), exist_ok=True)
ruta_csv = os.path.join(carpeta, "registro", "experimentos_cv.csv")
nombre = CONFIG["nombre"]

# --- No permitir repetir un nombre (protege el registro) ---
if os.path.exists(ruta_csv):
    with open(ruta_csv, encoding="utf-8") as f:
        if nombre in [fila["nombre"] for fila in csv.DictReader(f)]:
            raise SystemExit(f"Ya existe un experimento llamado '{nombre}'. Cambia el nombre en CONFIG.")

# --- Datos (píxeles 0..255; la normalización la hace el modelo por dentro) ---
X = np.load(os.path.join(carpeta, "X_train.npz"))["X"].astype(np.float32)
Y = np.load(os.path.join(carpeta, "Y_train.npz"))["Y"]


def rotar(xb, grados):
    """Rota cada foto un ángulo aleatorio entre -grados y +grados (alrededor del centro; los huecos repiten el borde)."""
    if grados == 0:
        return xb
    n = len(xb)
    ang = (torch.rand(n) * 2 - 1) * grados * np.pi / 180
    cos, sin = torch.cos(ang), torch.sin(ang)
    # La imagen es 80 alto x 70 ancho: se corrige la proporción para que la rotación no deforme la cara
    r = 80 / 70
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin / r
    theta[:, 1, 0], theta[:, 1, 1] = sin * r, cos
    malla = torch.nn.functional.affine_grid(theta, (n, 1, 80, 70), align_corners=False)
    img = torch.nn.functional.grid_sample(xb.view(n, 1, 80, 70), malla, mode="bilinear",
                                          padding_mode="border", align_corners=False)
    return img.reshape(n, 5600)


def zoom(xb, z):
    """Cambia el tamaño de cada foto (zoom entre 1-z y 1+z, p. ej. ±10 %) alrededor del centro; los huecos repiten el borde."""
    if z == 0:
        return xb
    n = len(xb)
    esc = 1 + (torch.rand(n) * 2 - 1) * z          # factor de escala de cada foto
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = 1 / esc                        # >1 = la cara se ve más grande; <1 = más pequeña
    theta[:, 1, 1] = 1 / esc
    malla = torch.nn.functional.affine_grid(theta, (n, 1, 80, 70), align_corners=False)
    img = torch.nn.functional.grid_sample(xb.view(n, 1, 80, 70), malla, mode="bilinear",
                                          padding_mode="border", align_corners=False)
    return img.reshape(n, 5600)


def aumentar(xb, s, ruido, volteo=0.0, rot=0, z=0.0):
    """Data augmentation completa: desplazamiento aleatorio + ruido gaussiano (los píxeles se mantienen entre 0 y 255)."""
    if volteo > 0:     # espejo izquierda-derecha de las fotos elegidas al azar
        img = xb.view(-1, 80, 70)
        mask = (torch.rand(len(xb)) < volteo).view(-1, 1, 1)
        xb = torch.where(mask, img.flip(2), img).reshape(len(xb), 5600)
    xb = rotar(xb, rot)
    xb = zoom(xb, z)
    xb = desplazar(xb, s)
    if ruido > 0:
        xb = (xb + torch.randn_like(xb) * ruido).clamp(0, 255)
    return xb


def desplazar(xb, s):
    """Data augmentation: desplaza cada foto del lote un nº aleatorio de píxeles (de -s a +s) en horizontal y vertical.
    Los huecos se rellenan repitiendo el borde de la imagen. Solo se usa al entrenar (nunca en validación ni en el ONNX)."""
    if s == 0:
        return xb
    img = xb.view(-1, 1, 80, 70)                                         # fotos de 80 alto x 70 ancho
    img = torch.nn.functional.pad(img, (s, s, s, s), mode="replicate")   # margen de s píxeles repitiendo el borde
    salida = torch.empty(len(xb), 80, 70)
    for j in range(len(xb)):
        dy, dx = np.random.randint(0, 2 * s + 1, size=2)                 # esquina del recorte
        salida[j] = img[j, 0, dy:dy + 80, dx:dx + 70]
    return salida.reshape(len(xb), 5600)


def entrenar(X_tr, Y_tr, X_va, Y_va, semilla):
    """Entrena un MLP con CONFIG. Devuelve el modelo y la historia (epocas x 4):
    train_loss, train_acc, val_loss, val_acc.  Si no hay validación, val_* queda a 0."""
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    media = float((X_tr / 255.0).mean())          # estadísticas SOLO de lo que se usa para entrenar
    desv = float((X_tr / 255.0).std())
    X_tr, Y_tr = torch.from_numpy(X_tr), torch.from_numpy(Y_tr).long()
    if X_va is not None:
        X_va, Y_va = torch.from_numpy(X_va), torch.from_numpy(Y_va).long()
    modelo = MLP(CONFIG["capas"], CONFIG["dropout"], media, desv, CONFIG["batchnorm"], CONFIG["norm_foto"])
    perdida = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(modelo.parameters(), lr=CONFIG["lr"], momentum=CONFIG["momentum"],
                          weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=CONFIG["lr_hitos"], gamma=CONFIG["lr_gamma"])
    hist = []
    for ep in range(CONFIG["epocas"]):
        modelo.train()
        orden = torch.randperm(len(X_tr))
        for i in range(0, len(orden), CONFIG["batch"]):
            idx = orden[i:i + CONFIG["batch"]]
            if len(idx) < 2:        # batch norm necesita al menos 2 fotos
                continue
            opt.zero_grad()
            perdida(modelo.logits(aumentar(X_tr[idx], CONFIG["aug_shift"], CONFIG["aug_ruido"], CONFIG["aug_volteo"], CONFIG["aug_rot"], CONFIG["aug_zoom"])), Y_tr[idx]).backward()
            opt.step()
        sched.step()          # al final de cada época: si toca, baja el learning rate
        modelo.eval()
        with torch.no_grad():
            o_tr = modelo.logits(X_tr)
            fila = [perdida(o_tr, Y_tr).item(), (o_tr.argmax(1) == Y_tr).float().mean().item(), 0.0, 0.0]
            if X_va is not None:
                o_va = modelo.logits(X_va)
                fila[2], fila[3] = perdida(o_va, Y_va).item(), (o_va.argmax(1) == Y_va).float().mean().item()
        hist.append(fila)
    return modelo, np.array(hist)


def metricas(modelo, X_va, Y_va):
    """Métricas de la competición con las probabilidades del modelo (las mismas que dará el ONNX)."""
    with torch.no_grad():
        P = modelo(torch.from_numpy(X_va)).numpy()
    acc = float((P.argmax(1) == Y_va).mean())
    top3 = float((np.argsort(-P, axis=1)[:, :3] == Y_va[:, None]).any(axis=1).mean())
    M2 = float(-np.log(P[np.arange(len(Y_va)), Y_va]).mean())
    return acc, top3, 0.7 * acc + 0.3 * top3, M2


# --- Validación cruzada estratificada: MISMOS folds en todos los experimentos con la misma folds_semilla (0 hasta cv25) ---
skf = StratifiedKFold(n_splits=CONFIG["folds"], shuffle=True, random_state=CONFIG["folds_semilla"])
resultados, historias = [], []
t0 = time.time()
for semilla in CONFIG["semillas"]:
    for k, (tr, va) in enumerate(skf.split(X, Y)):
        modelo, hist = entrenar(X[tr], Y[tr], X[va], Y[va], semilla * 100 + k)
        acc, top3, M1, M2 = metricas(modelo, X[va], Y[va])
        resultados.append([hist[-1, 1], acc, top3, M1, M2])
        historias.append(hist)
        print(f"semilla {semilla} fold {k} | train acc {hist[-1,1]:.3f} | val acc {acc:.3f} | top-3 {top3:.3f} | M1 {M1:.3f} | M2 {M2:.3f}")
segundos = time.time() - t0

R = np.array(resultados)
media, desv = R.mean(0), R.std(0)
print(f"\n{nombre}  ({len(R)} entrenamientos: {CONFIG['folds']} folds x {len(CONFIG['semillas'])} semillas)")
print(f"  train acc {media[0]:.3f} | val acc {media[1]:.3f} ± {desv[1]:.3f} | top-3 {media[2]:.3f} ± {desv[2]:.3f}")
print(f"  M1 = {media[3]:.3f} ± {desv[3]:.3f}   |   M2 = {media[4]:.3f} ± {desv[4]:.3f}   |   {segundos:.0f} s")

# --- 1) Log: media y desviación por época ---
H = np.array(historias)                       # (entrenamientos, épocas, 4)
Hm, Hs = H.mean(0), H.std(0)
with open(os.path.join(carpeta, "registro", "logs", f"{nombre}_cv.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["epoca", "train_loss", "train_acc", "val_loss", "val_loss_std", "val_acc", "val_acc_std"])
    for e in range(len(Hm)):
        w.writerow([e, Hm[e, 0], Hm[e, 1], Hm[e, 2], Hs[e, 2], Hm[e, 3], Hs[e, 3]])

# --- 2) Curvas (media; la banda es la desviación de la validación) ---
ep = np.arange(len(Hm))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, Hm[:, 0], label="train"); ax[0].plot(ep, Hm[:, 2], label="validación")
ax[0].fill_between(ep, Hm[:, 2] - Hs[:, 2], Hm[:, 2] + Hs[:, 2], alpha=0.2, color="tab:orange")
ax[0].set_title("Pérdida (media)"); ax[0].set_xlabel("época"); ax[0].legend()
ax[1].plot(ep, Hm[:, 1], label="train"); ax[1].plot(ep, Hm[:, 3], label="validación")
ax[1].fill_between(ep, Hm[:, 3] - Hs[:, 3], Hm[:, 3] + Hs[:, 3], alpha=0.2, color="tab:orange")
ax[1].set_title("Accuracy (media)"); ax[1].set_xlabel("época"); ax[1].legend()
fig.suptitle(f"{nombre}  (validación cruzada)"); plt.tight_layout()
plt.savefig(os.path.join(carpeta, "registro", "curvas", f"{nombre}_cv.png"), dpi=120)

# --- 3) Modelo para exportar: se entrena con las 240 fotos (con la 1ª semilla) y se guarda ---
modelo_final, _ = entrenar(X, Y, None, None, CONFIG["semillas"][0])
torch.save({"state": modelo_final.state_dict(), "config": CONFIG}, os.path.join(carpeta, "modelos", f"{nombre}.pt"))

# --- 4) Una fila en el registro general de validación cruzada ---
campos = ["fecha", "nombre", "capas", "dropout", "batchnorm", "norm_foto", "aug_shift", "aug_zoom", "aug_ruido", "aug_volteo", "aug_rot", "weight_decay", "lr", "lr_hitos", "lr_gamma", "momentum", "batch", "epocas", "folds", "folds_semilla",
          "semillas", "train_acc", "val_acc", "val_acc_std", "val_top3", "M1", "M1_std", "M2", "M2_std",
          "segundos", "notas"]
nuevo = not os.path.exists(ruta_csv)
if not nuevo:   # si el registro es anterior a alguna columna nueva (batchnorm, aug_shift), se añade con su valor por defecto sin perder nada
    with open(ruta_csv, encoding="utf-8") as f:
        previas = list(csv.DictReader(f))
    if previas and any(c not in previas[0] for c in campos):
        por_defecto = {"batchnorm": False, "aug_shift": 0, "aug_ruido": 0, "aug_volteo": 0, "aug_rot": 0, "folds_semilla": 0, "norm_foto": False, "aug_zoom": 0, "lr_hitos": "[]", "lr_gamma": ""}
        with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            for fila in previas:
                for c in campos:
                    fila.setdefault(c, por_defecto.get(c, ""))
                w.writerow(fila)
with open(ruta_csv, "a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=campos)
    if nuevo:
        w.writeheader()
    w.writerow({"fecha": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "nombre": nombre,
                "capas": json.dumps(CONFIG["capas"]), "dropout": CONFIG["dropout"], "batchnorm": CONFIG["batchnorm"], "norm_foto": CONFIG["norm_foto"], "aug_shift": CONFIG["aug_shift"], "aug_zoom": CONFIG["aug_zoom"], "aug_ruido": CONFIG["aug_ruido"], "aug_volteo": CONFIG["aug_volteo"], "aug_rot": CONFIG["aug_rot"],
                "weight_decay": CONFIG["weight_decay"], "lr": CONFIG["lr"], "lr_hitos": json.dumps(CONFIG["lr_hitos"]), "lr_gamma": CONFIG["lr_gamma"], "momentum": CONFIG["momentum"],
                "batch": CONFIG["batch"], "epocas": CONFIG["epocas"], "folds": CONFIG["folds"], "folds_semilla": CONFIG["folds_semilla"],
                "semillas": json.dumps(CONFIG["semillas"]), "train_acc": round(media[0], 4),
                "val_acc": round(media[1], 4), "val_acc_std": round(desv[1], 4), "val_top3": round(media[2], 4),
                "M1": round(media[3], 4), "M1_std": round(desv[3], 4), "M2": round(media[4], 4),
                "M2_std": round(desv[4], 4), "segundos": round(segundos), "notas": CONFIG["notas"]})
print(f"Registrado en registro/experimentos_cv.csv y modelos/{nombre}.pt")
