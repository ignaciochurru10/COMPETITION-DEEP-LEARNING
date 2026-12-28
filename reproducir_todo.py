"""
Competición Deep Learning (CUNEF) - SCRIPT ÚNICO REPRODUCIBLE
==============================================================

Este único archivo reproduce TODO el trabajo:
  1. Exploración de los datos (cuadrícula con las 240 fotos) y ejemplos de data augmentation.
  2. TODOS los experimentos (tablas y gráficas): 2 con un reparto único 160/80 (exp01, exp02) y 37 con
     validación cruzada estratificada (cv01 ... cv37), cada uno con 6 folds x 3 semillas.
  3. El entrenamiento del MODELO FINAL (cv33) con las 240 fotos y semilla fija.
  4. La exportación a ONNX (entrega/modelo.onnx y entrega/modelo.zip con SOLO modelo.onnx) y su validación.

Uso (desde la carpeta que contiene X_train.npz y Y_train.npz):
    python3 reproducir_todo.py                  # todo (unos 35-40 min en un portátil, sin GPU)
    python3 reproducir_todo.py --rapido         # solo los experimentos clave (unos 6 min) + modelo final
    python3 reproducir_todo.py --solo-final     # solo el modelo final + ONNX (unos 15 segundos)
    python3 reproducir_todo.py --experimentos cv06_cap256_128 cv33_batch16    # los que se indiquen

Todo se guarda en resultados/ (tablas, logs, curvas, figuras); los pesos en modelos/; el ONNX en entrega/.
Las semillas están fijas: en el mismo ordenador dos ejecuciones dan los mismos números; entre ordenadores/versiones
de PyTorch pueden variar en las últimas cifras (diferencias de M1 y M2 < 0.005).

Reglas de la competición que cumple: solo MLP totalmente conectado (+ batch norm, ReLU, softmax), sin CNN,
transformers, LSTM, modelos preentrenados ni ensembles. La normalización y el softmax van DENTRO del modelo.
"""
import argparse, csv, json, os, sys, time, warnings, zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # dibujar a fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split

CARPETA = Path(__file__).resolve().parent
warnings.filterwarnings("ignore", category=DeprecationWarning)
EPS = 1e-6                                  # evita probabilidades exactamente 0 (si no, M2 = infinito)
N_CLASES = 40


# =====================================================================================
# 1. MODELO: MLP totalmente conectado. Entrada = píxeles 0..255 TAL CUAL (vector de 5600);
#    la normalización y el softmax van dentro, como exige la competición.
# =====================================================================================
class MLP(nn.Module):
    def __init__(self, capas, dropout, media, desv, batchnorm=False, norm_foto=False):
        # media y desv: un número (normalización global) o un vector de 5600 (normalización por píxel)
        super().__init__()
        self.norm_foto = norm_foto
        self.register_buffer("media", torch.as_tensor(media, dtype=torch.float32))   # se guardan con el modelo
        self.register_buffer("desv", torch.as_tensor(desv, dtype=torch.float32))     # (no se entrenan)
        bloques, entrada = [], 5600
        for n in capas:
            bloques.append(nn.Linear(entrada, n))
            if batchnorm:
                bloques.append(nn.BatchNorm1d(n))
            bloques.append(nn.ReLU())
            if dropout > 0:
                bloques.append(nn.Dropout(dropout))
            entrada = n
        bloques.append(nn.Linear(entrada, N_CLASES))
        self.red = nn.Sequential(*bloques)

    def logits(self, x):
        """Para ENTRENAR (CrossEntropyLoss ya incluye el softmax)."""
        x = x / 255.0
        if self.norm_foto:      # (solo experimento cv31) normalización por foto
            x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)
        else:                   # normalización global con la media y desviación del entrenamiento
            x = (x - self.media) / self.desv
        return self.red(x)

    def forward(self, x):
        """Para PREDECIR / EXPORTAR: probabilidades (filas suman 1, ninguna es 0)."""
        p = torch.softmax(self.logits(x), dim=1)
        return (p + EPS) / (1 + N_CLASES * EPS)


# =====================================================================================
# 2. DATA AUGMENTATION (solo al entrenar; nunca en validación ni dentro del ONNX).
#    La que se usa en el modelo final es el DESPLAZAMIENTO aleatorio de hasta ±5 píxeles.
#    Las demás (ruido, volteo, rotación, zoom) se probaron y se descartaron (cv15, cv16, cv17, cv37).
# =====================================================================================
def desplazar(xb, s):
    """Desplaza cada foto de -s a +s píxeles en horizontal y vertical (huecos: se repite el borde)."""
    if s == 0:
        return xb
    img = xb.view(-1, 1, 80, 70)                                         # fotos de 80 alto x 70 ancho
    img = torch.nn.functional.pad(img, (s, s, s, s), mode="replicate")
    salida = torch.empty(len(xb), 80, 70)
    for j in range(len(xb)):
        dy, dx = np.random.randint(0, 2 * s + 1, size=2)                 # esquina del recorte
        salida[j] = img[j, 0, dy:dy + 80, dx:dx + 70]
    return salida.reshape(len(xb), 5600)


def rotar(xb, grados):
    """Rota cada foto un ángulo aleatorio entre -grados y +grados (experimento cv17)."""
    if grados == 0:
        return xb
    n = len(xb)
    ang = (torch.rand(n) * 2 - 1) * grados * np.pi / 180
    cos, sin = torch.cos(ang), torch.sin(ang)
    r = 80 / 70                                                          # corrige la proporción alto/ancho
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin / r
    theta[:, 1, 0], theta[:, 1, 1] = sin * r, cos
    malla = torch.nn.functional.affine_grid(theta, (n, 1, 80, 70), align_corners=False)
    img = torch.nn.functional.grid_sample(xb.view(n, 1, 80, 70), malla, mode="bilinear",
                                          padding_mode="border", align_corners=False)
    return img.reshape(n, 5600)


def zoom(xb, z):
    """Escala cada foto entre 1-z y 1+z alrededor del centro (experimento cv37)."""
    if z == 0:
        return xb
    n = len(xb)
    esc = 1 + (torch.rand(n) * 2 - 1) * z
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = 1 / esc
    theta[:, 1, 1] = 1 / esc
    malla = torch.nn.functional.affine_grid(theta, (n, 1, 80, 70), align_corners=False)
    img = torch.nn.functional.grid_sample(xb.view(n, 1, 80, 70), malla, mode="bilinear",
                                          padding_mode="border", align_corners=False)
    return img.reshape(n, 5600)


def brillo_contraste(xb, brillo, contraste):
    """Cambia el brillo (suma un valor aleatorio entre -brillo y +brillo, en niveles de gris 0-255) y el
    contraste (multiplica la desviación de cada foto por un factor entre 1-contraste y 1+contraste) de cada foto.
    Imita la variación de iluminación que ya tienen las fotos originales."""
    if brillo == 0 and contraste == 0:
        return xb
    n = len(xb)
    m = xb.mean(dim=1, keepdim=True)
    f = 1 + (torch.rand(n, 1) * 2 - 1) * contraste
    b = (torch.rand(n, 1) * 2 - 1) * brillo
    return ((xb - m) * f + m + b).clamp(0, 255)


def borrar(xb, p):
    """Borra un rectángulo aleatorio (10-30 px de lado, gris) en una fracción p de las fotos (experimento cv48)."""
    if p == 0:
        return xb
    img = xb.view(-1, 80, 70).clone()
    for j in range(len(img)):
        if np.random.rand() < p:
            h, w = np.random.randint(10, 31, size=2)
            y, x = np.random.randint(0, 80 - h + 1), np.random.randint(0, 70 - w + 1)
            img[j, y:y + h, x:x + w] = 128.0
    return img.reshape(len(xb), 5600)


def aumentar(xb, cfg):
    """Orden: volteo -> rotación -> zoom -> desplazamiento -> borrado -> brillo/contraste -> ruido (los no usados valen 0 y no hacen nada)."""
    if cfg["aug_volteo"] > 0:
        img = xb.view(-1, 80, 70)
        mask = (torch.rand(len(xb)) < cfg["aug_volteo"]).view(-1, 1, 1)
        xb = torch.where(mask, img.flip(2), img).reshape(len(xb), 5600)
    xb = rotar(xb, cfg["aug_rot"])
    xb = zoom(xb, cfg["aug_zoom"])
    xb = desplazar(xb, cfg["aug_shift"])
    xb = borrar(xb, cfg["aug_borrado"])
    xb = brillo_contraste(xb, cfg["aug_brillo"], cfg["aug_contraste"])
    if cfg["aug_ruido"] > 0:
        xb = (xb + torch.randn_like(xb) * cfg["aug_ruido"]).clamp(0, 255)
    return xb


# =====================================================================================
# 3. ENTRENAMIENTO Y MÉTRICAS
# =====================================================================================
def entrenar(cfg, X_tr, Y_tr, X_va, Y_va, semilla):
    """Entrena un MLP con SGD + momentum (+ weight decay, + MultiStepLR si hay hitos).
    Devuelve el modelo y la historia por época: [train_loss, train_acc, val_loss, val_acc]."""
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    if cfg["norm_pixel"]:                         # estadísticas SOLO de lo que se usa para entrenar
        media = (X_tr / 255.0).mean(axis=0)       # una media y una desviación para cada uno de los 5600 píxeles
        desv = (X_tr / 255.0).std(axis=0) + 1e-6  # (como en el exportar_onnx.py del kit)
    else:
        media = float((X_tr / 255.0).mean())      # una sola media y desviación global
        desv = float((X_tr / 255.0).std())
    X_tr, Y_tr = torch.from_numpy(X_tr), torch.from_numpy(Y_tr).long()
    if X_va is not None:
        X_va, Y_va = torch.from_numpy(X_va), torch.from_numpy(Y_va).long()
    modelo = MLP(cfg["capas"], cfg["dropout"], media, desv, cfg["batchnorm"], cfg["norm_foto"])
    perdida = nn.CrossEntropyLoss()                                            # para las curvas (sin suavizado)
    perdida_train = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])  # con la que se entrena
    opt = torch.optim.SGD(modelo.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                          weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=cfg["lr_hitos"], gamma=cfg["lr_gamma"])
    hist = []
    for ep in range(cfg["epocas"]):
        modelo.train()
        orden = torch.randperm(len(X_tr))
        for i in range(0, len(orden), cfg["batch"]):
            idx = orden[i:i + cfg["batch"]]
            if len(idx) < 2:                      # batch norm necesita al menos 2 fotos
                continue
            opt.zero_grad()
            perdida_train(modelo.logits(aumentar(X_tr[idx], cfg)), Y_tr[idx]).backward()
            opt.step()
        sched.step()                              # al final de cada época: si toca, baja el learning rate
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
    """Métricas de la competición con las probabilidades del modelo (las mismas que dará el ONNX).
    M1 = 0.7*accuracy + 0.3*top-3 (mayor = mejor).  M2 = log-pérdida (NLL) (menor = mejor)."""
    with torch.no_grad():
        P = modelo(torch.from_numpy(X_va)).numpy()
    acc = float((P.argmax(1) == Y_va).mean())
    top3 = float((np.argsort(-P, axis=1)[:, :3] == Y_va[:, None]).any(axis=1).mean())
    M2 = float(-np.log(P[np.arange(len(Y_va)), Y_va]).mean())
    return acc, top3, 0.7 * acc + 0.3 * top3, M2


# =====================================================================================
# 4. LISTA DE EXPERIMENTOS (los mismos, con los mismos nombres, que el registro original)
# =====================================================================================
BASE = dict(capas=[512, 256], dropout=0.0, batchnorm=False, norm_foto=False,
            aug_shift=0, aug_ruido=0, aug_volteo=0, aug_rot=0, aug_zoom=0, norm_pixel=False, label_smoothing=0.0, aug_borrado=0, aug_brillo=0, aug_contraste=0,
            weight_decay=0.0, lr=0.01, lr_hitos=[], lr_gamma=0.1, momentum=0.9, batch=32, epocas=100,
            folds=6, folds_semilla=0, semillas=[0, 1, 2])

C = [256, 128]                                           # red base desde cv06
_cv06 = dict(capas=C, weight_decay=0.01)
_cv12 = dict(_cv06, aug_shift=5)
_cv23 = dict(_cv12, batchnorm=True)
_cv29 = dict(_cv23, lr_hitos=[70, 90])
_cv33 = dict(_cv29, batch=16)                            # MODELO FINAL
_w3 = dict(_cv33, weight_decay=0.003)                    # cv33 con menos weight decay (fase 9)

# (nombre, tipo, cambios respecto a BASE, qué se probó)
EXPERIMENTOS = [
    # --- Fase 1: un único reparto 160 entrenamiento / 80 validación ---
    ("exp01_base", "holdout", {}, "Primera red [512,256], sin regularizar"),
    ("exp02_dropout05", "holdout", dict(dropout=0.5), "Dropout 0.5"),
    # --- Fase 2: validación cruzada (6 folds x 3 semillas) ---
    ("cv01_base", "cv", {}, "Base [512,256] sin regularizar"),
    ("cv02_dropout05", "cv", dict(dropout=0.5), "Dropout 0.5"),
    ("cv03_wd1e-3", "cv", dict(weight_decay=1e-3), "Weight decay 1e-3"),
    ("cv04_wd1e-2", "cv", dict(weight_decay=1e-2), "Weight decay 1e-2"),
    ("cv05_wd1e-1", "cv", dict(weight_decay=1e-1), "Weight decay 1e-1"),
    ("cv06_cap256_128", "cv", _cv06, "Capas [256,128], wd 0.01"),
    ("cv07_cap128_64", "cv", dict(_cv06, capas=[128, 64]), "Capas [128,64]"),
    ("cv08_lr0.001", "cv", dict(_cv06, lr=0.001), "Learning rate 0.001"),
    ("cv09_lr0.03", "cv", dict(_cv06, lr=0.03), "Learning rate 0.03"),
    ("cv10_batchnorm", "cv", dict(_cv06, batchnorm=True), "Batch normalization"),
    # --- Fase 3: data augmentation por desplazamiento ---
    ("cv11_aug_desplazamiento3", "cv", dict(_cv06, aug_shift=3), "Desplazamiento ±3 px"),
    ("cv12_aug_desplazamiento5", "cv", _cv12, "Desplazamiento ±5 px"),
    ("cv13_aug_desplazamiento8", "cv", dict(_cv06, aug_shift=8), "Desplazamiento ±8 px"),
    ("cv14_aug5_200epocas", "cv", dict(_cv12, epocas=200), "±5 px, 200 épocas"),
    ("cv15_aug5_ruido10", "cv", dict(_cv12, aug_ruido=10), "±5 px + ruido gaussiano"),
    ("cv16_aug5_volteo", "cv", dict(_cv12, aug_volteo=0.5), "±5 px + volteo horizontal"),
    ("cv17_aug5_rot5", "cv", dict(_cv12, aug_rot=5), "±5 px + rotación ±5°"),
    ("cv18_aug5_wd0.03", "cv", dict(_cv12, weight_decay=0.03), "±5 px, wd 0.03"),
    ("cv19_aug5_wd0.003", "cv", dict(_cv12, weight_decay=0.003), "±5 px, wd 0.003"),
    ("cv20_aug5_dropout0.1", "cv", dict(_cv12, dropout=0.1), "±5 px, dropout 0.1"),
    ("cv21_aug5_3capas", "cv", dict(_cv12, capas=[256, 128, 64]), "±5 px, 3 capas"),
    ("cv22_aug5_1capa256", "cv", dict(_cv12, capas=[256]), "±5 px, 1 capa"),
    # --- Fase 4: batch norm con augmentation, lr ---
    ("cv23_aug5_batchnorm", "cv", _cv23, "±5 px + batch norm"),
    ("cv24_bn_aug8", "cv", dict(_cv23, aug_shift=8), "Batch norm + ±8 px"),
    ("cv25_bn_lr0.03", "cv", dict(_cv23, lr=0.03), "Batch norm, lr 0.03"),
    # --- Confirmación con OTRA partición de los folds (folds_semilla=1) ---
    ("cv26_conf_cv23_folds1", "cv", dict(_cv23, folds_semilla=1), "cv23 con otra partición"),
    ("cv27_conf_cv12_folds1", "cv", dict(_cv12, folds_semilla=1), "cv12 con otra partición"),
    ("cv28_conf_cv06_folds1", "cv", dict(_cv06, folds_semilla=1), "cv06 con otra partición"),
    # --- Fase 5: scheduler, normalización, épocas, batch size, anchura, zoom ---
    ("cv29_multisteplr", "cv", _cv29, "MultiStepLR: lr x0.1 en épocas 70 y 90"),
    ("cv30_conf_cv29_folds1", "cv", dict(_cv29, folds_semilla=1), "cv29 con otra partición"),
    ("cv31_norm_por_foto", "cv", dict(_cv29, norm_foto=True), "Normalización por foto"),
    ("cv32_sched150ep", "cv", dict(_cv29, epocas=150, lr_hitos=[105, 135]), "150 épocas con scheduler"),
    ("cv33_batch16", "cv", _cv33, "Batch size 16  <- MODELO FINAL"),
    ("cv34_batch8", "cv", dict(_cv29, batch=8), "Batch size 8"),
    ("cv35_conf_cv33_folds1", "cv", dict(_cv33, folds_semilla=1), "cv33 con otra partición"),
    ("cv36_ancho512_256", "cv", dict(_cv33, capas=[512, 256]), "Capas [512,256]"),
    ("cv37_zoom10", "cv", dict(_cv33, aug_zoom=0.1), "Zoom ±10 %"),
    # --- Fase 6: tras ver el checkpoint 1 (28/12) ---
    ("cv38_norm_pixel", "cv", dict(_cv33, norm_pixel=True), "cv33 con estandarización por píxel"),
    ("cv39_conf_cv38_folds1", "cv", dict(_cv33, norm_pixel=True, folds_semilla=1), "cv38 con otra partición"),
    ("cv40_labelsmooth0.1", "cv", dict(_cv33, label_smoothing=0.1), "cv33 + label smoothing 0.1"),
    ("cv41_labelsmooth0.05", "cv", dict(_cv33, label_smoothing=0.05), "cv33 + label smoothing 0.05"),
    # --- Fase 7: más ajustes sobre cv33 tras el checkpoint 1 ---
    ("cv42_wd0.02", "cv", dict(_cv33, weight_decay=0.02), "cv33 con weight decay 0.02"),
    ("cv43_wd0.005", "cv", dict(_cv33, weight_decay=0.005), "cv33 con weight decay 0.005"),
    ("cv44_3capas_bn", "cv", dict(_cv33, capas=[512, 256, 128]), "cv33 con 3 capas [512,256,128]"),
    ("cv45_dropout0.2", "cv", dict(_cv33, dropout=0.2), "cv33 + dropout 0.2 (con batch norm)"),
    ("cv46_shift6", "cv", dict(_cv33, aug_shift=6), "cv33 con desplazamiento ±6"),
    ("cv47_lr0.02", "cv", dict(_cv33, lr=0.02), "cv33 con lr 0.02"),
    ("cv48_borrado0.5", "cv", dict(_cv33, aug_borrado=0.5), "cv33 + borrado aleatorio de un rectángulo (p=0.5)"),
    ("cv49_200ep", "cv", dict(_cv33, epocas=200, lr_hitos=[140, 180]), "cv33 con 200 épocas (hitos 140 y 180)"),
    # --- Fase 8: bajar el weight decay (cv43 mejoró M2) ---
    ("cv50_wd0.003", "cv", dict(_cv33, weight_decay=0.003), "cv33 con weight decay 0.003"),
    ("cv51_wd0.002", "cv", dict(_cv33, weight_decay=0.002), "cv33 con weight decay 0.002"),
    ("cv52_wd0.001", "cv", dict(_cv33, weight_decay=0.001), "cv33 con weight decay 0.001"),
    ("cv53_conf_wd0.005_folds1", "cv", dict(_cv33, weight_decay=0.005, folds_semilla=1), "cv43 con otra partición"),
    # --- Fase 9: sobre cv33 con weight decay 0.003 (_w3), buscando mejorar M1 y M2 a la vez ---
    ("cv54_w3_ancho512_256", "cv", dict(_w3, capas=[512, 256]), "wd 0.003 + capas [512,256]"),
    ("cv55_w3_shift6", "cv", dict(_w3, aug_shift=6), "wd 0.003 + desplazamiento ±6"),
    ("cv56_w3_dropout0.1", "cv", dict(_w3, dropout=0.1), "wd 0.003 + dropout 0.1"),
    ("cv57_w3_lr0.02", "cv", dict(_w3, lr=0.02), "wd 0.003 + lr 0.02"),
    ("cv58_w3_rot3_zoom5", "cv", dict(_w3, aug_rot=3, aug_zoom=0.05), "wd 0.003 + rotación ±3° + zoom ±5 %"),
    ("cv59_w3_150ep", "cv", dict(_w3, epocas=150, lr_hitos=[105, 135]), "wd 0.003 + 150 épocas"),
    ("cv60_w3_batch32", "cv", dict(_w3, batch=32), "wd 0.003 + batch 32"),
    ("cv61_w3_capas128_64", "cv", dict(_w3, capas=[128, 64]), "wd 0.003 + capas [128,64]"),
    ("cv62_w3_momentum0.95", "cv", dict(_w3, momentum=0.95), "wd 0.003 + momentum 0.95"),
    # --- Fase 10: augmentation de brillo y contraste (las fotos originales varían mucho en iluminación) ---
    ("cv63_brillo30", "cv", dict(_cv33, aug_brillo=30), "cv33 + brillo ±30"),
    ("cv64_contraste0.3", "cv", dict(_cv33, aug_contraste=0.3), "cv33 + contraste ±30 %"),
    ("cv65_brillo30_contraste0.3", "cv", dict(_cv33, aug_brillo=30, aug_contraste=0.3), "cv33 + brillo ±30 y contraste ±30 %"),
    ("cv66_brillo50_contraste0.5", "cv", dict(_cv33, aug_brillo=50, aug_contraste=0.5), "cv33 + brillo ±50 y contraste ±50 %"),
    ("cv67_brillo20_contraste0.2", "cv", dict(_cv33, aug_brillo=20, aug_contraste=0.2), "cv33 + brillo ±20 y contraste ±20 %"),
    ("cv68_w3_brillo30_contraste0.3", "cv", dict(_w3, aug_brillo=30, aug_contraste=0.3), "wd 0.003 + brillo ±30 y contraste ±30 %"),
    ("cv69_w3_brillo50_contraste0.5", "cv", dict(_w3, aug_brillo=50, aug_contraste=0.5), "wd 0.003 + brillo ±50 y contraste ±50 %"),
]
NOMBRE_FINAL = "cv33_batch16"
RAPIDO = ["exp01_base", "cv01_base", "cv06_cap256_128", "cv12_aug_desplazamiento5", "cv23_aug5_batchnorm",
          "cv29_multisteplr", "cv33_batch16", "cv35_conf_cv33_folds1"]


def config(cambios):
    cfg = dict(BASE)
    cfg.update(cambios)
    return cfg


# =====================================================================================
# 5. EJECUTAR UN EXPERIMENTO (log por época, curvas y fila de la tabla)
# =====================================================================================
def ejecutar(nombre, tipo, cambios, nota, X, Y, salida):
    cfg = config(cambios)
    t0 = time.time()
    resultados, historias = [], []
    if tipo == "holdout":       # un único reparto 160/80 estratificado, semilla 0
        X_tr, X_va, Y_tr, Y_va = train_test_split(X, Y, test_size=1 / 3, stratify=Y, random_state=0)
        modelo, hist = entrenar(cfg, X_tr, Y_tr, X_va, Y_va, 0)
        acc, top3, M1, M2 = metricas(modelo, X_va, Y_va)
        resultados.append([hist[-1, 1], acc, top3, M1, M2])
        historias.append(hist)
    else:                        # validación cruzada estratificada: folds x semillas
        skf = StratifiedKFold(n_splits=cfg["folds"], shuffle=True, random_state=cfg["folds_semilla"])
        for semilla in cfg["semillas"]:
            for k, (tr, va) in enumerate(skf.split(X, Y)):
                modelo, hist = entrenar(cfg, X[tr], Y[tr], X[va], Y[va], semilla * 100 + k)
                acc, top3, M1, M2 = metricas(modelo, X[va], Y[va])
                resultados.append([hist[-1, 1], acc, top3, M1, M2])
                historias.append(hist)
    segundos = time.time() - t0
    R = np.array(resultados)
    m, d = R.mean(0), R.std(0)

    H = np.array(historias)
    Hm, Hs = H.mean(0), H.std(0)
    with open(salida / "logs" / f"{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoca", "train_loss", "train_acc", "val_loss", "val_loss_std", "val_acc", "val_acc_std"])
        for e in range(len(Hm)):
            w.writerow([e, Hm[e, 0], Hm[e, 1], Hm[e, 2], Hs[e, 2], Hm[e, 3], Hs[e, 3]])
    ep = np.arange(len(Hm))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, Hm[:, 0], label="train"); ax[0].plot(ep, Hm[:, 2], label="validación")
    ax[0].fill_between(ep, Hm[:, 2] - Hs[:, 2], Hm[:, 2] + Hs[:, 2], alpha=0.2, color="tab:orange")
    ax[0].set_title("Pérdida (media)"); ax[0].set_xlabel("época"); ax[0].legend()
    ax[1].plot(ep, Hm[:, 1], label="train"); ax[1].plot(ep, Hm[:, 3], label="validación")
    ax[1].fill_between(ep, Hm[:, 3] - Hs[:, 3], Hm[:, 3] + Hs[:, 3], alpha=0.2, color="tab:orange")
    ax[1].set_title("Accuracy (media)"); ax[1].set_xlabel("época"); ax[1].legend()
    fig.suptitle(f"{nombre}  ({'reparto único 160/80' if tipo == 'holdout' else 'validación cruzada'})")
    plt.tight_layout(); plt.savefig(salida / "curvas" / f"{nombre}.png", dpi=110); plt.close(fig)

    fila = dict(nombre=nombre, tipo=tipo, capas=json.dumps(cfg["capas"]), dropout=cfg["dropout"],
                batchnorm=cfg["batchnorm"], aug_shift=cfg["aug_shift"], aug_ruido=cfg["aug_ruido"],
                aug_volteo=cfg["aug_volteo"], aug_rot=cfg["aug_rot"], aug_zoom=cfg["aug_zoom"],
                norm_foto=cfg["norm_foto"], norm_pixel=cfg["norm_pixel"], label_smoothing=cfg["label_smoothing"], aug_borrado=cfg["aug_borrado"], aug_brillo=cfg["aug_brillo"], aug_contraste=cfg["aug_contraste"], weight_decay=cfg["weight_decay"], lr=cfg["lr"],
                lr_hitos=json.dumps(cfg["lr_hitos"]), batch=cfg["batch"], epocas=cfg["epocas"],
                folds_semilla=cfg["folds_semilla"] if tipo == "cv" else "",
                train_acc=round(m[0], 4), val_acc=round(m[1], 4), val_acc_std=round(d[1], 4),
                val_top3=round(m[2], 4), M1=round(m[3], 4), M1_std=round(d[3], 4),
                M2=round(m[4], 4), M2_std=round(d[4], 4), segundos=round(segundos), notas=nota)
    return fila


def guardar_tabla(filas, salida):
    """La tabla ACUMULA: conserva lo ya escrito y sustituye/añade las filas de esta ejecución."""
    ruta = salida / "tabla_experimentos.csv"
    previas = []
    if ruta.exists():
        with open(ruta, encoding="utf-8") as f:
            previas = list(csv.DictReader(f))
    fusion = {r["nombre"]: r for r in previas}
    for fila in filas:
        fusion[fila["nombre"]] = fila
    campos = list(previas[0].keys()) if previas else []
    for fila in filas:
        campos += [k for k in fila if k not in campos]
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, restval="")
        w.writeheader()
        w.writerows(fusion.values())


def figura_resumen(filas, salida):
    """Dispersión M1 (acierto) frente a M2 (calibración) de todos los experimentos con validación cruzada."""
    cv = [f for f in filas if f["tipo"] == "cv"]
    if not cv:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    for f in cv:
        p1 = f["folds_semilla"] == 1
        ax.scatter(f["M2"], f["M1"], c="tab:red" if p1 else "tab:blue", s=30)
        ax.annotate(f["nombre"].split("_")[0], (f["M2"], f["M1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.scatter([], [], c="tab:blue", label="partición de folds 0"); ax.scatter([], [], c="tab:red", label="partición de folds 1 (confirmación)")
    ax.set_xlabel("M2 = NLL (menor es mejor)"); ax.set_ylabel("M1 = 0.7·acc + 0.3·top3 (mayor es mejor)")
    ax.set_xlim(right=min(1.0, max(f["M2"] for f in cv) + 0.05))
    ax.set_title("Experimentos con validación cruzada: la esquina superior izquierda es la mejor")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(salida / "figuras" / "resumen_experimentos.png", dpi=130); plt.close(fig)


def comparar_con_registro(filas):
    """Si existe el registro original (registro/*.csv), compara M1 y M2 reproducidos con los originales."""
    originales = {}
    for nombre_csv in ["experimentos.csv", "experimentos_cv.csv"]:
        ruta = CARPETA / "registro" / nombre_csv
        if ruta.exists():
            with open(ruta, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    originales[r["nombre"]] = r
    difs = []
    for f in filas:
        o = originales.get(f["nombre"])
        if o:
            difs.append((f["nombre"], abs(f["M1"] - float(o["M1"])), abs(f["M2"] - float(o["M2"]))))
    if difs:
        print(f"\nComparación con el registro original ({len(difs)} experimentos):")
        print(f"  diferencia máxima en M1: {max(d[1] for d in difs):.4f}   en M2: {max(d[2] for d in difs):.4f}")
        malos = [d for d in difs if d[1] > 0.005 or d[2] > 0.005]
        print("  todos coinciden (diferencias < 0.005)" if not malos else f"  con diferencias: {[d[0] for d in malos]}")


# =====================================================================================
# 6. FIGURAS DE EXPLORACIÓN DE LOS DATOS
# =====================================================================================
def figuras_datos(X, Y, salida):
    print(f"Datos: {X.shape[0]} fotos de {X.shape[1]} píxeles (80 alto x 70 ancho), {len(np.unique(Y))} personas, "
          f"{np.unique(np.bincount(Y))[0]} fotos por persona; valores {int(X.min())}..{int(X.max())}, "
          f"media {X.mean() / 255:.3f}, desviación {X.std() / 255:.3f} (sobre 0..1)")
    orden = np.argsort(Y, kind="stable")
    fig, ejes = plt.subplots(15, 16, figsize=(16, 10))
    for k, ax in zip(orden, ejes.ravel()):
        ax.imshow(X[k].reshape(80, 70), cmap="gray"); ax.set_title(str(Y[k]), fontsize=6); ax.axis("off")
    plt.tight_layout(); plt.savefig(salida / "figuras" / "dataset_completo.png", dpi=150); plt.close(fig)

    torch.manual_seed(0); np.random.seed(0)                 # ejemplos de augmentation (desplazamiento ±5)
    xb = torch.from_numpy(X[[0, 40, 80, 120]])
    cfg = config(_cv33)
    ejemplos = [xb] + [aumentar(xb, cfg) for _ in range(3)]
    fig, ax = plt.subplots(4, 4, figsize=(8, 9))
    for i, lote in enumerate(ejemplos):
        for j in range(4):
            ax[i, j].imshow(lote[j].reshape(80, 70).numpy(), cmap="gray"); ax[i, j].axis("off")
        ax[i, 0].set_title("originales" if i == 0 else f"desplazadas ±5 px ({i})", fontsize=8, loc="left")
    plt.tight_layout(); plt.savefig(salida / "figuras" / "ejemplos_augmentation.png", dpi=110); plt.close(fig)


# =====================================================================================
# 7. MODELO FINAL: entrenar con las 240 fotos, guardar pesos, exportar a ONNX y validar
# =====================================================================================
def modelo_final(X, Y, salida):
    cfg = config(_cv33)
    print("\n=== MODELO FINAL (cv33) ===")
    print("Configuración:", {k: cfg[k] for k in ["capas", "batchnorm", "dropout", "weight_decay", "lr", "lr_hitos",
                                                  "batch", "epocas", "aug_shift"]})
    t0 = time.time()
    modelo, hist = entrenar(cfg, X, Y, None, None, 0)       # semilla fija 0, las 240 fotos
    print(f"Entrenado en {time.time() - t0:.0f} s | train loss {hist[-1, 0]:.4f} | train acc {hist[-1, 1]:.3f}")
    modelo.eval()
    (CARPETA / "modelos").mkdir(exist_ok=True)
    ruta_pt = CARPETA / "modelos" / "modelo_final.pt"
    torch.save({"state": modelo.state_dict(), "config": cfg}, ruta_pt)    # torch.save de los mejores pesos
    print("Pesos guardados en", ruta_pt.relative_to(CARPETA))

    # --- Exportar a ONNX: entrada n x 5600 píxeles tal cual; salida n x 40 probabilidades ---
    carpeta_entrega = CARPETA / "entrega"
    carpeta_entrega.mkdir(exist_ok=True)
    ruta_onnx, ruta_zip = carpeta_entrega / "modelo.onnx", carpeta_entrega / "modelo.zip"
    torch.onnx.export(modelo, torch.zeros(2, 5600), str(ruta_onnx), input_names=["X"],
                      output_names=["probabilidades"], dynamic_axes={"X": {0: "n"}, "probabilidades": {0: "n"}},
                      dynamo=False)
    with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:      # ZIP con SOLO modelo.onnx
        z.write(ruta_onnx, arcname="modelo.onnx")
    print("Contenido del ZIP:", zipfile.ZipFile(ruta_zip).namelist())

    # --- Validación del formato con onnxruntime (sin PyTorch) ---
    import onnxruntime as ort
    sesion = ort.InferenceSession(str(ruta_onnx))
    nombre_entrada = sesion.get_inputs()[0].name
    P = sesion.run(None, {nombre_entrada: X.astype(np.float32)})[0]
    with torch.no_grad():
        P_torch = modelo(torch.from_numpy(X)).numpy()
    assert P.shape == (len(X), N_CLASES), f"forma incorrecta: {P.shape}"
    assert np.isfinite(P).all(), "hay NaN o infinitos"
    assert (P > 0).all() and (P <= 1).all(), "hay probabilidades 0 o fuera de (0,1]"
    assert np.allclose(P.sum(1), 1, atol=1e-5), "alguna fila no suma 1"
    for n in (1, 7):                                                    # otros tamaños de lote
        assert sesion.run(None, {nombre_entrada: X[:n].astype(np.float32)})[0].shape == (n, N_CLASES)
    print(f"ONNX OK: forma {P.shape} | prob. mínima {P.min():.2e} | máx. desvío de la suma a 1: "
          f"{np.abs(P.sum(1) - 1).max():.1e} | diferencia con PyTorch: {np.abs(P - P_torch).max():.1e}")
    acc = (P.argmax(1) == Y).mean()
    print(f"(Solo comprobación, incluye fotos de entrenamiento) accuracy {acc:.3f}")
    print("Entrega lista:", ruta_zip.relative_to(CARPETA), "(súbela a Codabench y el .onnx a Canvas)")


# =====================================================================================
# 8. PROGRAMA PRINCIPAL
# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description="Reproduce todas las tablas, gráficas, el modelo final y el ONNX.")
    ap.add_argument("--rapido", action="store_true", help="solo los experimentos clave y el modelo final")
    ap.add_argument("--solo-final", action="store_true", help="solo el modelo final y el ONNX (sin experimentos)")
    ap.add_argument("--experimentos", nargs="+", help="nombres de los experimentos a ejecutar")
    ap.add_argument("--salida", default="resultados", help="carpeta de resultados (por defecto: resultados)")
    args = ap.parse_args()

    for ruta in ["X_train.npz", "Y_train.npz"]:
        if not (CARPETA / ruta).exists():
            sys.exit(f"Falta {ruta} en {CARPETA}")
    X = np.load(CARPETA / "X_train.npz")["X"].astype(np.float32)     # píxeles 0..255
    Y = np.load(CARPETA / "Y_train.npz")["Y"]
    salida = CARPETA / args.salida
    for sub in ["logs", "curvas", "figuras"]:
        (salida / sub).mkdir(parents=True, exist_ok=True)

    figuras_datos(X, Y, salida)

    if args.solo_final:
        elegidos = []
    elif args.experimentos:
        nombres = {e[0] for e in EXPERIMENTOS}
        malos = [n for n in args.experimentos if n not in nombres]
        if malos:
            sys.exit(f"Experimentos desconocidos: {malos}")
        elegidos = [e for e in EXPERIMENTOS if e[0] in args.experimentos]
    elif args.rapido:
        elegidos = [e for e in EXPERIMENTOS if e[0] in RAPIDO]
    else:
        elegidos = EXPERIMENTOS

    filas = []
    t_total = time.time()
    for i, (nombre, tipo, cambios, nota) in enumerate(elegidos, 1):
        t0 = time.time()
        fila = ejecutar(nombre, tipo, cambios, nota, X, Y, salida)
        filas.append(fila)
        guardar_tabla(filas, salida)
        print(f"[{i:2d}/{len(elegidos)}] {nombre:26s} acc {fila['val_acc']:.3f} | M1 {fila['M1']:.4f} ± {fila['M1_std']:.3f}"
              f" | M2 {fila['M2']:.4f} ± {fila['M2_std']:.3f} | {time.time() - t0:.0f} s", flush=True)
    if filas:
        figura_resumen(filas, salida)
        comparar_con_registro(filas)
        print(f"\nTabla completa en {salida.name}/tabla_experimentos.csv | curvas en {salida.name}/curvas/ | "
              f"figuras en {salida.name}/figuras/ ({(time.time() - t_total) / 60:.1f} min)")

    modelo_final(X, Y, salida)


if __name__ == "__main__":
    main()
