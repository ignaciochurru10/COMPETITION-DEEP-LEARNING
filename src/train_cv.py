"""Validación cruzada estratificada de un MLP + registro del experimento.

Ejemplos:
  python src/train_cv.py --name base --hidden 512 256
  python src/train_cv.py --name drop05 --hidden 512 256 --dropout 0.5 --wd 1e-3
Cada ejecución añade una fila a results/experiments.csv y guarda curvas en results/<name>_curves.png
"""
import argparse, csv, os, time
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from common import load_train, fit_standardizer, apply_standardizer, set_seed, to_probs, m1_score, m2_nll
from models import MLP

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--hidden", type=int, nargs="+", default=[512, 256])
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--batchnorm", action="store_true")
p.add_argument("--act", default="relu")
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--momentum", type=float, default=0.9)
p.add_argument("--wd", type=float, default=0.0, help="weight decay (L2)")
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--folds", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--x", default="data/X_train.npz")
p.add_argument("--y", default="data/Y_train.npz")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
X, y = load_train(a.x, a.y)
skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
os.makedirs("results", exist_ok=True)

curves = []          # por fold: (train_loss, val_loss, val_acc) por época
final = []           # por fold: M1, acc, top3, NLL
oof_logits = np.zeros((len(X), 40), dtype=np.float32)

for k, (tr, va) in enumerate(skf.split(X, y)):
    set_seed(a.seed + k)
    stats = fit_standardizer(X[tr])
    Xtr = torch.from_numpy(apply_standardizer(X[tr], stats)).to(dev); ytr = torch.from_numpy(y[tr]).to(dev)
    Xva = torch.from_numpy(apply_standardizer(X[va], stats)).to(dev); yva = torch.from_numpy(y[va]).to(dev)

    model = MLP(5600, tuple(a.hidden), 40, a.dropout, a.batchnorm, a.act).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum, weight_decay=a.wd)
    lossf = nn.CrossEntropyLoss()
    hist = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tl, nb = 0.0, 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2 and a.batchnorm:
                continue
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), ytr[idx])
            loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        model.eval()
        with torch.no_grad():
            lv = model(Xva)
            hist.append((tl / nb, lossf(lv, yva).item(), (lv.argmax(1) == yva).float().mean().item()))
    curves.append(np.array(hist))
    oof_logits[va] = lv.cpu().numpy()
    P = to_probs(lv.cpu().numpy())
    m1, acc, acc3 = m1_score(P, y[va]); nll = m2_nll(P, y[va])
    final.append((m1, acc, acc3, nll))
    print(f"fold {k}: M1={m1:.3f} acc={acc:.3f} top3={acc3:.3f} NLL={nll:.3f}")

f = np.array(final)
mean, std = f.mean(0), f.std(0)
print(f"== {a.name}: M1={mean[0]:.3f}±{std[0]:.3f} acc={mean[1]:.3f} top3={mean[2]:.3f} NLL={mean[3]:.3f}±{std[3]:.3f}")
np.save(f"results/{a.name}_oof_logits.npy", oof_logits)   # útil para calibrar (temperature scaling)

# registro de experimentos
row = dict(name=a.name, hidden=a.hidden, dropout=a.dropout, batchnorm=a.batchnorm, act=a.act, lr=a.lr,
           momentum=a.momentum, wd=a.wd, epochs=a.epochs, bs=a.bs, folds=a.folds, seed=a.seed,
           M1=round(mean[0], 4), M1_std=round(std[0], 4), acc=round(mean[1], 4), top3=round(mean[2], 4),
           NLL=round(mean[3], 4), NLL_std=round(std[3], 4), time=time.strftime("%Y-%m-%d %H:%M"))
path = "results/experiments.csv"
new = not os.path.exists(path)
with open(path, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row)); 
    if new: w.writeheader()
    w.writerow(row)

# curvas de aprendizaje (media entre folds)
C = np.mean(curves, 0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(C[:, 0], label="train loss"); ax[0].plot(C[:, 1], label="val loss"); ax[0].set_xlabel("época"); ax[0].legend(); ax[0].set_title("Pérdida (CE)")
ax[1].plot(C[:, 2]); ax[1].set_xlabel("época"); ax[1].set_title("Accuracy validación")
plt.suptitle(a.name); plt.tight_layout(); plt.savefig(f"results/{a.name}_curves.png", dpi=100)
