"""Modelo final: entrenar con las 240 imágenes (varias semillas = ensemble) y predecir el test.

  python src/final.py train --hidden 512 256 --dropout 0.5 --wd 1e-3 --epochs 100 --n-models 5
  python src/final.py predict --test data/X_test.npz --group 1 [--temperature 1.0]

`train` guarda models/final_<i>.pt (pesos + config + estadísticos de normalización).
`predict` carga los modelos, promedia probabilidades, valida el formato y escribe predictions_group_<n>.npz
"""
import argparse, glob
import numpy as np, torch, torch.nn as nn
from common import load_train, load_test, fit_standardizer, apply_standardizer, set_seed, to_probs, save_predictions
from models import MLP

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "predict"])
p.add_argument("--hidden", type=int, nargs="+", default=[512, 256])
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--batchnorm", action="store_true")
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--momentum", type=float, default=0.9)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--n-models", type=int, default=5)
p.add_argument("--test", default="data/X_test.npz")
p.add_argument("--group", type=int, default=1)
p.add_argument("--temperature", type=float, default=1.0)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

if a.cmd == "train":
    X, y = load_train()
    stats = fit_standardizer(X)
    Xt = torch.from_numpy(apply_standardizer(X, stats)).to(dev); yt = torch.from_numpy(y).to(dev)
    for m in range(a.n_models):
        set_seed(1000 + m)
        cfg = dict(hidden=tuple(a.hidden), dropout=a.dropout, batchnorm=a.batchnorm)
        model = MLP(5600, cfg["hidden"], 40, a.dropout, a.batchnorm).to(dev)
        opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum, weight_decay=a.wd)
        lossf = nn.CrossEntropyLoss()
        for ep in range(a.epochs):
            model.train()
            perm = torch.randperm(len(Xt), device=dev)
            for i in range(0, len(perm), a.bs):
                idx = perm[i:i + a.bs]
                if len(idx) < 2 and a.batchnorm:
                    continue
                opt.zero_grad(); lossf(model(Xt[idx]), yt[idx]).backward(); opt.step()
        torch.save(dict(state=model.state_dict(), cfg=cfg, stats=stats), f"models/final_{m}.pt")
        print(f"guardado models/final_{m}.pt")
else:
    Xte = load_test(a.test)
    Ps = []
    for f in sorted(glob.glob("models/final_*.pt")):
        ck = torch.load(f, map_location=dev)
        model = MLP(5600, ck["cfg"]["hidden"], 40, ck["cfg"]["dropout"], ck["cfg"]["batchnorm"]).to(dev)
        model.load_state_dict(ck["state"]); model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(apply_standardizer(Xte, ck["stats"])).to(dev)).cpu().numpy()
        Ps.append(to_probs(logits, a.temperature))
    assert Ps, "no hay modelos en models/"
    P = np.mean(Ps, 0)
    print("guardado en", save_predictions(P, a.group), "| modelos:", len(Ps), "| forma:", P.shape)
