"""Exploración inicial. Genera results/explore_*.png"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_train, H, W, set_seed

set_seed(0)
X, y = load_train()
print("X", X.shape, "| y", y.shape, "| clases", len(np.unique(y)), "| imgs/clase", np.bincount(y).min(), "-", np.bincount(y).max())
print("primeras etiquetas (¡no están barajadas!):", y[:20])

idx = np.random.choice(len(X), 24, replace=False)
fig, ax = plt.subplots(3, 8, figsize=(16, 7))
for a, i in zip(ax.ravel(), idx):
    a.imshow(X[i].reshape(H, W), cmap="gray"); a.set_title(f"clase {y[i]}"); a.axis("off")
plt.tight_layout(); plt.savefig("results/explore_mosaico.png", dpi=100)

c = y[0]; imgs = X[y == c]
fig, ax = plt.subplots(1, len(imgs), figsize=(2.2 * len(imgs), 3))
for a, im in zip(ax, imgs):
    a.imshow(im.reshape(H, W), cmap="gray"); a.axis("off")
plt.suptitle(f"Imágenes de la clase {c}"); plt.savefig("results/explore_una_clase.png", dpi=100)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(X.ravel(), bins=50); ax[0].set_title("Histograma de píxeles")
ax[1].imshow(X.mean(0).reshape(H, W), cmap="gray"); ax[1].set_title("Imagen media")
plt.savefig("results/explore_stats.png", dpi=100)
print("figuras guardadas en results/")
