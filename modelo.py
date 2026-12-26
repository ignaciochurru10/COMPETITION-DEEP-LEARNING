import torch
import torch.nn as nn

# Pequeño valor para que ninguna probabilidad sea exactamente 0 (si no, M2 = infinito)
EPS = 1e-6
N_CLASES = 40


class MLP(nn.Module):
    """MLP totalmente conectado.
    Recibe los píxeles TAL CUAL vienen en el fichero (0..255, vector de 5600).
    La normalización y el softmax van DENTRO del modelo, como exige el profesor.
    """

    def __init__(self, capas, dropout, media, desv, batchnorm=False):
        super().__init__()
        # media y desv se guardan con el modelo (no se entrenan)
        self.register_buffer("media", torch.tensor(float(media)))
        self.register_buffer("desv", torch.tensor(float(desv)))
        bloques, entrada = [], 5600
        for n in capas:
            bloques.append(nn.Linear(entrada, n))
            if batchnorm:
                bloques.append(nn.BatchNorm1d(n))   # normaliza las activaciones de la capa
            bloques.append(nn.ReLU())
            if dropout > 0:
                bloques.append(nn.Dropout(dropout))
            entrada = n
        bloques.append(nn.Linear(entrada, N_CLASES))
        self.red = nn.Sequential(*bloques)

    def logits(self, x):
        """Para ENTRENAR: devuelve los logits (la loss de PyTorch ya incluye el softmax)."""
        x = (x / 255.0 - self.media) / self.desv     # normalización dentro del modelo
        return self.red(x)

    def forward(self, x):
        """Para PREDECIR / EXPORTAR: devuelve probabilidades (cada fila suma 1, ninguna es 0)."""
        p = torch.softmax(self.logits(x), dim=1)
        return (p + EPS) / (1 + N_CLASES * EPS)
