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

    def __init__(self, capas, dropout, media, desv, batchnorm=False, norm_foto=False):
        super().__init__()
        self.norm_foto = norm_foto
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
        x = x / 255.0
        if self.norm_foto:      # normalización por foto: a cada foto se le resta su media y se divide por su desviación
            x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)
        else:                   # normalización global con la media y desviación del entrenamiento
            x = (x - self.media) / self.desv
        return self.red(x)

    def forward(self, x):
        """Para PREDECIR / EXPORTAR: devuelve probabilidades (cada fila suma 1, ninguna es 0)."""
        p = torch.softmax(self.logits(x), dim=1)
        return (p + EPS) / (1 + N_CLASES * EPS)
