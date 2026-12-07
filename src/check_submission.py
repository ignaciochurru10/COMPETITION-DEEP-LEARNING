"""Valida un fichero de predicciones: python src/check_submission.py predictions_group_1.npz [n_test]"""
import sys, numpy as np
from common import check_predictions
P = np.load(sys.argv[1])["Y"]
check_predictions(P, int(sys.argv[2]) if len(sys.argv) > 2 else None)
print("OK:", P.shape, "min prob", P.min(), "máx desvío suma", np.abs(P.sum(1) - 1).max())
