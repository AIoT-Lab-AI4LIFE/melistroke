import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, brier_score_loss

def calculate_metrics(y_true, y_prob):
    y_pred = (np.array(y_prob) > 0.5).astype(int)
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.5 
    
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)
    
    return {'Accuracy': acc, 'AUC': auc, 'F1': f1, 'Brier': brier}