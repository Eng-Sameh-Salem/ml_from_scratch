import numpy as np

def accuracy_score(y_true, y_pred):
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))

def precision_recall_f1(y_true, y_pred, pos_label=1):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = np.sum((y_true==pos_label) & (y_pred==pos_label))
    fp = np.sum((y_true!=pos_label) & (y_pred==pos_label))
    fn = np.sum((y_true==pos_label) & (y_pred!=pos_label))
    precision = tp / (tp+fp+1e-12)
    recall = tp / (tp+fn+1e-12)
    f1 = 2*precision*recall/(precision+recall+1e-12)
    return precision, recall, f1

def confusion_matrix(y_true, y_pred, labels=None):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    labels = labels if labels is not None else np.unique(np.r_[y_true, y_pred])
    m = len(labels)
    cm = np.zeros((m, m), dtype=int)
    for i, lt in enumerate(labels):
        for j, lp in enumerate(labels):
            cm[i, j] = np.sum((y_true==lt) & (y_pred==lp))
    return cm, labels

def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return np.mean((y_true - y_pred)**2)

def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - y_true.mean())**2) + 1e-12
    return 1 - ss_res/ss_tot

def roc_auc_score(y_true, y_scores):
    # Trapezoidal AUC for binary labels (0/1)
    y_true = np.asarray(y_true); y_scores = np.asarray(y_scores)
    order = np.argsort(-y_scores)
    y_true = y_true[order]; y_scores = y_scores[order]
    tps = np.cumsum(y_true==1)
    fps = np.cumsum(y_true==0)
    tpr = tps / (tps[-1] if tps[-1]>0 else 1)
    fpr = fps / (fps[-1] if fps[-1]>0 else 1)
    # integrate
    auc = np.trapz(tpr, fpr)
    return auc