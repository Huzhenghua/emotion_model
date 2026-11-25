import torch, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

OUT = '/workspace/transfer_3cond'
none = {L: torch.load(f'{OUT}/none_L{L}.pt').float().numpy() for L in [24, 27]}

print('==== TRANSFER SUMMARY (binary: cond vs none) ====')
for L in [24, 27]:
    for cond in ['old', 'v2']:
        o = torch.load(f'{OUT}/{cond}_L{L}.pt').float().numpy()
        X = np.concatenate([none[L], o]); y = np.array([0]*500 + [1]*500)
        auc = cross_val_score(LogisticRegression(max_iter=1000), X, y,
                              cv=5, scoring='roc_auc')
        print(f'L{L}  {cond:>4} vs none: AUC = {auc.mean():.3f} ± {auc.std():.3f}')
print('DONE')
