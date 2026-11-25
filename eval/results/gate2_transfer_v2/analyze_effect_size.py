# /workspace/analyze_effect_size.py
import torch, numpy as np
OUT = '/workspace/transfer_3cond'
print('==== EFFECT SIZE (magnitude-sensitive) ====')
print('expected: old ~0.004 (体检反推), v2 ~0.74 (主实验口径)')
for L in [24, 27]:
    n = torch.load(f'{OUT}/none_L{L}.pt').float()
    base = n.mean(0).norm()
    n_std = n.std(0).mean()
    for cond in ['old', 'v2']:
        o = torch.load(f'{OUT}/{cond}_L{L}.pt').float()
        shift = (o.mean(0) - n.mean(0)).norm() / base          # 质心位移比
        diff = (o.mean(0) - n.mean(0)); diff = diff / diff.norm()
        po, pn = o @ diff, n @ diff                            # 沿位移方向的投影
        d_cohen = (po.mean() - pn.mean()) / (0.5 * (po.std() + pn.std()))
        print(f'L{L} {cond:>4} vs none: centroid ratio = {shift:.4f}   Cohen d = {d_cohen:.2f}')
print('DONE')
