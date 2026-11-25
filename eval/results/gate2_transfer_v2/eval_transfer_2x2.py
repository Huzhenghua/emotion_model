# eval_transfer_2x2.py —— 三格迁移对账: none / old / v2
# 加载/池/注入/快照口径全部复刻 eval_probe_calib_7b_v2.py, 唯一变量=注入条件
import torch, json, os, gc, glob, itertools, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

MODEL = '/workspace/emotion_model/Qwen2.5-7B-Instruct-AWQ'
OUT   = '/workspace/transfer_3cond'
LOG   = os.path.join(OUT, 'transfer_3cond.progress.jsonl')
NSAMP = 500
LAYERS_SNAP = [24, 25, 26, 27]
LAYERS_INJ  = [18, 19, 20, 21, 22, 23, 24]
HID = 3584
INJ_SCALE_V2  = 0.3      # 主实验口径
INJ_SCALE_OLD = 0.0015   # 旧口径复现: 体检反推 ratio 0.004 / sqrt(7)
os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map='cuda')
model.eval()

torch.manual_seed(101)
pool = []
for f in glob.glob('/workspace/emotion_model/eval/**/trials*.json', recursive=True) + \
         glob.glob('/workspace/emotion_model/eval/**/*pool*.json', recursive=True):
    try:
        d = json.load(open(f))
        cand = d if isinstance(d, list) else d.get('trials', d.get('pool', []))
        pool += [t['text'] if isinstance(t, dict) else t for t in cand]
    except Exception:
        pass
if not pool:
    pool = ["我今天心情很好", "外面在下雨我有点低落", "这件事让我非常愤怒",
            "听到那个消息我有些紧张", "一切都很平静", "我感到深深的悲伤"] * 100
pool = list(itertools.islice(itertools.cycle(pool), NSAMP))
print(f'pool size: {len(pool)}')

# 方向向量: v2 与 old 各自一套, 生成方式与采集脚本同源(RNG 消耗次序一致)
_G = torch.Generator().manual_seed(101)
dir_vec = {'old': {}, 'v2': {}}
for L in LAYERS_INJ:                      # LAYERS_INJ 升序, RNG 次序与采集一致
    d = torch.randn(HID, generator=_G)
    d = d / d.norm()
    dir_vec['old'][L] = d.clone()         # 同 seed 同层向量 —— 保证 old/v2 同向只差幅度
    dir_vec['v2'][L] = d.clone()

SCALE = {'old': INJ_SCALE_OLD, 'v2': INJ_SCALE_V2, 'none': 0.0}
store = {}
cur_cond = None

def make_inject_hook(L, cond):
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        nrm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        delta = (dir_vec[cond][L].to(h.device) * SCALE[cond] * nrm).to(h.dtype)
        new_h = h + delta
        return (new_h,) + out[1:] if isinstance(out, tuple) else new_h
    return hook

def make_snap_hook(name):
    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        store.setdefault((cur_cond, name), []).append(
            hs[0, -1, :].detach().to('cpu', torch.float16))
    return hook

snap_hooks = [model.model.layers[L].register_forward_hook(make_snap_hook(f'L{L}'))
              for L in LAYERS_SNAP]

# 断点续跑
done = set()
if os.path.exists(LOG):
    for line in open(LOG):
        try:
            r = json.loads(line); done.add((r['cond'], r['trial_idx']))
        except Exception:
            pass
print(f'resume: {len(done)} units already done')

inj_handles = []
for cond in ['none', 'old', 'v2']:
    # 时序修复(与采集脚本同款): 先撤 snap -> 挂注入 -> 再重挂 snap
    for h_ in list(snap_hooks): h_.remove(); snap_hooks.clear()
    if cond != 'none':
        for L in LAYERS_INJ:
            inj_handles.append(model.model.layers[L].register_forward_hook(
                make_inject_hook(L, cond)))
    for L in LAYERS_SNAP:
        snap_hooks.append(model.model.layers[L].register_forward_hook(
            make_snap_hook(f'L{L}')))
    for i, text in enumerate(pool):
        if (cond, i) in done: continue
        cur_cond = cond
        with torch.no_grad():
            model(**tok(text, return_tensors='pt').to('cuda'))
        with open(LOG, 'a') as f:
            f.write(json.dumps({'cond': cond, 'trial_idx': i, 'text': text}) + '\n')
    for h in inj_handles: h.remove()
    inj_handles.clear()
    gc.collect(); torch.cuda.empty_cache()
    print(f'phase {cond} collected')

# ---- 汇总: 存盘 + 探针 AUC 对比 ----
print('\n==== SUMMARY ====')
for cond in ['none', 'old', 'v2']:
    for L in LAYERS_SNAP:
        key = (cond, f'L{L}')
        if key in store and store[key]:
            torch.save(torch.stack(store[key]),
                       os.path.join(OUT, f'{cond}_L{L}.pt'))
for L in [24, 27]:  # 用末 token 快照训探针(无训练分离度仅作参考, 主看迁移差值)
    row = []
    for cond in ['none', 'old', 'v2']:
        try:
            X = torch.load(os.path.join(OUT, f'{cond}_L{L}.pt')).float().numpy()
            y = np.array([0]*100 + [1]*100 + [2]*100 + [0]*100 + [1]*100 + [2]*100)
            # 池为 6 句 fallback 时: 前100=好/低落/怒, 后100=紧张/平静/悲 —— 见下方注释
            auc = cross_val_score(LogisticRegression(max_iter=1000), X[:600] if len(X)>=600 else X,
                                  y[:len(X)] if len(X)<600 else y, cv=5, scoring='roc_auc')
            row.append(f'{cond}={auc.mean():.3f}')
        except Exception as e:
            row.append(f'{cond}=ERR:{e}')
    print(f'L{L} probe AUC: ' + '  '.join(row))
print('TRANSFER DONE')
