import torch, json, os, gc, glob, itertools
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = '/workspace/emotion_model/Qwen2.5-7B-Instruct-AWQ'
OUT   = '/workspace/probe_calib_7b_v2'
LOG   = os.path.join(OUT, 'calib_v2.progress.jsonl')
NSAMP = 500
LAYERS_SNAP = [24, 25, 26, 27]
LAYERS_INJ  = [18, 19, 20, 21, 22, 23, 24]
# INJ_SCALE 已弃用——幅度为主实验口径：0.3×逐token隐状态范数
HID = 3584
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

# 注入方向向量（随机单位向量占位——开跑前务必核对 eval_offset_7b.py 原始构造法）
_G = torch.Generator().manual_seed(101)
dir_vec = {}
for L in LAYERS_INJ:  # LAYERS_INJ 为升序 [18..24]，RNG 消耗次序与主实验一致
    d = torch.randn(HID, generator=_G)
    dir_vec[L] = d / d.norm()

# 输出端 forward_hook：逐 token delta = dir_vec * 0.3 * ||h||（主实验口径）
def make_inject_hook(L):
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        nrm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)   # 逐 token 范数
        delta = (dir_vec[L].to(h.device) * 0.3 * nrm).to(h.dtype)
        new_h = h + delta
        return (new_h,) + out[1:] if isinstance(out, tuple) else new_h
    return hook

store = {}
cur_cond = None
def make_snap_hook(name):
    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        store.setdefault((cur_cond, name), []).append(
            hs[0, -1, :].detach().to('cpu', torch.float16))
    return hook

snap_hooks = [model.model.layers[L].register_forward_hook(make_snap_hook(f'L{L}'))
              for L in LAYERS_SNAP]

done = set()
if os.path.exists(LOG):
    for line in open(LOG):
        try: r = json.loads(line); done.add((r['cond'], r['trial_idx']))
        except Exception: pass
print(f'resume: {len(done)} units already done')

offset_handles = []
for cond in ['baseline', 'offset']:
    if cond == 'offset':
        # 时序修复：forward_hook 按注册顺序链式执行，注入必须先于 snap 注册，
        # 否则同层快照（如 L24）抓到注入前激活 → 先撤 snap，挂注入，再重挂
        for h_ in list(snap_hooks):
            h_.remove()
        snap_hooks.clear()
        for L in LAYERS_INJ:
            offset_handles.append(model.model.layers[L].register_forward_hook(
                make_inject_hook(L)))
        for L in LAYERS_SNAP:  # 以脚本实际 snap 层列表变量为准（grep 确认后填）
            snap_hooks.append(model.model.layers[L].register_forward_hook(
                make_snap_hook(f'L{L}')))
    for i, text in enumerate(pool):
        if (cond, i) in done:
            continue
        cur_cond = cond
        with torch.no_grad():
            model(**tok(text, return_tensors='pt').to('cuda'))
        with open(LOG, 'a') as f:
            f.write(json.dumps({'cond': cond, 'trial_idx': i, 'text': text}) + '\n')
    for L in LAYERS_SNAP:
        key = (cond, f'L{L}')
        if key in store:
            torch.save(torch.stack(store[key]), os.path.join(OUT, f'{cond}_L{L}.pt'))
            print(f'saved {cond}_L{L}.pt x{len(store[key])}')

for h in offset_handles + snap_hooks: h.remove()
gc.collect(); torch.cuda.empty_cache()
print('CALIB DONE')
