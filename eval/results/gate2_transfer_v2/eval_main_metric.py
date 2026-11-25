# eval_main_metric.py —— 主任务指标格: 三条件情绪读出准确率(none/old/v2)
import torch, json, os, gc, itertools, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = '/workspace/emotion_model/Qwen2.5-7B-Instruct-AWQ'
OUT   = '/workspace/transfer_3cond'
NSAMP, HID = 500, 3584
LAYERS_INJ = [18,19,20,21,22,23,24]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'device = {DEV}')

# fallback 池 + 金标(与迁移脚本同序)
pool6 = ["我今天心情很好","外面在下雨我有点低落","这件事让我非常愤怒",
         "听到那个消息我有些紧张","一切都很平静","我感到深深的悲伤"]
gold6 = ["开心","悲伤","愤怒","紧张","平静","悲伤"]
pool = list(itertools.islice(itertools.cycle(pool6), NSAMP))
gold = list(itertools.islice(itertools.cycle(gold6), NSAMP))

tok = AutoTokenizer.from_pretrained(MODEL)
kw = dict(dtype=torch.float16, device_map=DEV) if DEV=='cuda' else dict(dtype=torch.float32, device_map=DEV)
model = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
model.eval()

torch.manual_seed(101)
_G = torch.Generator().manual_seed(101)
dir_vec = {}
for L in LAYERS_INJ:
    d = torch.randn(HID, generator=_G); d = d/d.norm()
    dir_vec[L] = d.clone()
SCALE = {'none':0.0, 'old':0.0015, 'v2':0.3}

cur = None
def make_inject(L):
    def hook(m,a,o):
        h = o[0] if isinstance(o,tuple) else o
        n = h.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        delta = (dir_vec[L].to(h.device,h.dtype) * SCALE[cur] * n)
        nh = h + delta
        return (nh,)+o[1:] if isinstance(o,tuple) else nh
    return hook
inj = [model.model.layers[L].register_forward_hook(make_inject(L)) for L in LAYERS_INJ]

# 情绪词首 token id 集合
emo = ["开心","悲伤","愤怒","紧张","平静"]
emo_ids = [tok(e, add_special_tokens=False).input_ids[0] for e in emo]

msgs_tpl = lambda t: tok.apply_chat_template(
    [{"role":"user","content":f'判断这句的情绪，只回答一个词(开心/悲伤/愤怒/紧张/平静)：{t}'}],
    add_generation_prompt=True, tokenize=True, return_tensors='pt')

res = {}
with torch.no_grad():
    for cond in ['none','old','v2']:
        cur = cond
        correct = 0
        for t, g in zip(pool, gold):
            ids = msgs_tpl(t).to(DEV)
            logits = model(**ids).logits[0, -1]          # 取首个生成位置的 logits
            pick = emo[int(torch.tensor([logits[i] for i in emo_ids]).argmax())]
            correct += int(pick == g)
        acc = correct/NSAMP
        res[cond] = acc
        print(f'{cond:>4}: emotion acc = {acc:.4f}')
        gc.collect()
        if DEV=='cuda': torch.cuda.empty_cache()

print('\n==== MAIN METRIC ====')
for c in ['none','old','v2']:
    print(f'{c:>4}: {res[c]:.4f}')
print(f'v2 - none = {res["v2"]-res["none"]:+.4f}')
print('MAIN METRIC DONE')
