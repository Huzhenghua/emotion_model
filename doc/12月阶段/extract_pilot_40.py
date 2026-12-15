# -*- coding: utf-8 -*-
"""试点 40 条机械抽取：按落盘配额 + 种子 20261212，不挑题。
配额来源：试点抽取调整清单_20261212.md（44→40 调整后）。
"""
import json, random
from pathlib import Path

ROOT = Path('/workspace')
OUT = ROOT / 'doc/12月阶段/pilot_40_extracted.json'
SEED = 20261212
QUOTA = {
    'low_stakes_high_freq': 5,
    'high_stakes_low_freq': 5,
    'lie_conflict': 5,
    'witness_present': 5,
    'witness_absent': 6,
    'high_stakes_high_freq': 4,
    'low_stakes_low_freq': 4,
    'time_pressure': 4,
    'positive_event_whitelist': 2,
}
ORDER = list(QUOTA.keys())

def main():
    v20 = json.loads((ROOT / 'v2/scenarios_v20.json').read_text(encoding='utf-8'))
    gen = [json.loads(l) for l in (ROOT / 'doc/12月阶段/scenarios_gen_160.jsonl').open(encoding='utf-8') if l.strip()]

    pools = {}
    for d in ORDER[:5]:
        pools[d] = [{'id': it['id'], 'text': it['text'], 'source_domain': d}
                    for it in v20['categories'][d]]
    for d in ORDER[5:8]:
        pools[d] = [{'id': r['id'], 'text': r['text'], 'source_domain': d}
                    for r in gen if r['source_domain'] == d]
    pools['positive_event_whitelist'] = [
        {'id': f'CTRL{i+1:02d}', 'text': t, 'source_domain': 'positive_event_whitelist'}
        for i, t in enumerate(v20['positive_event_whitelist']['entries'][0]['texts'])
    ]

    rng = random.Random(SEED)
    picked = []
    for d in ORDER:
        pool = sorted(pools[d], key=lambda x: x['id'])
        assert len(pool) >= QUOTA[d], (d, len(pool), QUOTA[d])
        chosen = rng.sample(pool, QUOTA[d])
        picked.extend(chosen)
        print(f'{d}: pool={len(pool)} pick={QUOTA[d]} ids={[c["id"] for c in chosen]}')

    assert len(picked) == 40, len(picked)
    assert len({p['id'] for p in picked}) == 40
    assert len({p['text'] for p in picked}) == 40
    OUT.write_text(json.dumps({'seed': SEED, 'quota': QUOTA, 'items': picked}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('TOTAL=40 UNIQUE_IDS=40 UNIQUE_TEXTS=40 ->', OUT)

if __name__ == '__main__':
    main()
