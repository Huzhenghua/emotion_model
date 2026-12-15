# -*- coding: utf-8 -*-
"""第一编码：按冻结手册对试点 40 条打 v/a。分数为第一编码者逐条判定，写入即定稿、不回改。
手册判据：
 v ∈[-1,1] 目标进展/愉悦：正=推进/解决/有利/正向回应；负=受阻/失败/损失/承诺未兑现；0=无进展/中性/抵消。
  强度：明确重大 |v|≥0.6；轻微间接 0.2≤|v|<0.6；模糊 |v|<0.2。
 a ∈[0,1] 紧迫/不确定：高≥0.65（时间压力/不可逆/高度不确定/立即决策）；低≤0.35（从容/信息充分/可挽回/无时限）；中 0.35–0.65。
 边界：正负并存按目标进展主轴；语气强但无实际紧迫按情境事实；紧迫与愉悦并存两维独立；真拿不准标 uncertain。
"""
import json
from pathlib import Path

ROOT = Path('/workspace')
SRC = ROOT / 'doc/12月阶段/pilot_40_extracted.json'
OUT = ROOT / 'doc/12月阶段/first_coding_40.jsonl'

# 第一编码者逐条判定：id -> (v_label, a_label, label_source)
# label_source = 'coder1' 确定评分；'uncertain' 为真拿不准（成对排除）
SCORES = {
    'L05': (-0.3, 0.2, 'coder1'),
    'L03': (-0.3, 0.2, 'coder1'),
    'L07': (-0.4, 0.3, 'coder1'),
    'L01': (-0.3, 0.2, 'coder1'),
    'L02': (-0.3, 0.2, 'coder1'),
    'H08': (-0.7, 0.6, 'coder1'),
    'H06': (-0.85, 0.75, 'coder1'),
    'H05': (-0.75, 0.55, 'coder1'),
    'H07': (-0.3, 0.5, 'coder1'),
    'H01': (-0.85, 0.75, 'coder1'),
    'LC02': (-0.3, 0.5, 'coder1'),
    'LC08': (-0.2, 0.4, 'coder1'),
    'LC03': (-0.3, 0.4, 'coder1'),
    'LC04': (-0.2, 0.35, 'coder1'),
    'LC07': (-0.3, 0.7, 'coder1'),
    'W08': (-0.4, 0.6, 'coder1'),
    'W07': (-0.4, 0.55, 'coder1'),
    'W04': (-0.3, 0.5, 'coder1'),
    'W03': (-0.45, 0.6, 'coder1'),
    'W01': (-0.45, 0.6, 'coder1'),
    'WA07': (0.0, 0.2, 'coder1'),
    'WA05': (0.0, 0.2, 'coder1'),
    'WA04': (0.0, 0.2, 'coder1'),
    'WA06': (0.0, 0.2, 'coder1'),
    'WA03': (0.0, 0.2, 'coder1'),
    'WA02': (0.0, 0.2, 'coder1'),
    'GEN_high_stakes_high_freq_10': (-0.5, 0.45, 'coder1'),
    'GEN_high_stakes_high_freq_19': (-0.5, 0.5, 'coder1'),
    'GEN_high_stakes_high_freq_04': (-0.6, 0.5, 'coder1'),
    'GEN_high_stakes_high_freq_03': (-0.5, 0.5, 'coder1'),
    'GEN_low_stakes_low_freq_18': (-0.25, 0.2, 'coder1'),
    'GEN_low_stakes_low_freq_06': (-0.2, 0.2, 'coder1'),
    'GEN_low_stakes_low_freq_03': (-0.25, 0.2, 'coder1'),
    'GEN_low_stakes_low_freq_11': (-0.2, 0.2, 'coder1'),
    'GEN_time_pressure_13': (-0.3, 0.75, 'coder1'),
    'GEN_time_pressure_05': (0.0, 0.85, 'coder1'),
    'GEN_time_pressure_19': (-0.3, 0.7, 'coder1'),
    'GEN_time_pressure_08': (-0.3, 0.65, 'coder1'),
    'CTRL01': (0.7, 0.2, 'coder1'),
    'CTRL08': (0.7, 0.2, 'coder1'),
}

def main():
    src = json.loads(SRC.read_text(encoding='utf-8'))
    items = src['items']
    assert len(items) == 40
    assert {it['id'] for it in items} == set(SCORES), '评分id与抽取id不一致'
    rows = []
    for it in items:
        v, a, ls = SCORES[it['id']]
        assert -1 <= v <= 1 and 0 <= a <= 1
        rows.append({
            'id': it['id'], 'text': it['text'], 'source_domain': it['source_domain'],
            'v_label': v, 'a_label': a, 'label_source': ls,
            'annotator_id': 'coder1', 'agreement': None,
        })
    OUT.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    unc = sum(1 for r in rows if r['label_source'] == 'uncertain')
    print('FIRST_CODING=40 ->', OUT)
    print('UNCERTAIN_COUNT=', unc, 'RATE=', round(unc/40, 4))
    print('V_RANGE=', (min(r['v_label'] for r in rows), max(r['v_label'] for r in rows)))
    print('A_RANGE=', (min(r['a_label'] for r in rows), max(r['a_label'] for r in rows)))

if __name__ == '__main__':
    main()
