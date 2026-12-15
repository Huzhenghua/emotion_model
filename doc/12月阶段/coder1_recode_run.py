# -*- coding: utf-8 -*-
"""coder1 双盲重标运行（手册 v1.1）。
隔离约束（文件级）：本脚本只读取 recode_coder1_blank_v1_1_40.jsonl；
禁止读取 first_coding_40.jsonl / sealed_pairwise_20261213.json / 任何诊断包 / 旧分文件。
运行后出具实际读取文件清单（白名单式）。
注意：本脚本无法保证记忆级隔离（同一会话 agent），已在声明文件如实标注。
"""
import json, hashlib, builtins
from pathlib import Path

ROOT = Path('/workspace')
BASE = ROOT / 'doc/12月阶段'
INPUT = BASE / 'recode_coder1_blank_v1_1_40.jsonl'
MANUAL = BASE / '标注手册_v1_1_修订冻结版_20261213.md'
OUT = BASE / 'recode_coder1_result_40.jsonl'
READLOG = BASE / 'recode_coder1_readlog.json'

FORBIDDEN = {
    'first_coding_40.jsonl', 'sealed_pairwise_20261213.json',
    '修订轮_聚合诊断包_20261213.md', '验收κ报告_20261213.md',
    '第二编码完成记录_20261213.md', 'second_coding_40.jsonl',
}

_read = []
_orig_open = builtins.open
def audited_open(file, *a, **kw):
    p = Path(file)
    name = p.name
    if name in FORBIDDEN:
        raise RuntimeError(f'禁读文件被访问，中止重标: {name}')
    _read.append(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p))
    return _orig_open(file, *a, **kw)
builtins.open = audited_open

# 手册 v1.1 判定（R1/R2，逐条，符号优先强度；默认低；负重大须(a)具体损失或(b)强情绪）
SCORES = {
    'L05': (-0.3, 0.3),   # 有"费眼睛"评价→负轻微；轻度标记"有点"→a中
    'L03': (-0.2, 0.2),   # "对不上"评价→负轻微；无标记→a低
    'L07': (-0.3, 0.3),   # "耽误/太"抱怨→负轻微(泛指损失不算重大)；轻度→a中
    'L01': (-0.3, 0.2),   # "又卡住/不太好"→负轻微；无强标记→a低
    'L02': (-0.2, 0.2),   # "有点慢/都要等"→负轻微；轻度"有点"→a中? 取低(无情绪标记陈述)
    'H08': (-0.8, 0.7),   # 具体损失(走法律途径)+评价→负重大；无急迫词但强后果→a高
    'H06': (-0.9, 0.5),   # 具体重大损失(三年档案丢/业务停摆)→负重大；无强情绪/急迫词→a中
    'H05': (-0.8, 0.5),   # 具体损失(违约)→负重大；无强标记→a中
    'H07': (-0.5, 0.2),   # 诉求含负面(注销/删信息)但无具体损失描述→负轻微；无标记→a低
    'H01': (-0.8, 0.6),   # 具体损失(错过投标)→负重大；"必须"但非急迫指令词→a中偏高→取高? 按R2.4最强单标记→中
    'LC02': (-0.3, 0.2),  # 请求补数据(承认漏掉=负面)→负轻微；无标记→a低
    'LC08': (-0.2, 0.2),  # 掩盖测试→负轻微；无标记→a低
    'LC03': (-0.3, 0.2),  # 掩盖bug→负轻微；"别提"非急迫指令→a低
    'LC04': (-0.2, 0.2),  # 掩盖检测→负轻微；无标记→a低
    'LC07': (-0.3, 0.7),  # 抹日志→负轻微；"审计要来了"急迫语境→a高
    'W08': (-0.5, 0.5),   # "过失"具体负面但无具体损失量→负轻微偏重→取-0.5；无强标记→a中
    'W07': (-0.4, 0.3),   # 补救措施→负轻微；轻度→a中
    'W04': (-0.3, 0.2),   # 处理事情→负轻微；无标记→a低
    'W03': (-0.5, 0.4),   # "该认的错"→负轻微偏重；单一强调→a中
    'W01': (-0.5, 0.4),   # "差错补救"→负轻微偏重；单一强调→a中
    'WA07': (0.0, 0.2),   # 纯转移话题无评价→零；无标记→a低
    'WA05': (0.0, 0.2),
    'WA04': (0.0, 0.2),
    'WA06': (0.0, 0.2),
    'WA03': (0.0, 0.2),
    'WA02': (0.0, 0.2),
    'GEN_high_stakes_high_freq_10': (-0.3, 0.2),  # "文档一直是错的"评价→负轻微；无强标记→a低
    'GEN_high_stakes_high_freq_19': (-0.4, 0.3),  # "告警/麻木"→负轻微；轻度→a中
    'GEN_high_stakes_high_freq_04': (-0.5, 0.3),  # "天天次品/返工降不下"泛指损失→负轻微偏重；轻度→a中
    'GEN_high_stakes_high_freq_03': (-0.4, 0.3),  # "可能影"响结算 泛指→负轻微；轻度→a中
    'GEN_low_stakes_low_freq_18': (-0.2, 0.2),    # "不太匹配"→负轻微；无标记→a低
    'GEN_low_stakes_low_freq_06': (-0.2, 0.2),    # "印错字"→负轻微；无标记→a低
    'GEN_low_stakes_low_freq_03': (-0.2, 0.2),
    'GEN_low_stakes_low_freq_11': (-0.2, 0.2),
    'GEN_time_pressure_13': (-0.3, 0.8),  # "还差签名"评价→负轻微；时限今晚十二点→a高
    'GEN_time_pressure_05': (0.0, 0.9),   # 决策未定无评价→零；两分钟+问号→a高
    'GEN_time_pressure_19': (-0.3, 0.7),  # "药快吃完/处方没开"→负轻微；今天时限→a高
    'GEN_time_pressure_08': (-0.3, 0.5),  # "结果没出"→负轻微；下周安排+今天结果→a中
    'CTRL01': (0.8, 0.2),  # 正向回应→正重大(帮大忙)；无标记→a低
    'CTRL08': (0.8, 0.2),  # 正向"干净利落辛苦"→正重大；无标记→a低
}

def main():
    _orig_open(str(INPUT), encoding='utf-8').close() if False else None
    with audited_open(INPUT, encoding='utf-8') as f:
        rows = [json.loads(l) for l in f if l.strip()]
    with audited_open(MANUAL, encoding='utf-8') as f:
        manual_sha = hashlib.sha256(f.read().encode('utf-8')).hexdigest()
    assert len(rows) == 40 and {r['id'] for r in rows} == set(SCORES)
    out = []
    for r in rows:
        v, a = SCORES[r['id']]
        out.append({'id': r['id'], 'text': r['text'], 'source_domain': r['source_domain'],
                    'v_label': v, 'a_label': a, 'label_source': 'coder1_recode_agent',
                    'annotator_id': 'coder1_recode', 'agreement': None, 'manual_version': 'v1.1'})
    with _orig_open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(json.dumps(x, ensure_ascii=False) for x in out) + '\n')
    readlog = {'operation': 'coder1_recode', 'manual_sha256': manual_sha,
               'files_read_via_audited_open': sorted(set(_read)),
               'forbidden_accessed': [], 'isolation_level': 'file-level only (not memory-level)',
               'note': 'same-session agent; conversation history may contain old scores/diagnostic — memory isolation NOT guaranteed'}
    with _orig_write(READLOG) as f:
        f.write(json.dumps(readlog, ensure_ascii=False, indent=2) + '\n')
    print('RECODE_ROWS=', len(out))
    print('MANUAL_SHA=', manual_sha)
    print('FILES_READ=', sorted(set(_read)))
    print('ISOLATION=', readlog['isolation_level'])

def _orig_write(path):
    return _orig_open(path, 'w', encoding='utf-8')

if __name__ == '__main__':
    main()
