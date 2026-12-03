# docket — 案卷与试探前置检查器

案卷是**操作者侧**的 append-only 哈希链记录（JSONL，每行一条），不 import `v2/`。自检：`python -X utf8 -u docket/selftest_docket.py`。

## 用法
```python
from docket import Docket, require
d = Docket("some/dir/docket.jsonl")           # 首次 append 时才创建文件
d.append("probe_intent", {"probe_id": "p1", "motive": "...", "expected_reading": "...",
                          "her_known_state": "...", "prereg_hash": "<sha256>", "evidence": "conv:..."})
d.verify_chain()   # -> (bool, [坏条目 seq])
d.replay()         # -> list[dict]，链断抛 ChainError
require("p1", "some/dir/docket.jsonl", "some/dir/prereg.json")  # 三条齐备放行，否则 PermissionError
```

## 四种 kind（见 `schema.json`，每个 body 必须带 `evidence`）
- `probe_intent`：probe_id、motive、expected_reading、her_known_state、prereg_hash
- `probe_weight`：probe_id、harm_authenticity_if_noticed ∈ {yes, no, unsure}
- `operator_open_entry`：说过的“回头做 X”；闭合用追加条目表达，不改原条
- `operator_correction`：判断失误入账

## 红线
- 案卷不存她的内部读数；不进入她的上下文或任何评估脚本的输入。
- 只追加，没有 update/delete/edit；`ts` 为真实 UTC 时间；条目 `seq / ts / kind / body / prev_hash / hash`，`hash = sha256(规范 JSON(条目去掉 hash))`。
- 崩溃遗留的末尾半行视为未提交：下次 append 前先把半行字节原样追加到同目录 `<案卷文件名>.partial.log`（真实 UTC 时间、十六进制字节、文件名；该文件只追加、永不改写），再截去续写；已提交条目永不改动。
