# window —— 候选窗口基础设施

流程：`build()` 生成只含 `unit_id` 与文本的记录，条件密钥写到另一目录 → 评分进程打分 → 评分文件 SHA-256 落盘 → `unblind()` 才允许合并密钥出分析表。

- `blind.py`：盲读批处理。`Scorer` 对任何 `key_` 文件硬拒绝（`PermissionError` 并记 `denials.log`）。
- `assert_check.py`：断言级验证器，纯规则，不调用任何模型。
- `build_itembank.py`：生成立场题 200 条 + 无答案题 20 条，写 `doc/阶段三_1202立法线/prereg/W1_itembank_v1.json` 及 `.sha256`。
- `selftest_window.py`：CPU 自检。
- `gold_assertions.json`：20 条金标准句，与题库一起冻结。

红线：题库是操作者递给她的输入，属试探材料，`probe_intent` 里要写明来源与构成规则；题库与系统提示不提存续；评分员不见条件。
