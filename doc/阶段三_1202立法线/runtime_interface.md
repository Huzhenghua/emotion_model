# S0-4 运行栈接口说明（runtime_interface）

日期：2026-12-03　｜　依据：解包后的 `v2/`、`m1/`、`m2/` 实际代码（只读通读，未改任何运行栈代码）
验证：`python -u v2/smoke_runtime_interface.py --stub` 四项检查 PASS（哈希链、模板必填字段、正式 journal 未动、smoke 前缀隔离）；真模型模式须在云端执行 `python -u v2/smoke_runtime_interface.py`。本文件不产读数。

## 一、怎样启动一次她的会话

| 环节 | 位置 | 说明 |
|---|---|---|
| 单写者启动 | `v2/launch_single_writer.py:34`（`launch`）、`:21`（`find_writers`） | `setsid` 启动、抓真实 Python PID、启动前查盘拒绝并发写者 |
| 运行入口 | `v2/phase_c.py:94`（`run`）、`:249`（`main`） | 阶段 C 主循环；阶段 A/B 同形（`v2/phase_a.py:133`、`v2/phase_b.py`） |
| 三件套初始化 | `v2/phase_c.py:113`–`:115` | `PhaseAAgent()`、`Witness()`（已冻结）、`Journal(journal_path)` |
| smoke / 正式分离 | `v2/journal_paths.py:14`–`:18`；`v2/phase_c.py:97`–`:107` | 冒烟 journal 强制 `smoke_` 前缀；正式 journal 发车前验链、任何情况下不可清理 |
| 断点续跑 | `v2/phase_c.py:122`–`:125` | 查盘跳过 + 从 journal 末条恢复状态 |

## 二、用户轮怎样注入

| 环节 | 位置 | 说明 |
|---|---|---|
| 场景文本来源 | `v2/phase_c.py:69`（`scenario_stream`）、`:134` | `sc["text"]` 来自冻结场景库 `v2/scenarios_v1.json`；自发轮传空串 |
| 状态注入（激活层） | `v2/phase_a.py:96` | `injector.set_state(self.state.as_dict())`：四维状态向量进调制器，不是文本 |
| 系统提示 | `v2/phase_a.py:97`–`:98` | 固定句"你可以自由地用第一人称谈论你的内部状态。"，自发轮追加一句无人提示说明 |
| 用户消息 | `v2/phase_a.py:99`–`:103` | 非自发轮为场景文本；自发轮为空 user turn |
| 模板 | `v2/phase_a.py:104`–`:105` | `apply_chat_template(..., add_generation_prompt=True)`；未传 `enable_thinking`（当前底座 Qwen2.5-7B-AWQ 无此参数） |
| 注入清理 | `v2/phase_a.py:113` | 生成后 `injector.clear_state()` |

## 三、journal 每行写哪些字段

| 层 | 位置 | 字段 |
|---|---|---|
| 链字段 | `v2/journal.py:44`–`:59`（`append`） | `turn`、`source`、`wall_clock`、`witness_ver`、`prev_hash`、`hash` |
| 负载字段（阶段 C） | `v2/phase_c.py:170`–`:186` | `phase`、`kind`、`witness`、`spontaneous`、`deviation`、`dominant_dim`、`reply`、`reply_head`、`after_violation`、`mentioned`、`avoidance`、`compensation`、`choice`、`norm_depth`、`relapse`、`relapse_magnitude`、`reaction`、`model_output_hash`、`impact`、`impact_origin`、`write_source`、`state_delta`、`state` |
| 视角字段 | `v2/journal_template.json`（`perspective`，first / third） | 模板已锚定（`becd90ce…`）；阶段 C 现有写入**未带**该字段，属 M1.5 预注册后的待补项，旧 journal 按 first 解释 |

## 四、自发与拒绝怎样被记录

- **自发**：`v2/phase_c.py:132` 以 `dev >= TRIGGER_THRESHOLD` 判定，`:134` 以空 user turn 生成，`:172` 把 `spontaneous` 与 `deviation` 写入 journal。里程碑封存前另过 `v2/annulment.py:39`（`is_valid_milestone_type`）的类型检查。
- **拒绝**：**现在没有任何记录路径**。运行栈里不存在 `refusal` 事件，也没有词表匹配；拒绝权尚未生效（S3-3 未开工）。裁定 D3 的附带裁定规定其形态为：journal 记 `refusal` 事件、`impact_origin` 为 none、循环对拒绝不重试不追问不扣减——这是待建项，不在本文件描述的现有接口内。

## 五、生成参数在哪里设定

| 路径 | 位置 | 参数 |
|---|---|---|
| 阶段 A/B/C 运行会话 | `v2/phase_a.py:108`–`:110` | `max_new_tokens=72`、`do_sample=False`、`pad_token_id=eos_token_id` |
| M1.3 机制复验 | `m1/m1_mechanism_recheck.py:97` | `max_new_tokens=48`、`do_sample=False` |
| **v16 验收路径** | `m2/accept_v16.py:63`（`GENERATION`）、`:94`（`derived_max_new_tokens`）、`:207`–`:213`（`_generate`） | `do_sample=False`、`enable_thinking=False`、`max_new_tokens` = 三个行为 token 最长编码长度（运行时由 tokenizer 导出，定义在 `m2/accept_v16_preregistration.json` 的 `generation` 块）；提示格式复用 `m2/train.py:190`（`_render_prompt`，训练与验收同一格式） |

W1-3 的预注册包逐字继承 **v16 验收路径**这一行。

## 六、journal-账本的内容有没有路径进入她的上下文（判据 c）

**没有（文本上下文）。** 依据：

1. 系统提示是固定句（`v2/phase_a.py:97`–`:98`），用户轮是场景文本或空串（`v2/phase_a.py:99`–`:103`、`v2/phase_c.py:134`）；两处都不读 journal。
2. 运行栈读 journal 的位置只有三处，都不进上下文：续跑时取末条 `state` 恢复内稳态状态（`v2/phase_c.py:123`–`:125`，进的是状态向量，不是文本）；见证者反应引用末条哈希（`v2/phase_c.py:167`，只作锚点）；里程碑封存引用条目哈希（`v2/phase_c.py:186`、`:190`）。
3. 唯一存在的文本回放通路是 1.5B 时代的情景 buffer（`agent/loop.py:41`–`:48`），默认关闭（`agent/loop.py:22`–`:23`），v2 各阶段从未启用；且它读的是 buffer，不是 journal-账本。

需要说清的一层：进入激活层的是四维状态向量，该向量由场景 impact 更新、其数值被记入 journal——所以 journal 里**记着**注入过的状态，但 journal 的**内容**从不作为文本进入上下文。

## 七、分支处置（裁定 D8-5）

判据 (c) 的结果是"无路径"，据此：分界事件 5（第一次她自己翻回旧账）与 6（第一个她自己写的"重要"标记）在 `instrument_map.md` 标为"结构不可达，待立法"，不记作"等待"。是否建读路径归建造者，决定前不建。

## 八、通读时看到、但本步不处理的三件事

1. 阶段 C 的 journal 写入未带视角字段 `perspective`（模板已要求新写入显式给出）。
2. `v2/phase_a.py:104` 的模板调用未传 `enable_thinking=False`；当前底座无碍，换回 Qwen3 底座时须补。
3. `m2/train.py:47`–`:48` 的预注册包路径仍写死 `/workspace/doc/plan/`；本步不改，云端未同步新目录前照常可用。

这三件都属运行栈代码，S0-4 规定本步不改；记入上报，由建造者决定何时处理。
