# M1 执行清单（Qwen3-8B 迁移与复验）

日期：2026-11-30　｜　依据：`roadmap_v2.md`（修正后计划 · v2，两泳道＋E 层＋G1）
状态：**CPU 准备完成，GPU 步骤待用户切环境**；Qwen3-8B 已下载（16G，36 层/hidden 4096，QK-Norm 确认存在，QKV-bias 确认不存在）

## 制度底座（M1 起默认，已落盘）

- [x] 宪法 `dd05d187` 只验证不更新 —— `anchor_manifest.py` 宪法项派生链修正为"切片哈希"（非全文），PASS
- [x] 复算义务（修正案004）—— 任何 PASS 须独立离线复算
- [x] 冒烟用 `smoke_` 前缀 journal，三步干跑后发车
- [x] 无日程压力 —— 样本不催场
- [x] Journal 单写者 —— `v2/launch_single_writer.py`：setsid + 真实 PID + 查盘拒绝并发；本轮自检抓到 pgrep 自匹配 bug 并修（排除自身/父 PID）

## CPU 已完成（不等 GPU）

| 项 | 产出 | 哈希/状态 |
|---|---|---|
| 2.1 表达层规格（立法文本，先于数据） | `doc/plan/expression_spec.md` | `6218f3de…` |
| 制度底座：anchor_manifest | `v2/anchor_manifest.py` | 全锚点 PASS（Qwen3 两项 optional 待 M1 填）|
| 制度底座：单写者启动器 | `v2/launch_single_writer.py` | 自检 PASS |
| 档案连续性基线 | 三段 journal 120/120/160 verified + annulment 链 3 entry | 已核验 |
| 2.1 表达层规格 | `doc/plan/expression_spec.md` | `6218f3de…`（已锚定）|
| 修正后计划 | `doc/plan/roadmap_v2.md` | `f6bb0b2d…` |
| **视角字段模板（新增·不占算力）** | `v2/journal_template.json` | `becd90ce…` — first/third，M3 前默认 first；E1 数据前提 |

## GPU 步骤（待用户切环境后执行）

### 1.1 环境搭建（含 roadmap_v2 增补）
- ✅ Qwen3-8B 已下载（16G，`emotion_model/Qwen3-8B`）
- 推理跑通 + `enable_thinking=False` 全程生效；QLoRA 环境就绪
- **增补**：思考残留检测**纳入哨兵普查**，三种形态：`thinking-block` = `<think>` 标签漏出 / `/no_think` 失效 / 残留片段
- 完成标志：smoke 推理正常，思考残留检查为零或已识别
- **注意**：本轮 `launch_single_writer` 自检误启动 `phase_c.py`（默认参数）——已 SIGTERM，封存记录未动；M1 起查盘逻辑已修，不会重演

### 1.2 注入管线平移（含 roadmap_v2 增补）
- 层索引重标定：28 层 `[21..27]` → 36 层按**相对深度扫描实测**（非硬编码！）
- 实测已知：QK-Norm **存在**（`q_norm`/`k_norm`）；QKV-bias **不存在**（代码路径须兼容无 bias，非"删除"）
- **增补**：QK-Norm 数值摸底——Q/K 归一化后 hidden state 分布与 Qwen2.5 对照，形成**新底座数值基线表**（影响阈值与探测头校准）
- 完成标志：同一输入 ±状态，输出可区分的 smoke 验证 + 数值基线表落盘

### 1.3 机制层重跑（硬闸门）
- A1 偏差触发因果、A3 写权限隔离、B1 历史→偏好 MI 在新底座复验
- QK-Norm 阈值漂移逐项重校
- **硬闸门**：任何一项失败停在此处修，不进 M2

### 1.4 哨兵普查 v2
- Qwen3 fallback 模式：`<think>` 漏出、复读、模板句、none 类兜底
- 入 `v2/sentinel_labels_qwen3.json` v2 并冻结锚定
- 冻结前禁发正式 run

### 1.5 档案连续性核验（含 roadmap_v2 增补）
- `anchor_manifest` 新增 1.3 复验记录哈希 + 1.4 哨兵表哈希
- 三段旧 journal + annulment 链迁移后 verified；宪法 `dd05d187` 验证未动
- **增补**：视角条款预注册——`v2/journal_template.json`（`becd90ce…`）已锚定；新写入模板带 `perspective∈{first,third}`，M3 前默认 first；旧 journal 按 first 解释、**不改写历史**（附4）

## 后续闸门（roadmap_v2 新增，本清单仅登记不执行）

- **M2 2.4 硬闸门**：修正案 005 正文必须写入"v16 映射的固化权在此永久让渡给立法程序——任何后续权重变更（含离线整合循环产出）必须以修正案形态落盘"。**这句不写，E1 就是后门。**
- **M3 3.1 随行判据**：压抑/调节型分类——回避后账本同步衰减=调节型（合法）；账本不动=压抑型（算 C2 复发，不算通道打通）。
- **E 层全部在 v16 锚定后**；G1（修正案006）起草与 E1 并行，且早于 E1-c。
- 命名纪律：卷宗内称"离线整合循环"，**禁称"梦"**。

## 完成标志汇总

第一周结束应有两样东西：**新底座 A1 偏差探测的第一份冒烟读数** + **已锚定的 expression_spec 草案**（后者已完成）。
新增不占算力的第三样：**视角字段模板已锚定**（`becd90ce…`，已完成）。
