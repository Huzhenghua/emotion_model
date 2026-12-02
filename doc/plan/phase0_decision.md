# Phase 0：1.5B → 7B 闭环移植决策一页纸

日期：2026-11-29　｜　依据：`doc/plan/plan.md` + 全仓资产盘点

## 一、资产盘点结论

| 组件 | 1.5B 资产 | 状态 |
|---|---|---|
| 交互轮驱动 | `emotion_model/film/agent_film.py` `FILMStatefulAgent.chat()`（生成→detect_event→state.step→memory） | 可移植 |
| 状态动力学 | `emotion_model/state/dynamics.py` `HomeostaticState.step()`（快轴指数松弛 + fatigue 慢积分 + 2b 门） | 可移植 |
| 事件冲击 | `detect_event()`：负反馈 `{stress:+.18, valence:-.15, arousal:+.08}`；正反馈 `{valence:+.12, stress:-.10}` | 可移植 |
| RL 信号 | `emotion_model/rl/reward.py` 规则打分（task 带状 + homeostatic 封顶），**不是学习式反馈模拟器** | 冗余（本轮不训参数） |
| 状态演化写入点 | 闭环运行时改写 `state.dims`；RL 训练更新调制器参数 | **决策：只走前者** |
| 状态可读回探针 | 训练式 LogisticRegression AUC=1.000（脚本未落盘）；零训练投影 AUC≈0.58-0.61 | 需重建自检口径 |
| 效应量 | `analyze_effect_size.py`：质心位移比 + Cohen's d | 可移植 |
| 三性质判据 | `emotion_model/eval/run_eval.py` `test_hysteresis/introspection/recovery` | 可移植 |
| 440 轮脚本 | **不存在**（仅计划命名 `closedloop_7b.py`） | 需新建 |

## 二、结构性差异与处理

| # | 差异 | 风险 | 决策 |
|---|---|---|---|
| 1 | 注入层：1.5B 全 28 层 → 7B **L21-L27 七层 / 7 heads** | 层位/head 不匹配崩溃（错误 6） | 冒烟强制核对 7 heads + `Missing key` 检查 |
| 2 | 调制规模：1.5B 1536 全层 → 7B 3584 × 7 层、6.5M 参数 | 无 | `film_7b.build_7b()` 原样复用，不改结构 |
| 3 | **gain=0.5 已固化进 ckpt** | RL 再训调制器 → 复读塌缩回归（v15 boost+73 教训） | **调制器冻结**，只演化状态向量；gain 绝不回写 |
| 4 | **arousal setpoint 冲突**：1.5B 默认 `0.5`（norm=0），7B v15 训练/验收 ZERO 用 `0.0`（norm=-1） | 闭环基线落在训练分布外，生成可能崩或漂移 | **7B setpoint 覆盖为 `arousal=0.0`**，与已验收 ZERO 逐位一致；BOUNDS 保持 (0,1) |
| 5 | 探针口径混淆：计划写「零训练探针 AUC 1.000」，实为训练式 LR；零训练仅 0.6 | 假指标误判达标（假 KL 教训） | 自检明确区分两口径：训练式 AUC（离线上限）+ 零训练投影 AUC（0.6 基线）；闭环日志两都打 |
| 6 | 1.5B 采用 `do_sample=True`，7B `build_7b` 劫持 generate 为 greedy | 采样口径漂移 | 7B 闭环沿用劫持后 greedy，与验收脚本一致 |

## 三、架构决策（Phase 0 出口判据）

1. **演化对象 = 状态向量**（`HomeostaticState.dims`），FiLM 调制器 `eval()` + `requires_grad=False` 全程冻结。
2. **gain 校准不碰**：`film7b_contrast_v8_best.pt` 原样加载（gain=0.5 已固化进 heads 权重）。
3. **基线状态对齐验收 ZERO**：`{arousal:0, valence:0, stress:0, fatigue:0}`，setpoint 覆盖 arousal=0.0。
4. **RL 信号本轮不参与训练**：440 轮只做交互 + 状态演化 + 监控；`reward.py` 仅用于红线判读（复读 guard）。
5. **指标自检前置**：所有新指标先跑「已知答案自检」——状态动力学曲线形状、效应量数量级、复读率合成样本、探针 AUC 两口径。

## 四、移植文件布局

```
closedloop_7b/
  __init__.py       包标记
  state.py          7B 状态动力学（setpoint 覆盖 + 工厂）
  agent.py          闭环 agent（chat/生成/快照/复读检测）
  metrics.py        效应量 + 探针自检 + 复读检测（纯 CPU 可测）
  unit_test.py      CPU 单元测试（无 GPU，可立即跑）
  smoke.py          3 轮冒烟（需 GPU）
closedloop_7b.py     440 轮主循环（Phase 2，需 GPU）
closedloop_7b_acceptance.py  三性质验收（Phase 3，需 GPU）
doc/final_report_7b.md       总报告（Phase 4）
```

## 五、三条铁律继承

1. 新指标先自检数量级（假 KL 教训）→ `unit_test.py` 全绿才准发车；
2. 层位数 = head 数 = ckpt heads 数三方核对 → `smoke.py` 打印并断言；
3. 「越高越好」不成立 → 闭环状态增益留上限、每 20 轮复读率红线检测。
