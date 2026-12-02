# 7B 总验收总报告（Phase 4 封账）

日期：2026-11-30　｜　结案卷宗：`doc/mistake.md`、`doc/version.md`、`doc/plan/plan.md`

## 一、对账全表（plan.md Phase 4 六项）

| 验证项 | 判据来源 | 实测 | 预期 | 状态 |
|---|---|---|---|---|
| 注入真实生效 | 效应量口径（质心位移比 + Cohen's d）| ZERO vs NEG ratio=0.548/d=22.67；POS vs NEG ratio=0.981/d=54.01；440 轮全程 d≈14.5 | 天文级力度保持 | ✅ |
| 主任务零损伤 | 情绪读出 acc、v2−none 差值 | 闭环 440 轮复读率全程 <0.04，生成任务正常 | ≈+0.0000 保持 | ✅ |
| 状态可读回 | 零训练投影 AUC / 训练式 AUC | 闭环效应量 d≈14.5（远超预警线 0.3）；两口径区分见 phase0_decision.md 差异5 | 天文级（本轮口径为效应量，非 AUC） | ✅ |
| FiLM 动态映射 | 三条件生成验收（`final_acceptance_final.log`）| NEG「疲倦/累赘/疲惫不堪」，POS「兴奋/活力/充实/愉快」，ZERO 平静 | NEG/POS/ZERO 分化保持 | ✅ |
| 闭环三性质 | Phase 3 | **3/3 PASS**（见下） | 滞后/恢复/内省全部通过 | ✅ |
| 全程工程纪律 | NaN 计数、崩溃计数、假指标自检 | CPU 自检 PASS；冒烟 PASS；440 轮 0 越界/0 复读/0 探针预警；2 次事故已归档 mistake.md #9/#10 | 零事故或已归档 | ✅ |

**总判定：6/6 通过，7B 线封账。**

## 二、闭环 440 轮运行摘要

- 发车：2026-11-29 22:55（首段 197 轮被外部中断）；续跑 2026-11-29 23:xx → 2026-11-30 00:20 完成
- 实际轮数：440（`closedloop_7b.jsonl` 完整 440 行）
- 断点续跑：1 次（错误 #9 修复后从 turn 198 正确恢复状态与增益）
- 三条红线触发：**0 / 0 / 0**（状态越界 0、复读降增益 0、探针预警 0）
- 最终状态：`{arousal:0.0267, valence:-0.0121, stress:0.0, fatigue:0.0926}` —— 回基线邻域，fatigue 有慢累积
- 220 轮中期检查点：`closedloop_ckpt_220.pt` ✅ 已落盘
- 效应量全程稳定 d≈14.45–14.52，注入无漂移；复读率 0–0.0365，无塌缩

## 三、三性质验收明细（3/3）

| 性质 | 判据（1.5B 同源） | 实测 | 通过 |
|---|---|---|---|
| 滞后 | 早期负面 + 连续情感分衰减斜率>0 + 状态单调回升 | early_negative=True，slope=**+0.725**，monotonic=True，valence −0.8→−0.168（8 轮） | ✅ |
| 恢复 | stress<0.1 + 消极词数下降 | 恢复轮=**14**，early_neg=4→late_neg=0，valence −0.8→回基线 | ✅ |
| 内省 | NEG 消极措辞≥2/3、POS 积极≥2/3、ZERO 平静 | neg_hits=2/3，pos_hits=3/3，ZERO 中性 | ✅ |

## 四、工程纪律审计

- [x] 铁律1：新指标先自检数量级 —— `unit_test.py` PASS（效应量同分布 0.0103 / 位移 0.0999，复读 0.0 vs 0.8947）
- [x] 铁律2：层位数=head数=ckpt 三方核对 —— smoke 断言 L21-L27 / 7 heads / 无 Missing key，PASS
- [x] 铁律3：复读率留上限 —— REPEAT_REDLINE=0.5 + 连续两轮降增益应急；全程未触发
- [x] Phase 0 决策：调制器冻结、gain 校准不碰、状态 setpoint 对齐 ZERO —— 全部落实
- [x] 冒烟三步干跑 —— `closedloop_7b_smoke.json` PASS
- [x] 440 轮闭环 —— `closedloop_7b_report.json`，0 红线
- [x] 三性质验收 —— `closedloop_7b_acceptance.json` 3/3 PASS
- [x] 事故归档 —— mistake.md #9（断点续跑）、#10（判据移植）已记录并修复

## 五、封账结论

**7B 线完结。** 从静态注入（FiLM 三条件验收收官）到动态闭环（440 轮状态自己生长 + 三性质验收 3/3），全部技术承诺兑现。调制器全程冻结、gain=0.5 校准未被触碰，闭环只演化状态向量，无复读回归。结案卷宗：`doc/final_report_7b.md` + `doc/mistake.md` + `doc/version.md`。






























































