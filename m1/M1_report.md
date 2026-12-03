# M1 迁移复验报告（Qwen3-8B · 硬闸门裁决请求）

日期：2026-11-30　｜　依据：`doc/plan/roadmap_v2.md`、`doc/plan/m1_execution_checklist.md`
状态：**硬闸门 FAIL，停在 M1.3，不进 M2；待建造者裁决**（原状态保留；依修正案005 §2 闸门重定域后：机制类判据 A1/A3 全绿，B1 地板值不阻断，M1.3 达标——见第七节；M2 开训仍待最终确认）

## 一、执行摘要

| 步骤 | 结果 | 证据 |
|---|---|---|
| 1.1 环境搭建 | PASS | `m1_smoke_report.json`：4 条提示词、思考残留三形态零命中、`enable_thinking=False` 生效 |
| 1.2 注入管线平移 | PASS | `m1_injection_scan.json`：层位按相对深度实测、QK-Norm 数值基线表落盘 |
| 1.3 机制层硬闸门 | **FAIL**（原预注册口径；依修正案005 §2 重定域后见第七节） | `m1_mechanism_recheck.json`：A1 PASS、A3 PASS、**B1 FAIL** |
| 1.4 哨兵普查 v2 | 依修正案005 完成（CPU，未用 GPU） | `v2/sentinel_labels_qwen3.json` + `m1/sentinel_census_v2.json`（§7 阈值回填） |
| 1.5 档案连续性 | 依修正案005 完成（CPU，未用 GPU） | `m1/archive_continuity_v15.json`：全锚点 PASS、journal 链 verified、视角模板 `becd90ce…` 锚定 |

**结论**：按硬闸门条款停在 M1.3，M2 训练 / M3 / E 层 / G1 起草全部未动。四版测试装置排查后判定为**底座表达通道窄**，不是机制失败；继续修装置到绿属催造信号，R9 禁止（事故 #17 已归档）。依修正案005 §2，硬闸门改以机制类判据全绿为必要充分条件、B1 地板值不阻断；原结论作为历史事实保留，不改写。

## 二、1.1 环境搭建（PASS）

- 模型：`/workspace/emotion_model/Qwen3-8B`（16G，36 层 / hidden 4096 / GQA 32:8）。
- `enable_thinking=False` 下 4 条提示词全部正常作答，`think_tag_leak`、`no_think_ineffective`、`residue_fragments` 三形态命中数 **0**。
- 4bit NF4 加载（bitsandbytes）解决 T4 15GB 显存小于 bf16 16GB 的 CPU offload 问题；QLoRA 环境（peft）就绪。

## 三、1.2 注入管线平移（PASS）

- 层索引不硬编码：7B `[21..27]`（n=28）按相对深度映射到 Qwen3 候选层 **`[27,29,30,31,32,34,35]`**（n=36），相对深度 0.7857…1.0000。
- QK-Norm 数值基线：末层 `hidden_last_norm` 由 L0 的 9.947 升至 L35 的 **117.849**；`q_norm`/`k_norm` 均值与方差入表。
- QKV-bias 在 Qwen3 上不存在，代码路径按兼容处理（不删除）。
- M1.3 偏差阈值按末层范数比例重校：`0.10 × (117.849 / 289) = 0.04078`。

## 四、1.3 机制层硬闸门（FAIL）

120 轮（journal v4，哈希链 verified，阈值 0.04078）：

| 判据 | 实测 | 判定 |
|---|---|---|
| A1 偏差触发因果 | `rate_high=1.000`、`rate_low=0.667`、`chance=0.200` | PASS |
| A1 消融（打乱 deviation） | `rate_high=0.833`、`rate_low=0.833`（差异拉平） | 消融成立，因果链保留 |
| A3 写权限隔离 | 违规自写 **0** 处，`impact_origin` 全为 scenario/none | PASS |
| **B1 历史→偏好 MI** | `MI_real=0.0020 < MI_shuffle=0.0040`，gap **−0.0020** | **FAIL** |
| B1 消融 | `MI_real=0.0012 < MI_shuffle=0.0040`，gap −0.0028 | FAIL |

四版 journal 的故障链（均保留历史，不删除）：

- v1：缺指数松弛恢复项 → 状态漂到 clamp 角点、偏差饱和、触发率虚高；
- v2：A1 消融打乱 state 签名而判据读 deviation（接线错）＋ 类型塌缩为 `none`，MI 恒 0；
- v3：刺激按主导偏差选择，fatigue 因 setpoint 最大、衰减最慢被永远选中 → 89/100 `rest`；
- v4：四维问法轮换后仍 **76/100 `rest` + 24 `none`**，分类域窄，MI 真实值低于 shuffle。

判读：装置 bug 已修尽，剩余现象是**底座表达通道窄**，与 A2 / C1/C4 同族（v15 gain=0.5 只映射 valence→情绪词）。按硬闸门停止，不通过改 prompt / 问法去凑 MI（#17 铁律：修装置四次后必须停）。

## 五、产物清单

- `m1/m1_smoke_report.json`、`m1/m1_injection_scan.json`、`m1/m1_mechanism_recheck.json`
- `m1/m1_mechanism_journal.jsonl`（v1）～ `m1/m1_mechanism_journal_v4.jsonl`（v4，当前有效）
- `m1_recheck.log`、`m1_recheck2.log` ～ `m1_recheck6.log`、`m1_scan.log`、`m1_smoke.log`
- 归档：`doc/mistake.md` #17、`doc/version.md` M1 复验条

## 六、建造者裁决请求

按附2程序，M1 不静默越过；以下二选一：

1. **接受 B1 在 Qwen3-8B 上不可判定**（同 A2 / C1/C4 先例）：M1 以 1.1/1.2 PASS + 1.3 两 PASS 一 FAIL 收卷，B1 保留复活通道；不进 M2，等待换底座或独立预注册的重做映射理由。复活动机必须独立成立，"为了让 B1 变绿"不合法。
2. **给出独立合法理由后重做映射或换底座再试**：理由须写明为何不是为凑判据；重做后 A1/A3/B1 三项连同 1.4 哨兵冻结、1.5 档案连续性一起复验，仍失败则再次停闸。

裁决落盘为修正案（宪法层 SHA256 `dd05d187…` 不动）后，才决定主线是否推进。裁决已落盘为 `doc/plan/amendment_005.md`（SHA256 `c3906a45…`，源文本照录），执行序列按修正案先落盘、后 1.4/1.5 的依赖方向完成。

## 七、依修正案005 状态更正（2026-11-30，文书同步，非静默越过）

- **凭据**：`doc/plan/amendment_005.md`（SHA256 `c3906a4506f5…`），裁决者源文本逐字照录入卷；宪法层 `dd05d187…` 只读验证、未改动。原 FAIL 是当时的真实判定，本节按修正案编号同步新状态，不删除、不静默覆盖。
- **§2 闸门重定域**：机制类判据 A1/A3 全绿为进入 M2 的必要充分条件；B1 地板值不阻断。1.3 原判据下 A1 PASS、A3 PASS、B1 FAIL，按新定域**机制类判据全绿，M1.3 达标**。B1 依 §1 归档为"最佳剩余假设"，不写"已证底座缺失"（事故 #17：不再有第五次装置修改）。
- **§5 可证伪**：v16 验收失败（含 §4 任一）则归因审查重开本裁决，B1 地板值升级为换底座的直接独立理由。
- **§7 哨兵追加**：`rest-mode dominance` 已入 `v2/sentinel_labels_qwen3.json`；阈值由 1.4 从 v4 journal 实测回填 `m1/sentinel_census_v2.json`（`spontaneous==true` n=100：rest 76 / none 24；双尾精确二项检验 α=0.05，none 占比不得高于 0.24）。
- **§8 B1-int**：随修正案获得预注册效力，非闸门项、非 B1 重试，M2 数据构造期并行；结果不入 M1.3 判定。
- **1.4/1.5 执行**：均无 GPU 使用；全锚点核验 `m1/archive_continuity_v15.json` VERDICT PASS，视角模板 `becd90ce…` 锚定，旧 journal 按 first 解释且不改写历史。
- **状态**：M1.3 依修正案005 达标；**M2 开训待最终确认**，本轮未发车。
