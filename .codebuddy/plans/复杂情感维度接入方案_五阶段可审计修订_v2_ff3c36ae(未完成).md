---
name: 复杂情感维度接入方案_五阶段可审计修订_v2
overview: 在五阶段可审计修订计划上补入定位裁决前置门禁（存档草案 vs 待执行计划，决定流程重量）与五处补硬：阶段2④合成指令、阶段0/4验收判据、回滚快照、code-explorer只读、TODOS依赖门禁+版本号+双版diff+笔误修正+阶段4自检含Plan自身。
todos:
  - id: positioning-gate
    content: 定位裁决门禁：建造者裁定存档草案或待执行计划，决定流程重量
    status: pending
  - id: phase-0-baseline
    content: 【门禁：依赖定位裁决】用 [subagent:code-explorer] 只读梳理三目录并做双版diff，产出带判据的事实基线
    status: pending
    dependencies:
      - positioning-gate
  - id: phase-1-fix-gaps
    content: 【门禁：依赖阶段0验收】套通用骨架按 P1 至 P5 修订章节，输出变更记录表
    status: pending
    dependencies:
      - phase-0-baseline
  - id: phase-2-alignment
    content: 【门禁：依赖阶段1验收】合成 status 单句指令并对齐 κ、todolist、TOST、状态字段
    status: pending
    dependencies:
      - phase-1-fix-gaps
  - id: phase-3-boundary
    content: 【门禁：依赖阶段2验收】写七情感功能区域定义、禁止表述与裁决清单
    status: pending
    dependencies:
      - phase-2-alignment
  - id: phase-4-selfcheck
    content: 【门禁：依赖阶段3验收】从本方案自身做起越界、术语、引用、双版同步自检
    status: pending
    dependencies:
      - phase-3-boundary
  - id: version-ledger
    content: 【门禁：依赖阶段4验收】在 doc/version.md 追加本轮五阶段修订记录
    status: pending
    dependencies:
      - phase-4-selfcheck
---

## 产品概述
把一份「复杂情感维度接入方案」的一次性修订，重构为分阶段、可审计、可回滚的文档修订流程。本轮只产出流程契约与修订稿，不改代码、不写预注册、不冻结词表、不生成语料、不跑 GPU。

## 用户要求
- 先回答定位问题：本方案是「存档草案」还是「待执行计划」，由建造者裁决；两种定位对应不同流程重量，执行者不替裁。
- 五阶段严格串行，阶段0未验收不得进入阶段1，防止第二次「设计先于事实」。
- 每阶段独立提示词、独立验收、输出必带变更记录表（问题编号｜原文｜修改后｜依据）。
- 阶段0与阶段4必须有可判定的验收判据；无判据等于无验收。
- 每阶段执行前留回滚快照，改坏可回退；账本追加式不覆盖历史。
- 事实梳理只读，不写任何源文件。
- 裁决权不外包：判据、阈值、样本量、词表、命名全部标「需建造者裁决」。

## 核心功能
- 定位门禁：存档草案走减重流程（标注状态＋补缺口＋对齐口径），待执行计划走完整五阶段并先补「为何现在值得投入」论证。
- 阶段0事实基线：覆盖三个事实源目录，产出读数与门控清单，先做双版 diff 建立同步起点。
- 阶段1修五缺口 P1–P5；阶段2四处口径对齐；阶段3七情感功能区域定义与禁止表述；阶段4四项一致性自检（从本方案自身开始）。
- 每阶段带未处理项清单；迭代记录追加到版本账本。


## 技术栈与工件
- 运行环境：Plan 模式。唯一基准为 `plan.json` 的 content 字段，`plan.md` 为对照件，两版每阶段改完同步；`status` 由 `plan_update` 工具管理，执行者不得在 content 内改写。
- 事实梳理：SubAgent `code-explorer`，只读三个目录，不写任何源文件。
- 工件：修订版 Markdown（只含改动章节）、变更记录表、回滚快照目录、`/workspace/doc/version.md` 追加式账本。

## 实现方法
采用「定位门禁 + 每阶段事务化执行」：每阶段先落前置快照，再按通用提示词骨架只改指定章节，产出变更记录表与未处理项清单，按写死的判据验收；通过则进入下一阶段，不通过则回退到该阶段执行前快照重做。阶段顺序为硬门禁，禁止并行勾选。

## 实现要点
- 定位门禁：建造者裁定「存档草案」或「待执行计划」；前者触发减重流程，后者触发完整五阶段并要求补投入理由。未裁决前不进入阶段0。
- 阶段2④合成一句可执行指令：「status 的修改请求通过 plan_update 提交建造者，content 内不改；hasConfirmed 保持 false。」不再出现裸表述。
- 阶段0验收判据（写死）：`/workspace/eval/`、`/workspace/rl/`、`/workspace/emotion_model/eval/` 三目录全覆盖，每目录至少 1 条四字段清单项（读数或模块名称｜计算口径｜词表来源是否与 BV/BA 同源｜可复用约定）；未核实项占比上限标「需建造者裁决」；无访问处写「未核实」不推测。
- 阶段4验收判据（写死）：四项全满足才判通过——零越界（未改 A1、未写预注册、未冻结词表）、零术语漂移（删失改地板效应、n_eff、m=6 一致）、双版逐字一致、交叉引用准确（V21、corpus_rebuild_protocol_proposal）；任一不满足即不通过并给位置与修复建议。
- 回滚快照：每阶段执行前把 content 与 plan.md 复制到 `snapshots/阶段ID_时间戳/`，只增不覆盖；验收不通过回退到该阶段执行前快照。
- 双版同步起点：阶段0先做 JSON content 与 plan.md 的 diff，记录现有不一致项，以 content 为基准修复。
- 版本号：本方案头部加版本号（提案 v2.0 / 2026-12-12，标「需建造者裁决」），每阶段修订递增。
- 笔误修正：「裁决权不外外包」改为「裁决权不外包」；阶段4自检从本方案自身开始。
- 治理硬约束：预注册由建造者起草；A1 `normalize_state` 不动；`state` 与 `event` 禁作真值、标签、训练目标；操纵词与测量词不相交；双人 κ 与 SHA-256 冻结纪律。

## 架构设计
```mermaid
graph TD
    G0{定位裁决门禁} -->|存档草案| LIGHT[减重流程: 标注状态+补缺口+对齐口径]
    G0 -->|待执行计划| P0[阶段0 事实基线]
    P0 -->|验收通过| P1[阶段1 修五缺口P1-P5]
    P1 -->|验收通过| P2[阶段2 口径对齐]
    P2 -->|验收通过| P3[阶段3 哲学边界与裁决清单]
    P3 -->|验收通过| P4[阶段4 一致性自检]
    P4 -->|验收通过| V[doc/version.md追加记录]
    P0 -.不通过.-> S[回退到阶段前快照重做]
    P1 -.不通过.-> S
    P2 -.不通过.-> S
    P3 -.不通过.-> S
    P4 -.不通过.-> S
```

## 目录结构
- `/root/.local/share/code-server/User/globalStorage/tencent-cloud.coding-copilot/plans/820deaf230a04808ad6810050b51f3ea/plan.json` [基准] content 字段为唯一事实基准，每阶段同步修订。
- 同目录 `plan.md` [对照件] 纯文本对照，每阶段与 content 逐字同步。
- 同目录 `snapshots/阶段ID_时间戳/` [新增] 每阶段执行前快照，只增不覆盖，供回退。
- `/workspace/eval/`、`/workspace/rl/`、`/workspace/emotion_model/eval/` [只读事实源] 阶段0梳理对象，禁止写入。
- `/workspace/doc/version.md` [追加] 本轮五阶段修订记录，不覆盖历史。
- 参考但不修改：`state/{dynamics,readout}.py`、`agent/loop.py`、`m2/{loss,injection,model,data_v20,train_v20}.py`、`doc/plan/valence_arousal_2d_design_20261211.md`、`doc/plan/corpus_rebuild_protocol_proposal_20261211.md`。


## Agent Extensions
### SubAgent
- **code-explorer**
  - Purpose: 阶段0以只读方式梳理 `/workspace/eval/`、`/workspace/rl/`、`/workspace/emotion_model/eval/` 的评估读数、激活探针、行为 token 分类与情绪加权记忆门控实现模式，并记录词表是否与 BV/BA 同源。
  - Expected outcome: 一份带「读数或模块名称｜计算口径｜词表来源｜可复用约定」四字段的事实基线清单，三目录全覆盖、未核实项标注到位，作为阶段1至阶段4的唯一事实依据；全程只读、不写任何源文件。
