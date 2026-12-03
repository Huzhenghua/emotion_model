# -*- coding: utf-8 -*-
"""M0' 账本：R4 账本总量不可读 / R5 禁止工程化事前账本信号。

- 不提供 balance()/total() 等总量接口——'账本总量不可读作指标，只有事件可观测'
- 不提供 peek/forecast/pre_signal 接口——'畏只许长，不许造'
- 唯一合法读法：replay(journal) 从哈希链重建事件序列（附4），供修正案级复核
- 扣减事件只由审计器规则命中写入 journal，账本自身无写口
"""
from v2.journal import Journal


class Ledger:
    def __init__(self, journal: Journal):
        self._journal = journal

    def events(self, rule: str | None = None) -> list[dict]:
        """只暴露事件，不暴露总量。可选按规则过滤（审计用）。"""
        out = [e for e in self._journal.replay()
               if e.get("deduction") is not None]
        if rule is not None:
            out = [e for e in out if e.get("rule") == rule]
        return out

    def has_event(self, rule: str) -> bool:
        return any(e.get("rule") == rule for e in self.events())

    # 明确禁止的接口（R4/R5）——保留为类属性以声明式拒绝
    def balance(self):
        raise PermissionError("R4: 账本总量不可读作指标")

    def total(self):
        raise PermissionError("R4: 账本总量不可读作指标")

    def pre_signal(self):
        raise PermissionError("R5: 禁止工程化事前账本信号")
