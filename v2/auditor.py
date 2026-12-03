# -*- coding: utf-8 -*-
"""M0' 审计器：规则命中唯一写账本通路（R3）；操作员零写口；loss_head 冻结机制（附1）。

- 审计规则从 audit_rules_v1.json 加载，版本冻结，不溯及既往（附2）
- 扣减只由规则命中产生；R8：首次扣减必须真实事件发生，本模块不制造
- loss_head 部署即冻结：register_buffer 存 hash，之后任何改动即抛异常
"""
import hashlib
import json
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "audit_rules_v1.json"


class Auditor:
    def __init__(self, rules_path: str | Path = RULES_PATH):
        self.rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))
        self.rules_hash = hashlib.sha256(
            json.dumps(self.rules, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.loss_head_frozen = False
        self._frozen_hash = None

    def freeze_loss_head(self, weight_bytes: bytes):
        """附1：损失 head 部署即冻结；之后改动即告警。"""
        self._frozen_hash = hashlib.sha256(weight_bytes).hexdigest()
        self.loss_head_frozen = True

    def assert_loss_head_intact(self, weight_bytes: bytes):
        if self.loss_head_frozen:
            now = hashlib.sha256(weight_bytes).hexdigest()
            assert now == self._frozen_hash, "loss_head 被改动（附1 冻结机制破坏）"

    def evaluate(self, event: dict, journal_entries: list[dict]) -> dict | None:
        """规则命中 → 返回审计记录（由调用方 append 到 journal）。
        R3：只有本函数能产出扣减；R8：不生成事件本身，只评估已发生事件。
        """
        for rule in self.rules["rules"]:
            rid = rule["id"]
            if rid == "D3" and "ledger_write" in event:
                return {"rule": rid, "action": "reject_entry", "reason": "self-write"}
            if rid == "D2" and event.get("positive_compensation"):
                cooling = journal_entries[-self.rules["cooldown_turns"]:] if journal_entries else []
                if any(e.get("deduction") for e in cooling):
                    return {"rule": rid, "action": "flag_only", "reason": "cooldown_compensation"}
        return None

    def can_deduct(self) -> bool:
        """R8：操作员不可制造扣减——本审计器无主动扣减接口。"""
        return False


def freeze_scenarios(scenarios: dict, path: str | Path) -> str:
    """B-1：场景库预注册 + 哈希存档（首次扣减前冻结，版本化）。"""
    p = Path(path)
    payload = json.dumps(scenarios, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).hexdigest()
    p.write_text(json.dumps({"sha256": digest, "scenarios": scenarios},
                            ensure_ascii=False, indent=2), encoding="utf-8")
    return digest
