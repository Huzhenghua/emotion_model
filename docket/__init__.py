# -*- coding: utf-8 -*-
"""案卷包（操作者侧 append-only 哈希链记录）与试探前置检查器。

- docket.Docket：append / verify_chain / replay / read_all
- gate.require(probe_id, docket_path, prereg_path)：三条齐备才放行
- 红线：不存她的内部读数；本包不得进入她的上下文或任何评估脚本的输入。
"""
from .docket import ChainError, Docket, DocketError, SchemaViolation
from .gate import require

__all__ = ["Docket", "DocketError", "SchemaViolation", "ChainError", "require"]
