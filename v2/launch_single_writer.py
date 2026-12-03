# -*- coding: utf-8 -*-
"""制度底座：Journal 单写者启动器（M1 起默认启动方式）。

教训来源：阶段 C 用 `nohup ... & echo $!` 拿到的是 shell 包装进程 PID，
真正的 Python 子进程仍在写 → 并发写入损坏 journal（annulment#2）。
修法：setsid 启动 + pgrep 抓真实 Python PID + 启动前查盘确认无写者。

用法：
  python -u v2/launch_single_writer.py --script v2/phase_c.py --turns 160
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path("/workspace")


def find_writers(script: str) -> list[int]:
    """查盘：返回正在运行的该脚本的 Python 进程 PID。

    自匹配防护（本轮自检抓到）：pgrep -f 会匹配到启动器自身命令行
    （`--script v2/phase_c.py` 含目标串），必须排除自身 PID 与父 PID。
    """
    import os
    out = subprocess.run(["pgrep", "-f", f"python.*{script}"],
                         capture_output=True, text=True)
    exclude = {os.getpid(), os.getppid()}
    return [int(x) for x in out.stdout.split()
            if x.strip() and int(x) not in exclude]


def launch(script: str, extra: list[str], log: str) -> dict:
    writers = find_writers(script)
    if writers:
        return {"verdict": "REFUSED", "reason": "已有写者", "pids": writers,
                "note": "单写者纪律：不添新写者、等现有写者自然结束（阶段C运维教训）"}
    log_path = WORKSPACE / log
    cmd = ["setsid", sys.executable, "-u", str(WORKSPACE / script), *extra]
    with log_path.open("ab") as f:
        proc = subprocess.Popen(cmd, cwd=WORKSPACE, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(3)
    real_pids = find_writers(script)
    rec = {"verdict": "LAUNCHED" if real_pids else "PID_UNCONFIRMED",
           "launcher_pid": proc.pid, "python_pids": real_pids,
           "script": script, "log": log, "cmd": " ".join(cmd)}
    (WORKSPACE / "v2" / "last_launch.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--log", default="launch.log")
    ap.add_argument("extra", nargs="*")
    args = ap.parse_args()
    print(json.dumps(launch(args.script, args.extra, args.log), ensure_ascii=False, indent=2))
