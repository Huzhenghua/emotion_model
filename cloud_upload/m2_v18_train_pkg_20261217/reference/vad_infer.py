# -*- coding: utf-8 -*-
"""mia-vad-2b 调用脚本：输入中文文本，输出 VAD（效价/唤醒度/支配度）及对应文本。

用法：
  python vad_infer.py "这家店的服务真的没话说"            # 单条文本
  python vad_infer.py --file input.txt                  # 批量：每行一条文本
  python vad_infer.py                                    # 交互模式：逐条输入，空行退出

输出：
  单条模式打印到控制台；批量模式额外写入 result_vad_YYYYMMDD_HHMMSS.md
"""

import argparse
import datetime
import json
import re
import sys
from pathlib import Path

MODEL_DIR = Path(r"D:\Program Files (x86)\Trae_project\mia-vad-2b\final")
QUESTIONS_PATH = Path(r"D:\Program Files (x86)\Trae_project\mia-vad-2b\questions.json")
MAX_CHARS = 512  # README：截到 512 字

QUESTIONS = None
_DECIDER = None


def patch_prefix_cache():
    """兼容补丁：transformers>=5.23 的 qwen3_5 线性注意力层改用
    get_conv_state / get_recurrent_state / is_recording_past 三方法接口，
    decider 1.10.0 的 PrefixCache 只实现了旧接口（update_conv_state 等）。
    按 PrefixCache 的语义（只读前缀缓存）补齐新接口，结果与旧版 transformers 一致。"""
    from decider.schema_engine import PrefixCache

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv[layer_idx]

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.layers[layer_idx].recurrent_states[state_idx]

    def is_recording_past(self, layer_idx=None):
        return False  # 只读缓存，前缀已固定，不记录新的过去状态

    PrefixCache.get_conv_state = get_conv_state
    PrefixCache.get_recurrent_state = get_recurrent_state
    PrefixCache.is_recording_past = is_recording_past


patch_prefix_cache()


def get_decider():
    """懒加载模型（约3.8G bf16权重），进程内只加载一次。"""
    global QUESTIONS, _DECIDER
    if _DECIDER is None:
        from decider.infer import Decider
        from decider.schema_engine import SchemaEngine

        d = Decider(str(MODEL_DIR))
        # 按 README 关闭 CUDA 图：六道题各带前缀缓存，CUDA 图按（批大小,长度档）抓图，长短不一的文本多时容易占满显存
        d._se = SchemaEngine(d.eng, use_graphs=False, chat=d.chat)
        QUESTIONS = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        _DECIDER = d
    return _DECIDER


def normalize_text(text: str) -> str:
    """与训练一致的轻量归一化：压缩连续空白，去首尾，截断到512字。"""
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CHARS]


def analyze(text: str) -> dict:
    """对单条文本做六项情绪判定，返回包含 VAD 的结构化结果。

    - 打分题（valence/arousal/dominance/intensity）取各档概率的期望
    - valence 额外 -3 映射到 −3～+3（README 口径）
    - 主导情绪按 p^(1.04/1.2) 换温后归一，取 argmax
    """
    d = get_decider()
    norm = normalize_text(text)
    answers = d.schema(QUESTIONS).batch([norm])[0]["answers"]

    def expectation(key):
        return sum(int(k) * p for k, p in answers[key]["probabilities"].items())

    raw = answers["emotion"]["probabilities"]
    w = {k: p ** (1.04 / 1.2) for k, p in raw.items()}
    s = sum(w.values())
    emotion_norm = {k: v / s for k, v in w.items()}

    return {
        "text": text,
        "valence": round(expectation("valence") - 3, 3),   # −3 ~ +3
        "arousal": round(expectation("arousal"), 3),        # 0 ~ 4
        "dominance": round(expectation("dominance"), 3),    # 0 ~ 4
        "intensity": round(expectation("intensity"), 3),    # 0 ~ 3
        "sentiment": max(answers["sentiment"]["probabilities"],
                         key=answers["sentiment"]["probabilities"].get),
        "emotion": max(emotion_norm, key=emotion_norm.get),
        "sentiment_probabilities": {k: round(v, 4) for k, v in
                                    answers["sentiment"]["probabilities"].items()},
        "emotion_probabilities": {k: round(v, 4) for k, v in emotion_norm.items()},
    }


def fmt(r: dict) -> str:
    return (f"V={r['valence']:+.2f}  A={r['arousal']:.2f}  D={r['dominance']:.2f}  "
            f"[{r['sentiment']}/{r['emotion']}]  「{r['text']}」")


def save_markdown(results):
    now = datetime.datetime.now()
    out = Path(__file__).resolve().parent / f"result_vad_{now:%Y%m%d_%H%M%S}.md"
    lines = [
        "# mia-vad-2b VAD 评测结果",
        "",
        f"- **评测时间**: {now:%Y-%m-%d %H:%M:%S}",
        f"- **条数**: {len(results)}",
        "",
        "| # | 文本 | Valence(−3~+3) | Arousal(0~4) | Dominance(0~4) | 三分类 | 主导情绪 | 强度(0~3) |",
        "|---|------|------|------|------|------|------|------|",
    ]
    for i, r in enumerate(results, 1):
        t = r["text"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {i} | {t} | {r['valence']:+.2f} | {r['arousal']:.2f} | "
                     f"{r['dominance']:.2f} | {r['sentiment']} | {r['emotion']} | {r['intensity']:.2f} |")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="mia-vad-2b VAD 推理")
    ap.add_argument("texts", nargs="*", help="要分析的文本（可多条）")
    ap.add_argument("--file", help="批量模式：每行一条文本的文件路径")
    args = ap.parse_args()

    texts = []
    if args.file:
        texts = [ln.strip() for ln in Path(args.file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    elif args.texts:
        texts = args.texts
    else:
        print("交互模式：输入文本回车分析，直接回车退出")
        while True:
            try:
                t = input("> ").strip()
            except EOFError:
                break
            if not t:
                break
            print(fmt(analyze(t)))
        return

    results = [analyze(t) for t in texts]
    for r in results:
        print(fmt(r))
    out = save_markdown(results)
    print(f"结果已写入: {out}")


if __name__ == "__main__":
    main()
