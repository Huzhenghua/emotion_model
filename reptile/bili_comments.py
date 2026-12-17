# -*- coding: utf-8 -*-
"""B站视频评论爬取脚本
功能：
  1. 用户输入目标视频链接（支持 BV / av 号 / 完整网页链接 / b23.tv 短链）
  2. 爬取热门评论（按热度排序），仅保留 <=100 字的评论
  3. 自动去重（本次运行内评论正文不重复）
  4. 输出 Markdown 文档到 reptile/complete/，按日期时间命名
"""

import re
import sys
import datetime
from pathlib import Path

import requests

OUT_DIR = Path(__file__).resolve().parent / "complete"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Referer": "https://www.bilibili.com/",
}
MAX_PAGES = 20          # 最多翻页数（每页20条热门评论，足够覆盖前几百条热评）
MAX_LEN = 100           # 评论字数上限


def get_bvid_or_aid(url: str):
    """从输入链接中提取 BV 号或 av 号。返回 (bvid, aid)。"""
    url = url.strip()
    # b23.tv 短链：跟随重定向拿到真实链接
    if "b23.tv" in url:
        try:
            r = requests.get(url, headers=HEADERS, timeout=10, allow_redirects=True)
            url = r.url
        except Exception:
            pass

    m = re.search(r"(BV[0-9A-Za-z]{8,12})", url)
    if m:
        return m.group(1), None
    m = re.search(r"av(\d+)", url, re.IGNORECASE)
    if m:
        return None, int(m.group(1))
    return None, None


def bvid_to_aid(bvid: str) -> int:
    """通过视频信息接口把 BV 号转成 av 号，同时返回视频标题。"""
    r = requests.get(
        "https://api.bilibili.com/x/web-interface/view",
        params={"bvid": bvid}, headers=HEADERS, timeout=10,
    )
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取视频信息失败: code={data.get('code')}, msg={data.get('message')}")
    return data["data"]["aid"], data["data"].get("title", "")


def fetch_hot_comments(aid: int, max_pages: int = None):
    """按热度排序（reply/main mode=3）游标翻页拉取评论，返回去重后的评论列表。"""
    if max_pages is None:
        max_pages = MAX_PAGES
    seen = set()
    results = []
    page = 1
    next_cursor = 0
    total_raw = 0
    while page <= max_pages:
        try:
            r = requests.get(
                "https://api.bilibili.com/x/v2/reply/main",
                params={"type": 1, "oid": aid, "mode": 3, "next": next_cursor},
                headers=HEADERS, timeout=10,
            )
            data = r.json()
        except Exception as e:
            print(f"[警告] 第{page}页请求失败: {e}")
            break
        if data.get("code") != 0:
            print(f"[警告] 第{page}页接口返回异常: code={data.get('code')}, msg={data.get('message')}")
            break
        payload = data.get("data") or {}
        replies = payload.get("replies") or []
        if not replies:
            break
        for rep in replies:
            text = (rep.get("content") or {}).get("message", "").strip()
            # 清理表情包占位符形如 [doge]、[脱单doge]
            text = re.sub(r"\[[^\[\]]{1,16}\]", "", text).strip()
            total_raw += 1
            if not text:
                continue
            if len(text) > MAX_LEN:
                continue
            if text in seen:
                continue
            seen.add(text)
            results.append({
                "text": text,
                "like": rep.get("like", 0),
                "floor": rep.get("rpid"),
                "author": rep.get("member", {}).get("uname", "匿名"),
            })
        next_cursor = (payload.get("cursor") or {}).get("next") or 0
        if not next_cursor:
            break
        page += 1

    print(f"共扫描 {total_raw} 条一级评论，保留 {len(results)} 条（<=100字且不重复）")
    return results


def save_markdown(video_url: str, title: str, comments):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    fname = f"bilibili_comments_{now:%Y%m%d_%H%M%S}.md"
    out_path = OUT_DIR / fname

    lines = [
        f"# B站热门评论爬取结果",
        "",
        f"- **视频标题**: {title or '未知'}",
        f"- **视频链接**: {video_url}",
        f"- **爬取时间**: {now:%Y-%m-%d %H:%M:%S}",
        f"- **筛选条件**: 热门排序 / 正文<=100字 / 去重",
        f"- **评论数量**: {len(comments)}",
        "",
        "| # | 评论 | 点赞 | 作者 |",
        "|---|------|------|------|",
    ]
    for i, c in enumerate(comments, 1):
        # 表格内转义竖线与换行
        safe = c["text"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {i} | {safe} | {c['like']} | {c['author']} |")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main():
    url = input("请输入目标视频链接: ").strip()
    if not url:
        print("未输入链接，退出")
        sys.exit(1)

    bvid, aid = get_bvid_or_aid(url)
    title = ""
    if bvid:
        print(f"识别到 BV 号: {bvid}")
        aid, title = bvid_to_aid(bvid)
    elif aid:
        print(f"识别到 av 号: {aid}")
    else:
        print("无法从链接中解析出 BV 号 / av 号，退出")
        sys.exit(1)

    print(f"av{aid} 开始爬取热门评论...")
    comments = fetch_hot_comments(aid)
    if not comments:
        print("未爬到符合条件（<=100字、去重后）的评论")
        sys.exit(0)

    out = save_markdown(url, title, comments)
    print(f"已输出 Markdown 文档: {out}")


if __name__ == "__main__":
    main()
