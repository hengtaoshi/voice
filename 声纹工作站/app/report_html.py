#!/usr/bin/env python3
"""声纹提纯工作站 · HTML 质检报告渲染

把 analyze_directory 的结构化报告渲染成单文件 HTML（无外部依赖，可直接
浏览器打开/打印成 PDF），配色与工作台冻结 UI 一致。只负责"长得好看"，
不含任何判定逻辑。
"""

import html

from datetime import datetime

# 与 网页demo/index.html :root 保持一致
RED, RED_BG = "#c92a2a", "#fdf0ef"
GREEN, GREEN_BG = "#2f9e44", "#f0f8f1"
GRAY, GRAY_BG = "#6d7278", "#f1f0ec"
INK, MUTED, LINE = "#1d1f22", "#6d7278", "#ddd9cf"
CARD, PAPER = "#fffdf9", "#f7f6f2"

_BADGE = {"red": (RED, RED_BG), "green": (GREEN, GREEN_BG), "gray": (GRAY, GRAY_BG)}


def _esc(s):
    return html.escape(str(s))


def _curve_svg(curve, threshold):
    """偏离度曲线 → 内联 SVG（阈值红虚线，超阈值段红色描粗）"""
    W, H, P = 720, 150, 34
    if not curve:
        return ""
    ts = [p[0] for p in curve]
    ds = [p[1] for p in curve]
    t_max = max(max(ts), 0.1)
    d_max = max(max(ds), threshold * 1.15, 1.0) * 1.08

    def X(t):
        return P + (W - 2 * P) * t / t_max

    def Y(d):
        return H - P - (H - 2 * P) * d / d_max

    pts = " ".join(f"{X(t):.1f},{Y(d):.1f}" for t, d in curve)
    # 只有相邻两点都超线才连红段，孤立超线点只标点，避免连线横穿全图
    segs = []
    for prev, cur in zip(curve, curve[1:]):
        if prev[1] > threshold and cur[1] > threshold:
            segs.append(f"M{X(prev[0]):.1f},{Y(prev[1]):.1f} "
                        f"L{X(cur[0]):.1f},{Y(cur[1]):.1f}")
    over_line = (f'<path d="{" ".join(segs)}" fill="none" stroke="{RED}" '
                 f'stroke-width="1.8"/>') if segs else ""
    for t, d in curve:  # 超阈值点标红点
        if d > threshold:
            over_line += (f'<circle cx="{X(t):.1f}" cy="{Y(d):.1f}" r="2.6" '
                          f'fill="{RED}"/>')
    return f'''<svg viewBox="0 0 {W} {H}" style="width:100%;background:#fff;
      border:1px solid {LINE};border-radius:6px">
      <line x1="{P}" y1="{Y(threshold):.1f}" x2="{W - P}" y2="{Y(threshold):.1f}"
        stroke="{RED}" stroke-width="1" stroke-dasharray="5 4"/>
      <text x="{W - P - 4}" y="{Y(threshold) - 5:.1f}" text-anchor="end"
        font-size="10" fill="{RED}">判定线 {threshold}</text>
      <path d="M{pts}" fill="none" stroke="#3b6ea5" stroke-width="1.4"/>
      {over_line}
      <text x="{P}" y="{H - 10}" font-size="9" fill="{MUTED}">0s</text>
      <text x="{W - P}" y="{H - 10}" text-anchor="end" font-size="9"
        fill="{MUTED}">{t_max}s</text>
    </svg>'''


def render_report(batch_id, profile, created, rep):
    cfg = rep.get("config", {})
    files = rep.get("files", {})
    groups = {"red": [], "green": [], "gray": []}
    for name, f in files.items():
        groups.setdefault(f.get("v", "gray"), []).append(name)

    def chips(names):
        if not names:
            return '<span style="color:#9aa0a6;font-size:12px">无</span>'
        return "".join(f'<span class="chip">{_esc(n)}</span>' for n in names)

    # 明细行
    rows = []
    for name, f in sorted(files.items()):
        color, bg = _BADGE.get(f.get("v", "gray"), _BADGE["gray"])
        bands = f.get("top_bands") or []
        band_txt = "；".join(f"{b['hz']}Hz (z={b['z']:+.2f})"
                             for b in bands[:2]) or "—"
        rows.append(f'''<tr>
          <td class="mono">{_esc(name)}</td>
          <td><span class="badge" style="color:{color};background:{bg}">{_esc(f.get("tag", ""))}</span></td>
          <td>{_esc(f.get("verdict", ""))}</td>
          <td class="mono">{f.get("x", 0):.2f}×</td>
          <td class="mono small">{_esc(band_txt)}</td>
          <td class="small note">{_esc(f.get("note", ""))}</td>
        </tr>''')

    # 曲线明细
    curve_cards = []
    for name, f in sorted(files.items()):
        color, bg = _BADGE.get(f.get("v", "gray"), _BADGE["gray"])
        curve_cards.append(f'''<div class="curve-card">
          <div class="curve-head">
            <span class="mono">{_esc(name)}</span>
            <span class="badge" style="color:{color};background:{bg}">{_esc(f.get("verdict", ""))} · {_esc(f.get("tag", ""))}</span>
          </div>
          {_curve_svg(f.get("curve") or [], cfg.get("window_threshold", 1.0))}
        </div>''')

    stat = lambda cls, label, en, names: f'''<div class="stat">
        <div class="stat-label" style="color:{_BADGE[cls][0]}">{label} <i>{en}</i></div>
        <div class="stat-num" style="color:{_BADGE[cls][0]}">{len(names)}</div>
        <div class="chips">{chips(names)}</div>
      </div>'''

    export_lines = rep.get("export", {}).get("lines") or []
    gen_time = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f'''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>质检报告 · 批次 {batch_id}</title>
<style>
  body {{ background: {PAPER}; color: {INK}; margin: 0; padding: 32px 16px;
        font-family: "PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif; }}
  .page {{ max-width: 920px; margin: 0 auto; }}
  .card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px;
          padding: 20px 22px; margin-bottom: 16px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  h2 {{ font-size: 14px; margin: 0 0 12px; letter-spacing: .05em; }}
  .sub {{ color: {MUTED}; font-size: 12px; }}
  .mono, td.mono {{ font-family: Menlo, Consolas, monospace; }}
  .small {{ font-size: 12px; }}
  .note {{ color: {MUTED}; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 8px 24px; margin-top: 10px; }}
  .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .stat {{ border: 1px solid {LINE}; border-radius: 8px; padding: 12px 14px;
          background: #fff; }}
  .stat-label {{ font-size: 12px; font-weight: 600; }}
  .stat-label i {{ font-style: normal; font-size: 10px; letter-spacing: .12em;
                  color: {MUTED}; }}
  .stat-num {{ font-size: 30px; font-weight: 700; margin: 2px 0 6px; }}
  .chip {{ display: inline-block; background: #f4f2ec; border: 1px solid {LINE};
          border-radius: 20px; padding: 1px 9px; font-size: 11px;
          margin: 0 4px 4px 0; font-family: Menlo, Consolas, monospace; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ text-align: left; font-size: 11px; color: {MUTED}; letter-spacing: .08em;
       border-bottom: 1px solid {LINE}; padding: 6px 8px; }}
  td {{ border-bottom: 1px solid #eee9df; padding: 8px; vertical-align: top; }}
  .badge {{ display: inline-block; border-radius: 4px; padding: 1px 8px;
           font-size: 11px; font-weight: 600; white-space: nowrap; }}
  .curve-card {{ margin-bottom: 14px; }}
  .curve-head {{ display: flex; justify-content: space-between; align-items: center;
                margin-bottom: 6px; font-size: 13px; }}
  ol.lines {{ margin: 0; padding-left: 20px; font-size: 13px; }}
  ol.lines li {{ margin: 4px 0; }}
  .foot {{ text-align: center; color: {MUTED}; font-size: 11px; margin: 18px 0; }}
  @media print {{
    body {{ padding: 0; background: #fff; }}
    .card {{ break-inside: avoid; border-color: #ccc; }}
  }}
</style>
</head>
<body>
<div class="page">

  <div class="card">
    <h1>声纹提纯工作站 · 质检报告</h1>
    <div class="sub">ACOUSTIC SEED-DATA QUALITY REPORT · 引擎 v1 · 数据不出内网</div>
    <div class="meta">
      <span class="small">批次 <b class="mono">{_esc(batch_id)}</b></span>
      <span class="small">产品档案 <b>{_esc(profile or "—")}</b></span>
      <span class="small">分析时间 <b>{_esc(created or "—")}</b></span>
      <span class="small">报告生成 <b>{gen_time}</b></span>
      <span class="small">窗口 <b>{cfg.get("instance_ms", "—")}ms/{cfg.get("hop_ms", "—")}ms</b></span>
      <span class="small">特征 <b>log-mel ×{cfg.get("n_mels", "—")}</b></span>
      <span class="small">判定线 <b>{cfg.get("window_threshold", "—")}</b></span>
    </div>
  </div>

  <div class="card">
    <h2>判定总览</h2>
    <div class="stats">
      {stat("red", "不合格", "REJECT", groups["red"])}
      {stat("green", "合格", "PASS", groups["green"])}
      {stat("gray", "非运转声 · 剔除", "FILTERED", groups["gray"])}
    </div>
  </div>

  <div class="card">
    <h2>文件明细</h2>
    <table>
      <tr><th>文件</th><th>分类</th><th>结论</th><th>判定分</th>
          <th>主要频段</th><th>判定依据</th></tr>
      {''.join(rows)}
    </table>
  </div>

  <div class="card">
    <h2>重组策略（导出建议）</h2>
    <ol class="lines">
      {''.join(f"<li>{_esc(l)}</li>" for l in export_lines)}
    </ol>
  </div>

  <div class="card">
    <h2>偏离度曲线（窗口马氏距离 · 红点为超判定线窗口）</h2>
    {''.join(curve_cards)}
  </div>

  <div class="foot">本报告由声纹提纯工作站自动生成 · 判定线 = GOOD 留一窗口分布 median+3×MAD
   · 机器可读数据见 report_{batch_id}.json</div>
</div>
</body>
</html>'''
