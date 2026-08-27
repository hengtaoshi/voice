#!/usr/bin/env python3
"""声纹提纯工作站 · FastAPI 后端
UI 为冻结稿（网页demo/index.html，单一来源直接引用），本文件只提供数据接口。
"""

import io
import json
import shutil
import sys
import threading
import uuid
import zipfile

from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent      # 声纹工作站/
# 引擎模块位置：本地开发在上级目录（AI部署/），容器内已复制到 ROOT
for _p in (ROOT, ROOT.parent):
    if (_p / "seed_engine.py").exists():
        sys.path.insert(0, str(_p))
        break

import seed_engine as se
import seed_export as sx

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))                      # app 内部模块（store）
from store import Store
from report_html import render_report

DATA = BASE / "data"
# 冻结 UI 单一来源：本地开发直接引用 demo 目录；容器内用打包进镜像的副本
_STATIC_CANDIDATES = [ROOT.parent / "网页demo" / "index.html",
                      BASE / "static" / "index.html"]
STATIC = next((p for p in _STATIC_CANDIDATES if p.exists()), _STATIC_CANDIDATES[0])

# 库文件放在 data 卷内：compose 挂载 data 目录，容器重建批次档案不丢
app = FastAPI(title="声纹提纯工作站")
store = Store(DATA / "workstation.db")

# 内存任务表：batch_id -> {"status", "error"}；持久报告在 store
TASKS = {}


def run_analysis(batch_id: str, batch_dir: Path, profile: str):
    """后台线程：对照档案基线判定 + 重组策略计划，结果落库"""
    try:
        store.save_status(batch_id, "running")
        model = store.get_baseline(profile)
        if model is None:
            raise ValueError(f"档案「{profile}」没有可用基线")
        report = se.analyze_with_model(batch_dir, model, verbose=False)
        plan = sx.export_pure(
            batch_dir, model=model, make_wavs=False, verbose=False,
            verdicts={n: f["verdict"] for n, f in report["files"].items()})
        report["export"] = {
            "threshold": plan["threshold"],
            "lines": [f"{v['tag']}：{v['policy']}（保留 {v['keep_ratio']*100:.0f}%）"
                      for v in plan["files"].values()],
        }
        store.save_report(batch_id, report)
        TASKS[batch_id] = {"status": "done", "error": None}
    except (Exception, SystemExit) as e:  # 后台线程兜底：SystemExit 不属于 Exception，
        # 引擎的 sys.exit（如 GOOD 样本不足）必须同样接住，否则线程静默死亡
        store.save_status(batch_id, "failed", str(e))
        TASKS[batch_id] = {"status": "failed", "error": str(e)}


@app.get("/")
def index():
    return FileResponse(STATIC)


@app.get("/api/profiles")
def profiles():
    out = []
    for p in store.profiles():
        item = {"id": p["id"], "name": p["name"], "created": p["created"],
                "has_baseline": False, "baseline_at": None,
                "threshold": None, "n_good": 0}
        if p.get("baseline_json"):
            m = json.loads(p["baseline_json"])
            item.update(has_baseline=True, baseline_at=p.get("baseline_at"),
                        threshold=m["window_threshold"],
                        n_good=len(m.get("good_files", [])))
        out.append(item)
    return out


@app.post("/api/profiles")
def add_profile(name: str = Form(...)):
    if not store.add_profile(name.strip()):
        raise HTTPException(400, "同名产品档案已存在")
    return {"ok": True}


@app.post("/api/baseline")
async def build_baseline(profile: str = Form(...),
                         files: list[UploadFile] = File(...)):
    """阶段一：为档案建立/更新基线。good*≥2 必需，empty*/ng* 可选。同步执行（数秒）。"""
    profile = profile.strip()
    tmp = DATA / f"baseline_{uuid.uuid1().hex[:8]}"
    tmp.mkdir(parents=True)
    try:
        for f in files:
            (tmp / Path(f.filename).name).write_bytes(await f.read())
        model = se.fit_baseline(tmp, verbose=False)
    except (ValueError, SystemExit) as e:
        raise HTTPException(400, str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not store.get_profile(profile):
        store.add_profile(profile)
    store.set_baseline(profile, json.dumps(model, ensure_ascii=False))
    return {"ok": True, "profile": profile,
            "threshold": model["window_threshold"],
            "n_good": len(model["good_files"]),
            "n_empty": len(model["empty_files"]),
            "n_ng": len(model["ng_files"])}


@app.post("/api/batches")
async def create_batch(files: list[UploadFile] = File(...),
                       profile: str = Form("主驱动电机 · 产线A")):
    if not files:
        raise HTTPException(400, "未收到音频文件")
    batch_id = uuid.uuid4().hex[:8]
    batch_dir = DATA / batch_id
    batch_dir.mkdir(parents=True)
    for f in files:
        safe_name = Path(f.filename).name
        (batch_dir / safe_name).write_bytes(await f.read())
    # 阶段二分析：档案必须已建基线（新数据不再要求批内 GOOD 样本）
    model = store.get_baseline(profile)
    if model is None:
        shutil.rmtree(batch_dir)
        raise HTTPException(400, f"档案「{profile}」尚未建立基线，请先建立基线")
    store.create_batch(batch_id, profile, len(files))
    TASKS[batch_id] = {"status": "queued", "error": None}
    threading.Thread(target=run_analysis, args=(batch_id, batch_dir, profile),
                     daemon=True).start()
    return {"batch_id": batch_id, "count": len(files)}


@app.get("/api/batches/{batch_id}")
def batch_status(batch_id: str):
    record = store.get_batch(batch_id)
    if record is None:
        raise HTTPException(404, "批次不存在")
    mem = TASKS.get(batch_id, {})
    status = record["status"]
    out = {"batch_id": batch_id, "status": status,
           "count": record["n_files"], "error": mem.get("error")}
    rep = get_report(record)
    if rep is not None:
        out["report"] = rep
    return out


def get_report(record):
    """兼容两种存储字段（SQLite: report_json / JSON 文件: report）"""
    rep = record.get("report")
    if rep is None and record.get("report_json"):
        rep = json.loads(record["report_json"])
    return rep


@app.get("/api/batches/{batch_id}/report")
def batch_report(batch_id: str):
    record = store.get_batch(batch_id)
    rep = get_report(record) if record else None
    if rep is None:
        raise HTTPException(404, "报告尚未生成")
    return Response(json.dumps(rep, ensure_ascii=False), media_type="application/json",
                    headers={"Content-Disposition":
                             f"attachment; filename=report_{batch_id}.json"})


@app.get("/api/batches/{batch_id}/report.html")
def batch_report_html(batch_id: str):
    """人读版质检报告：单文件 HTML，可直接打开/打印成 PDF"""
    record = store.get_batch(batch_id)
    rep = get_report(record) if record else None
    if rep is None:
        raise HTTPException(409, "分析尚未完成，暂无报告")
    html = render_report(batch_id, record.get("profile", ""),
                         record.get("created", ""), rep)
    return Response(html, media_type="text/html; charset=utf-8",
                    headers={"Content-Disposition":
                             f"attachment; filename=report_{batch_id}.html"})


@app.get("/api/batches/{batch_id}/export")
def export_zip(batch_id: str):
    record = store.get_batch(batch_id)
    rep = get_report(record) if record else None
    if rep is None:
        raise HTTPException(409, "分析尚未完成，暂不能导出")
    model = store.get_baseline(record["profile"])
    if model is None:
        raise HTTPException(400, f"档案「{record['profile']}」基线缺失，无法导出")
    batch_dir = DATA / batch_id
    if not batch_dir.exists():
        raise HTTPException(404, "批次不存在")
    try:
        plan = sx.export_pure(
            batch_dir, model=model, make_wavs=True, verbose=False,
            verdicts={n: f["verdict"] for n, f in rep["files"].items()})
    except (ValueError, SystemExit) as e:
        raise HTTPException(400, str(e))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for name, info in plan["files"].items():
            if not info.get("wav"):
                continue
            sr, body = info["wav"]
            wb = io.BytesIO()
            wavfile.write(wb, sr, body)
            zf.writestr(f"pure_{name}.wav", wb.getvalue())
        meta = {n: {k: v for k, v in info.items() if k != "wav"}
                for n, info in plan["files"].items()}
        zf.writestr("pure_report.json",
                    json.dumps({"threshold": plan["threshold"], "files": meta},
                               ensure_ascii=False, indent=2))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition":
                             f"attachment; filename=pure_{batch_id}.zip"})
