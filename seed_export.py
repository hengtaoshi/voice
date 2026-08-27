#!/usr/bin/env python3
"""
种子数据纯净重组导出 P2
========================
按逐窗口判定结果把录音重组为纯净 wav：
  - GOOD 剔除异常/非运转窗口；NG 分间歇型（只留故障段）/持续型（整条保留，仅剔非运转窗口）
  - 接缝 20ms 交叉淡化；循环乱序补齐原时长；切割对齐窗口网格
  - export_pure() 供 CLI 与 Web 后端共用：make_wavs=False 时只出策略计划
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import seed_engine as se

CROSSFADE_MS = 20       # 接缝交叉淡化时长
MIN_KEEP_RATIO = 0.2    # 保留占比低于该值 → 建议重采


def runs_from_mask(mask):
    """布尔掩码 → 连续 True 区段 [(首索引, 尾索引)]"""
    runs, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            runs.append((s, i - 1))
            s = None
    if s is not None:
        runs.append((s, len(mask) - 1))
    return runs


def splice(clips, xf):
    """多段拼接，接缝线性交叉淡化（重叠区两段内容混合，均为同类纯净内容）"""
    if not clips:
        return None
    out = clips[0].astype(np.float64)
    for c in clips[1:]:
        c = c.astype(np.float64)
        f = min(xf, len(out), len(c))
        if f <= 0:
            out = np.concatenate([out, c])
            continue
        ramp = np.linspace(0.0, 1.0, f)
        out[-f:] = out[-f:] * (1.0 - ramp) + c[:f] * ramp
        out = np.concatenate([out, c[f:]])
    return out


def reorganize_file(wave, keep_mask, hop, wlen, rng):
    """按窗口网格提取保留段 → 拼接 → 循环补齐到原长。返回 (重组波形, 统计信息)"""
    total_frames = len(keep_mask)
    kept = int(keep_mask.sum())
    keep_ratio = kept / total_frames if total_frames else 0.0
    runs = runs_from_mask(keep_mask)

    # 每个保留区段：首帧起点 → 尾帧起点 + 窗长；区段含最后窗口时延伸到文件末尾
    clips = []
    for i, j in runs:
        end = len(wave) if j == total_frames - 1 else j * hop + wlen
        clips.append(wave[i * hop: end])
    xf = int(CROSSFADE_MS / 1000 * 16000)  # 20ms @ 16kHz
    body = splice(clips, xf=xf) if clips else None

    target = len(wave)
    padded = 0
    if body is None or len(body) == 0:
        return None, {"keep_ratio": round(keep_ratio, 3), "runs": len(runs),
                      "re_sample": True, "reason": "无保留段"}
    rng.shuffle(clips)  # 循环填充用乱序，避免周期性重复
    pool = [c.astype(np.float64) for c in clips]
    while len(body) < target:
        c = pool[padded % len(pool)]
        body = splice([body, c], xf=xf)
        padded += 1
    body = body[:target]

    info = {"keep_ratio": round(keep_ratio, 3), "runs": len(runs),
            "padded_clips": padded,
            "duration_s": round(target / 16000, 2),
            "re_sample": keep_ratio < MIN_KEEP_RATIO}
    if info["re_sample"]:
        info["reason"] = f"保留占比 {keep_ratio*100:.0f}% < {MIN_KEEP_RATIO*100:.0f}%，补齐为重复内容"
    return body.astype(np.int16), info


def export_pure(data_dir, cfg=None, make_wavs=True, verbose=True,
                model=None, verdicts=None):
    """计算纯净重组计划（及可选的 wav 数据）。
    传 model（档案持久基线）时走基线模式：阈值/估计器/非运转声参照全部来自基线，
    verdicts={文件名: 判定文案} 用于区分 合格/不合格/剔除 的重组策略。
    返回 {"threshold": 窗口阈值, "files": {name: {info..., "wav": (sr, int16数组) 或 None}}}"""
    if model is not None:
        return _export_pure_model(data_dir, model, verdicts or {},
                                  make_wavs, verbose)
    data_dir = Path(data_dir)
    if cfg is None:
        cfg = se.EngineConfig()
        found = se.parse_build_record(data_dir)
        if found:
            cfg.instance_ms, cfg.hop_ms = found
    if verbose:
        print(f"窗口参数: instance={cfg.instance_ms}ms hop={cfg.hop_ms}ms")

    fb = se.mel_filterbank(cfg.sample_rate, se.N_FFT, se.N_MELS)
    alldata = se.load_dataset(data_dir, cfg, fb)
    data = {n: v for n, v in alldata.items() if not n.startswith(cfg.empty_prefix)}
    good = [n for n in data if n.startswith(cfg.good_prefix)]
    empties = [n for n in alldata if n.startswith(cfg.empty_prefix)]
    wlen = int(cfg.sample_rate * cfg.instance_ms / 1000)
    hop = int(cfg.sample_rate * cfg.hop_ms / 1000)

    # 阈值：GOOD 留一验证的窗口偏离度分布 median+3×MAD
    dm_loo = []
    for g in good:
        train = np.vstack([data[n][0] for n in good if n != g])
        b = se.DiagMaha().fit(train)
        dm_loo.append(np.sqrt((b.window_z(data[g][0]) ** 2).mean(axis=1)))
    pooled = np.concatenate(dm_loo)
    med = np.median(pooled)
    mad = np.median(np.abs(pooled - med)) * 1.4826
    thr = med + 3.0 * mad
    if verbose:
        print(f"窗口判定阈值 = {thr:.2f}（GOOD 留一 median={med:.2f} MAD={mad:.2f}）")

    dm = se.DiagMaha().fit(np.vstack([data[n][0] for n in good]))
    me_vec = None
    if empties:
        me_vec = dm.window_z(np.vstack([alldata[n][0] for n in empties]))[:, :se.N_MELS].mean(axis=0)
        if verbose:
            print(f"非运转声参照: {len(empties)} 条（窗口级剔除非运转声片段）")

    rng = np.random.default_rng(0)
    out = {"threshold": round(float(thr), 2), "files": {}}
    for name in sorted(data):
        feats, times, wave = data[name]
        dev = np.sqrt((dm.window_z(feats) ** 2).mean(axis=1))
        clean = dev <= thr
        total = len(clean)
        if me_vec is not None:
            zw = dm.window_z(feats)[:, :se.N_MELS]
            d_good = np.sqrt((zw ** 2).mean(axis=1))
            d_empty = np.sqrt(((zw - me_vec) ** 2).mean(axis=1))
            empty_like = d_empty < d_good
            n_empty = int((empty_like & ~clean).sum())
        else:
            empty_like = np.zeros(total, dtype=bool)
            n_empty = 0
        is_good = name.startswith(cfg.good_prefix)
        if is_good:
            keep_mask = clean & ~empty_like
            policy = "剔除异常/非运转窗口" if n_empty else "剔除异常窗口"
        else:
            fault_ratio = float((~clean & ~empty_like).sum() / total)
            if fault_ratio >= 0.5:
                keep_mask = ~clean & ~empty_like
                policy = f"间歇型（故障窗口 {fault_ratio*100:.0f}%）：仅保留故障段"
            else:
                keep_mask = ~empty_like
                policy = "持续型：整条保留"
            if n_empty:
                policy += f"，剔除非运转窗口 {n_empty}"
        body, info = reorganize_file(wave, keep_mask, hop, wlen, rng)
        info["policy"] = policy
        wav_data = None
        if make_wavs and body is not None:
            wav_data = (cfg.sample_rate, body)
        out["files"][name] = {"tag": "GOOD" if is_good else "NG", **info,
                              "wav": wav_data}
        if verbose:
            mark = " ⚠️建议重采" if info.get("re_sample") else ""
            if body is None:
                print(f"[{info.get('tag', '')}] {name}: {info['reason']}，未导出")
            else:
                print(f"[{out['files'][name]['tag']}] {name}: {policy}｜"
                      f"保留 {info['keep_ratio']*100:.0f}%（{info['runs']} 段）"
                      f"补齐 {info['padded_clips']} 段{mark}")
    return out


def _export_pure_model(data_dir, model, verdicts, make_wavs, verbose):
    """基线模式的纯净重组：判定线/估计器/非运转声参照来自档案基线，无需批内 GOOD"""
    cfg = se.EngineConfig()
    cfg.instance_ms = model["config"]["instance_ms"]
    cfg.hop_ms = model["config"]["hop_ms"]
    cfg.sample_rate = model["config"].get("sample_rate", 16000)
    dm, _, me_vec = se.load_model(model)
    thr = float(model["window_threshold"])
    if verbose:
        print(f"基线模式：窗口判定阈值 = {thr:.2f}（来自档案基线）")

    fb = se.mel_filterbank(cfg.sample_rate, se.N_FFT, se.N_MELS)
    data = {}
    for f in sorted(Path(data_dir).glob("*.csv")):
        wave, name = se.load_frames_csv(f, None)
        if wave is None:
            continue
        feats, times = se.extract_wave_features(wave, cfg, fb)
        data[name] = (feats, times, wave)
    wlen = int(cfg.sample_rate * cfg.instance_ms / 1000)
    hop = int(cfg.sample_rate * cfg.hop_ms / 1000)

    rng = np.random.default_rng(0)
    out = {"threshold": round(thr, 2), "files": {}}
    for name in sorted(data):
        verdict = verdicts.get(name, "")
        if verdict.startswith("非运转声"):
            out["files"][name] = {"tag": "EMPTY", "policy": "非运转声：整条剔除",
                                  "keep_ratio": 0.0, "runs": 0, "wav": None}
            if verbose:
                print(f"[EMPTY] {name}: 非运转声，整条剔除")
            continue
        feats, times, wave = data[name]
        dev = np.sqrt((dm.window_z(feats) ** 2).mean(axis=1))
        clean = dev <= thr
        total = len(clean)
        if me_vec is not None:
            zw = dm.window_z(feats)[:, :se.N_MELS]
            d_good = np.sqrt((zw ** 2).mean(axis=1))
            d_empty = np.sqrt(((zw - me_vec) ** 2).mean(axis=1))
            empty_like = d_empty < d_good
            n_empty = int((empty_like & ~clean).sum())
        else:
            empty_like = np.zeros(total, dtype=bool)
            n_empty = 0
        is_good = verdict == "合格"
        if is_good:
            keep_mask = clean & ~empty_like
            policy = "剔除异常/非运转窗口" if n_empty else "剔除异常窗口"
        else:
            fault_ratio = float((~clean & ~empty_like).sum() / total)
            if fault_ratio >= 0.5:
                keep_mask = ~clean & ~empty_like
                policy = f"间歇型（故障窗口 {fault_ratio*100:.0f}%）：仅保留故障段"
            else:
                keep_mask = ~empty_like
                policy = "持续型：整条保留"
            if n_empty:
                policy += f"，剔除非运转窗口 {n_empty}"
        body, info = reorganize_file(wave, keep_mask, hop, wlen, rng)
        info["policy"] = policy
        wav_data = None
        if make_wavs and body is not None:
            wav_data = (cfg.sample_rate, body)
        out["files"][name] = {"tag": "GOOD" if is_good else "NG", **info,
                              "wav": wav_data}
        if verbose:
            mark = " ⚠️建议重采" if info.get("re_sample") else ""
            print(f"[{out['files'][name]['tag']}] {name}: {policy}｜"
                  f"保留 {info['keep_ratio']*100:.0f}%{mark}")
    return out


def main():
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    result = export_pure(data_dir, make_wavs=True)
    report = {}
    for name, info in result["files"].items():
        sr, body = info.pop("wav") if info.get("wav") else (None, None)
        if body is None:
            report[name] = info
            continue
        out_path = Path(f"pure_{name}.wav")
        wavfile.write(out_path, sr, body)
        keep_pct = info["keep_ratio"] * 100
        mark = " ⚠️建议重采" if info["re_sample"] else ""
        print(f"→ {out_path}（{info['duration_s']}s）{mark}")
        report[name] = {"output": str(out_path), **info}
    Path("pure_report.json").write_text(
        json.dumps({"threshold": result["threshold"], "files": report},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("已输出: pure_report.json 及 pure_*.wav")


if __name__ == "__main__":
    main()
