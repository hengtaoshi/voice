#!/usr/bin/env python3
"""
种子数据提纯引擎 P1
====================
把 v1 验证过的分析流程封装成可复用引擎，新增：
  1. 窗口参数自动识别：优先从构建记录 datasets-*.txt 解析
     instance_length / classification_interval（服务器按数据自动决定，不再固定），
     解析不到用默认值，可用命令行参数覆盖
  2. 双估计器交叉验证：对角马氏距离 + 2-簇 GMM（纯 numpy EM 实现，无新依赖），
     取两者中"相对本底倍数"更高者作为判定依据
  3. 包络谱特征： Hilbert 包络谱的峰值比与主峰频率，
     针对轴承/转子类周期冲击故障
  4. 判定输出统一为"相对本底倍数"：>1.2 不合格 / 1.0~1.2 合格边缘 / <1.0 合格

用法：
  python3 seed_engine.py <数据目录>            # 自动找 datasets-*.txt
  python3 seed_engine.py <数据目录> --instance-ms 210 --hop-ms 100
"""

import argparse
import ast
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import stft, hilbert

# ---------------- 配置 ----------------
DEFAULT_INSTANCE_MS = 210
DEFAULT_HOP_MS = 100
N_MELS = 32  # 与已验证配置一致，勿改（48 会稀释频段偏离导致弱故障漏检）
N_FFT = 1024
VERDICT_NG = 1.05      # 相对本底倍数超过该值 → 不合格（判定线校准在 GOOD 本底与已知 NG 下限之间，
                       # 偏向 GOOD 侧：误判 NG 进训练的危害大于少用几条数据，无人工复核档）


@dataclass
class EngineConfig:
    instance_ms: int = DEFAULT_INSTANCE_MS
    hop_ms: int = DEFAULT_HOP_MS
    sample_rate: int = 16000
    good_prefix: str = "good"
    ng_prefix: str = "ng"
    empty_prefix: str = "empty"


# ---------------- 构建记录解析 ----------------
def parse_build_record(data_dir):
    """从 datasets-*.txt 构建记录解析平台窗口参数，返回 (instance_ms, hop_ms) 或 None"""
    for p in sorted(Path(data_dir).glob("datasets-*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore")
        m_i = re.search(r"instance_length:\s*(\d+(?:\.\d+)?)", text)
        m_h = re.search(r"classification_interval:\s*(\d+(?:\.\d+)?)", text)
        if m_i:
            ins = int(float(m_i.group(1)))
            hop = int(float(m_h.group(1))) if m_h else DEFAULT_HOP_MS
            return ins, hop
    return None


# ---------------- 数据读取 ----------------
def load_frames_csv(path, prefix_filter=None):
    """平台帧格式 csv → float32 波形；非数据文件返回 None。
    prefix_filter=None 时接收任意文件名（供"对照档案基线分析新数据"场景）"""
    name = Path(path).stem.split("(")[0]
    if prefix_filter and not name.startswith(prefix_filter):
        return None, name
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if "timestamp" not in r:
                return None, name
            rows.append((int(r["timestamp"]),
                         np.array(ast.literal_eval(r["microphone"]), dtype=np.float32)))
    rows.sort(key=lambda x: x[0])
    return np.concatenate([x[1] for x in rows]), name


# ---------------- 特征提取 ----------------
def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr, n_fft, n_mels):
    mel_pts = np.linspace(hz_to_mel(50.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (mid - lo),
                                   (hi - freqs) / (hi - mid)), 0, 1)
    return fb


def band_edges(sr, n_mels):
    mel_pts = np.linspace(hz_to_mel(50.0), hz_to_mel(sr / 2.0), n_mels + 2)
    return mel_to_hz(mel_pts)


def window_features(win, sr, fb):
    """单窗口特征：log-mel 频带能量 + 峭度 + 峰值因数 + 包络谱两特征"""
    win = win - win.mean()
    std = max(win.std(), 1e-9)
    win = win / std
    _, _, Z = stft(win, fs=sr, nperseg=N_FFT, noverlap=N_FFT // 2, boundary=None)
    power = (np.abs(Z) ** 2).mean(axis=1)
    logmel = np.log(fb @ power + 1e-12)
    z = win / std
    kurtosis = float(np.mean(z ** 4))
    crest = float(np.max(np.abs(win)) / np.sqrt(np.mean(win ** 2)))
    # 包络谱：Hilbert 包络 → 频谱，看调制周期性（轴承/转子类冲击故障）
    env = np.abs(hilbert(win))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env))
    med = max(np.median(spec[1:]), 1e-9)
    env_peak = float(np.log1p(np.max(spec[1:]) / med))      # 包络谱峰锐度
    env_top = float(np.argmax(spec) / max(len(spec), 2))    # 主调制频率（归一）
    return np.concatenate([logmel, [kurtosis, crest, env_peak, env_top]])


def extract_wave_features(wave, cfg, fb):
    wlen = int(cfg.sample_rate * cfg.instance_ms / 1000)
    hop = int(cfg.sample_rate * cfg.hop_ms / 1000)
    feats, times = [], []
    for start in range(0, len(wave) - wlen + 1, hop):
        feats.append(window_features(wave[start:start + wlen], cfg.sample_rate, fb))
        times.append(start / cfg.sample_rate)
    return np.array(feats), np.array(times)


# ---------------- 估计器 ----------------
class DiagMaha:
    """对角马氏距离估计器（已验证的主估计器）"""
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.var = X.var(axis=0) + 1e-6
        return self

    def window_z(self, X):
        return (X - self.mu) / np.sqrt(self.var)

    def file_score(self, X, n_mels):
        """文件分 = max over 梅尔频段 |窗口z时间均值|"""
        zm = np.abs(self.window_z(X)[:, :n_mels].mean(axis=0))
        b = int(np.argmax(zm))
        return float(zm[b]), b


class GMM2:
    """2-簇对角协方差 GMM（EM 迭代，纯 numpy），捕捉正常声音的多簇结构"""
    def fit(self, X, n_iter=40, seed=0):
        rng = np.random.default_rng(seed)
        proj = X @ rng.normal(size=X.shape[1])
        order = np.argsort(proj)
        half = len(order) // 2
        parts = [X[order[:half]], X[order[half:]]]
        self.comps = []
        for P in parts:
            self.comps.append({"w": len(P) / len(X),
                               "mu": P.mean(axis=0),
                               "var": P.var(axis=0) + 1e-2})
        for _ in range(n_iter):
            resp = self._responsibility(X)
            for k, c in enumerate(self.comps):
                r = resp[:, k]
                sw = r.sum() + 1e-9
                c["w"] = sw / len(X)
                c["mu"] = (r @ X) / sw
                c["var"] = (r @ (X - c["mu"]) ** 2) / sw + 1e-2
        return self

    def _responsibility(self, X):
        logp = []
        for c in self.comps:
            lp = (np.log(c["w"]) - 0.5 * np.sum(np.log(2 * np.pi * c["var"]))
                  - 0.5 * np.sum((X - c["mu"]) ** 2 / c["var"], axis=1))
            logp.append(lp)
        logp = np.array(logp).T
        logp -= logp.max(axis=1, keepdims=True)
        r = np.exp(logp)
        return r / (r.sum(axis=1, keepdims=True) + 1e-12)

    def file_score(self, X, n_mels=None):
        """文件分 = 各窗口到最近簇的（方差归一）距离的时间均值"""
        d = np.full(len(X), np.inf)
        for c in self.comps:
            dk = np.sqrt((((X - c["mu"]) ** 2) / c["var"]).mean(axis=1))
            d = np.minimum(d, dk)
        return float(d.mean()), -1


def load_dataset(data_dir, cfg, fb, need_good=True, need_others=True):
    """加载目录下全部数据文件 → {name: (feats, times, wave)}"""
    data = {}
    prefixes = (cfg.good_prefix, cfg.ng_prefix, cfg.empty_prefix)
    for f in sorted(Path(data_dir).glob("*.csv")):
        wave, name = load_frames_csv(f, prefixes)
        if wave is None:
            continue
        if name.startswith(cfg.empty_prefix) and not need_others:
            continue
        feats, times = extract_wave_features(wave, cfg, fb)
        data[name] = (feats, times, wave)
    return data


# ---------------- 主分析流程 ----------------
def analyze_directory(data_dir, cfg_override=None, verbose=True, write_outputs=True):
    """分析一个数据目录，返回结构化报告（含逐文件判定/曲线/论证文案），供 CLI 与 Web 后端共用"""
    data_dir = Path(data_dir)
    cfg = EngineConfig()
    if cfg_override:
        for k, v in cfg_override.items():
            if v:
                setattr(cfg, k, v)

    found = parse_build_record(data_dir)
    if found and not (cfg_override and cfg_override.get("instance_ms")):
        cfg.instance_ms, cfg.hop_ms = found
        src = "构建记录 datasets-*.txt"
    else:
        src = "默认值/命令行"
    if verbose:
        print(f"窗口参数: instance={cfg.instance_ms}ms hop={cfg.hop_ms}ms（来源: {src}）")

    fb = mel_filterbank(cfg.sample_rate, N_FFT, N_MELS)
    edges = band_edges(cfg.sample_rate, N_MELS)
    prefixes = (cfg.good_prefix, cfg.ng_prefix, cfg.empty_prefix)

    data = {}
    for f in sorted(data_dir.glob("*.csv")):
        wave, name = load_frames_csv(f, prefixes)
        if wave is None:
            continue
        feats, times = extract_wave_features(wave, cfg, fb)
        data[name] = (feats, times)
        if verbose:
            print(f"读取 {name}: {len(wave)/cfg.sample_rate:.1f}s, {len(feats)} 窗口")

    good = [n for n in data if n.startswith(cfg.good_prefix)]
    if len(good) < 2:
        raise SystemExit(f"GOOD 样本不足（{len(good)} 条），至少需要 2 条建基线")

    def base_without(exclude):
        train = np.vstack([data[n][0] for n in good if n != exclude])
        return DiagMaha().fit(train), GMM2().fit(train)

    # 留一交叉验证：每个估计器各自的本底
    if verbose:
        print("\n=== GOOD 留一交叉验证（各估计器本底） ===")
    loo = {"maha": {}, "gmm": {}}
    loo_win = []
    for g in good:
        dm, gm = base_without(g)
        loo["maha"][g] = dm.file_score(data[g][0], N_MELS)[0]
        loo["gmm"][g] = gm.file_score(data[g][0])[0]
        loo_win.append(np.sqrt((dm.window_z(data[g][0]) ** 2).mean(axis=1)))
        if verbose:
            print(f"  {g}: maha={loo['maha'][g]:.2f} gmm={loo['gmm'][g]:.2f}")
    _pw = np.concatenate(loo_win)
    thr_window = float(np.median(_pw) + 3.0 * np.median(np.abs(_pw - np.median(_pw))) * 1.4826)
    floor = {k: max(v.values()) for k, v in loo.items()}
    if verbose:
        print(f"本底(留一最大值): maha={floor['maha']:.2f} gmm={floor['gmm']:.2f}")

    # 全量基线
    dm_full = DiagMaha().fit(np.vstack([data[n][0] for n in good]))
    gmm_full = GMM2().fit(np.vstack([data[n][0] for n in good]))

    # EMPTY 参照：非运转声（空采、产线碰撞等）单独建模。
    # 注意：不同基线空间的马氏距离不可比（EMPTY 样本少且彼此差异大，方差虚高），
    # 因此统一映射到 GOOD 基线的 z 空间，比较"离运转中心近还是离非运转中心近"
    empty = [n for n in data if n.startswith(cfg.empty_prefix)]
    me_vec = None
    if empty:
        zz_e = dm_full.window_z(np.vstack([data[n][0] for n in empty]))
        me_vec = zz_e[:, :N_MELS].mean(axis=0)  # 非运转声中心（GOOD z 空间）
        if verbose:
            print(f"EMPTY 参照: {len(empty)} 条 → 非运转声中心已建立（GOOD z 空间）")

    report = {"config": {"instance_ms": cfg.instance_ms, "hop_ms": cfg.hop_ms,
                         "n_mels": N_MELS, "floor": floor,
                         "window_threshold": round(thr_window, 2)},
              "files": {}}
    curves = ["name,t_s,deviation"]
    for name in sorted(data):
        feats, times = data[name]
        zz = dm_full.window_z(feats)
        d_curve = np.sqrt((zz ** 2).mean(axis=1))
        # 曲线抽稀到 ≤20 点供前端绘图
        step = max(1, len(d_curve) // 20)
        curve_pts = [[round(float(t), 2), round(float(d), 2)]
                     for t, d in zip(times, d_curve)][::step]
        if name in good:
            verdict = "GOOD(本底内)"
            x_disp = round(loo["maha"][name] / floor["maha"], 2)
            note = (f"留一判定分 {loo['maha'][name]:.2f}，在正常本底 {floor['maha']:.2f} 内；"
                    f"重组时自动剔除异常窗口。")
            report["files"][name] = {"tag": "GOOD", "verdict": "合格", "v": "green",
                                     "x": x_disp, "note": note, "curve": curve_pts,
                                     "loo_maha": loo["maha"][name],
                                     "loo_gmm": loo["gmm"][name]}
            if verbose:
                print(f"[GOOD] {name}: 留一 maha={loo['maha'][name]:.2f} "
                      f"gmm={loo['gmm'][name]:.2f} → 本底内")
        else:
            s_m, b_m = dm_full.file_score(feats, N_MELS)
            s_g, _ = gmm_full.file_score(feats)
            x_m, x_g = s_m / floor["maha"], s_g / floor["gmm"]
            x = max(x_m, x_g)
            best = "maha" if x_m >= x_g else "gmm"
            tag = "EMPTY" if name.startswith(cfg.empty_prefix) else "NG"
            # 统一度量空间下的归类：先判是否更靠近非运转声中心（剔除类），再做好坏二分
            d_good = d_empty = None
            if me_vec is not None:
                mf = z_mel_of(feats, dm_full)[:, :N_MELS].mean(axis=0)
                d_good = float(np.sqrt((mf ** 2).mean()))
                d_empty = float(np.sqrt(((mf - me_vec) ** 2).mean()))
                if verbose:
                    print(f"    [归类] 距运转中心={d_good:.2f} 距非运转中心={d_empty:.2f} "
                          f"（GOOD z 空间，同单位可比）")
                if d_empty < d_good:
                    verdict = "非运转声(剔除)"
                    tag = "EMPTY"
                else:
                    verdict = "不合格" if x > VERDICT_NG else "合格"
            else:
                verdict = "不合格" if x > VERDICT_NG else "合格"
            z = dm_full.window_z(feats)
            zm = np.abs(z[:, :N_MELS].mean(axis=0))
            top = np.argsort(-zm)[:5]
            bands = ", ".join(f"{edges[i]:.0f}-{edges[i+2]:.0f}Hz z={z[:,i].mean():+.1f}"
                              for i in top)
            top_band_str = f"{edges[top[0]]:.0f}–{edges[top[0]+2]:.0f}Hz z={z[:,top[0]].mean():+.1f}"
            if verdict.startswith("非运转声"):
                v_cls = "gray"
                note = (f"命中非运转声参照（距非运转中心 {d_empty:.2f} ＜ 距运转中心 {d_good:.2f}）"
                        f"→ 判剔除；仅用于从好坏数据中清洗碰撞/背景片段，不参与好坏判定。")
            elif verdict == "不合格":
                v_cls = "red"
                note = (f"距非运转中心 {d_empty:.2f} ＞ 距运转中心 {d_good:.2f}"
                        f"（确系运转声而非碰撞杂音）；{top_band_str} 持续偏离，"
                        f"异常倍数 {x:.2f}×，高于全部 GOOD 本底——自动判不合格。")
            else:
                v_cls = "green"
                note = f"异常倍数 {x:.2f}× 未过判定线 {VERDICT_NG}，判合格。"
            report["files"][name] = {
                "tag": tag, "verdict": verdict, "v": v_cls,
                "x": round(x, 2), "note": note, "curve": curve_pts,
                "d_good": None if d_good is None else round(d_good, 2),
                "d_empty": None if d_empty is None else round(d_empty, 2),
                "score_maha": round(s_m, 2), "score_gmm": round(s_g, 2),
                "x_maha": round(x_m, 2), "x_gmm": round(x_g, 2),
                "combined_x": round(x, 2), "best_estimator": best,
                "top_bands": [{"hz": f"{edges[i]:.0f}-{edges[i+2]:.0f}",
                               "z": round(float(z[:, i].mean()), 2)} for i in top]}
            if verbose:
                print(f"[{tag}] {name}: maha倍数={x_m:.2f} gmm倍数={x_g:.2f} "
                      f"→ {verdict}（依据 {best}）")
                print(f"    显著偏离频段: {bands}")
        for t, dv in zip(times, d_curve):
            curves.append(f"{name},{t:.2f},{dv:.3f}")
        curves.append("")

    if write_outputs:
        Path("engine_curves.csv").write_text("\n".join(curves), encoding="utf-8")
        Path("engine_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print("\n已输出: engine_report.json, engine_curves.csv")
    return report


def z_mel_of(feats, base):
    """特征在 GOOD 基线 z 空间中的投影（只用梅尔频段维度）"""
    return (feats - base.mu) / np.sqrt(base.var)


# ---------------- 持久基线：拟合 / 序列化 / 应用 ----------------
def _resolve_cfg(data_dir, cfg_override):
    cfg = EngineConfig()
    if cfg_override:
        for k, v in cfg_override.items():
            if v:
                setattr(cfg, k, v)
    found = parse_build_record(data_dir)
    if found and not (cfg_override and cfg_override.get("instance_ms")):
        cfg.instance_ms, cfg.hop_ms = found
    return cfg


def _read_all_csv(data_dir, cfg, fb, verbose=True):
    """目录下全部平台帧 csv（不限文件名前缀）→ {name: (feats, times)}"""
    data = {}
    for f in sorted(Path(data_dir).glob("*.csv")):
        wave, name = load_frames_csv(f, None)
        if wave is None:
            continue
        feats, times = extract_wave_features(wave, cfg, fb)
        data[name] = (feats, times)
        if verbose:
            print(f"读取 {name}: {len(wave)/cfg.sample_rate:.1f}s, {len(feats)} 窗口")
    return data


def fit_baseline(data_dir, cfg_override=None, verbose=True):
    """阶段一：用已知样本拟合可持久化的基线模型。

    要求 good* ≥ 2（留一校准判定线），empty* 可选（建非运转声参照），
    ng* 仅记录清单（供区分度参考）。返回可 JSON 序列化的 model dict；
    输入不足时抛 ValueError（供 Web 后端转成友好报错）。"""
    data_dir = Path(data_dir)
    cfg = _resolve_cfg(data_dir, cfg_override)
    fb = mel_filterbank(cfg.sample_rate, N_FFT, N_MELS)
    data = _read_all_csv(data_dir, cfg, fb, verbose)
    good = [n for n in data if n.startswith(cfg.good_prefix)]
    if len(good) < 2:
        raise ValueError(f"GOOD 样本不足（{len(good)} 条），至少需要 2 条建基线")
    empty = [n for n in data if n.startswith(cfg.empty_prefix)]
    ng = [n for n in data if n.startswith(cfg.ng_prefix)]

    def base_without(exclude):
        train = np.vstack([data[n][0] for n in good if n != exclude])
        return DiagMaha().fit(train), GMM2().fit(train)

    if verbose:
        print("=== GOOD 留一交叉验证（校准判定线） ===")
    loo = {"maha": {}, "gmm": {}}
    loo_win = []
    for g in good:
        dm, gm = base_without(g)
        loo["maha"][g] = dm.file_score(data[g][0], N_MELS)[0]
        loo["gmm"][g] = gm.file_score(data[g][0])[0]
        loo_win.append(np.sqrt((dm.window_z(data[g][0]) ** 2).mean(axis=1)))
        if verbose:
            print(f"  {g}: maha={loo['maha'][g]:.2f} gmm={loo['gmm'][g]:.2f}")
    _pw = np.concatenate(loo_win)
    thr_window = float(np.median(_pw) + 3.0 * np.median(np.abs(_pw - np.median(_pw))) * 1.4826)
    floor = {k: max(v.values()) for k, v in loo.items()}
    if verbose:
        print(f"判定线(窗口偏离度) = {thr_window:.2f} · 文件本底 maha={floor['maha']:.2f}")

    dm_full = DiagMaha().fit(np.vstack([data[n][0] for n in good]))
    gmm_full = GMM2().fit(np.vstack([data[n][0] for n in good]))
    me_vec = None
    if empty:
        me_vec = dm_full.window_z(
            np.vstack([data[n][0] for n in empty]))[:, :N_MELS].mean(axis=0)
        if verbose:
            print(f"EMPTY 参照: {len(empty)} 条 → 非运转声中心已建立")

    model = {
        "version": 1,
        "config": {"instance_ms": cfg.instance_ms, "hop_ms": cfg.hop_ms,
                   "sample_rate": cfg.sample_rate, "n_mels": N_MELS},
        "window_threshold": round(thr_window, 2),
        "floor": floor,
        "maha": {"mu": dm_full.mu.tolist(), "var": dm_full.var.tolist()},
        "gmm": {"comps": [{"w": c["w"], "mu": c["mu"].tolist(),
                           "var": c["var"].tolist()} for c in gmm_full.comps]},
        "empty_ref": None if me_vec is None else me_vec.tolist(),
        "good_files": good, "ng_files": ng, "empty_files": empty,
    }
    if verbose:
        print(f"基线就绪: GOOD {len(good)} · NG {len(ng)} · EMPTY {len(empty)}")
    return model


def load_model(model):
    """JSON 模型 → (DiagMaha, GMM2, me_vec|None)"""
    dm = DiagMaha()
    dm.mu = np.array(model["maha"]["mu"], dtype=np.float64)
    dm.var = np.array(model["maha"]["var"], dtype=np.float64)
    gmm = GMM2()
    gmm.comps = [{"w": c["w"], "mu": np.array(c["mu"]),
                  "var": np.array(c["var"])} for c in model["gmm"]["comps"]]
    me_vec = None
    if model.get("empty_ref") is not None:
        me_vec = np.array(model["empty_ref"])
    return dm, gmm, me_vec


def analyze_with_model(data_dir, model, verbose=True):
    """阶段二：新数据对照持久基线逐文件判定（批内无需 GOOD 样本）。

    报告结构与 analyze_directory 完全一致，前端零改动复用。
    文件名带 good*/ng*/empty* 前缀时作为参考标签记录，不带则记 NEW；
    判定只看模型：异常倍数过判定线 → 不合格，更靠近非运转声中心 → 剔除。"""
    data_dir = Path(data_dir)
    cfg = EngineConfig()
    cfg.instance_ms = model["config"]["instance_ms"]
    cfg.hop_ms = model["config"]["hop_ms"]
    cfg.sample_rate = model["config"].get("sample_rate", 16000)
    dm, gmm, me_vec = load_model(model)
    floor = model["floor"]
    thr_window = model["window_threshold"]
    fb = mel_filterbank(cfg.sample_rate, N_FFT, N_MELS)
    edges = band_edges(cfg.sample_rate, N_MELS)

    data = _read_all_csv(data_dir, cfg, fb, verbose)
    if not data:
        raise ValueError("未读到有效数据文件（平台帧格式 csv）")

    report = {"config": {"instance_ms": cfg.instance_ms, "hop_ms": cfg.hop_ms,
                         "n_mels": N_MELS, "floor": floor,
                         "window_threshold": thr_window},
              "files": {}}
    for name in sorted(data):
        feats, times = data[name]
        zz = dm.window_z(feats)
        d_curve = np.sqrt((zz ** 2).mean(axis=1))
        step = max(1, len(d_curve) // 20)
        curve_pts = [[round(float(t), 2), round(float(d), 2)]
                     for t, d in zip(times, d_curve)][::step]

        s_m, _ = dm.file_score(feats, N_MELS)
        s_g, _ = gmm.file_score(feats)
        x_m, x_g = s_m / floor["maha"], s_g / floor["gmm"]
        x = max(x_m, x_g)
        best = "maha" if x_m >= x_g else "gmm"
        verdict = "不合格" if x > VERDICT_NG else "合格"

        d_good = d_empty = None
        if me_vec is not None:
            mf = z_mel_of(feats, dm)[:, :N_MELS].mean(axis=0)
            d_good = float(np.sqrt((mf ** 2).mean()))
            d_empty = float(np.sqrt(((mf - me_vec) ** 2).mean()))
            if d_empty < d_good:
                verdict = "非运转声(剔除)"

        if verdict.startswith("非运转声"):
            v_cls, tag = "gray", "EMPTY"
            note = (f"命中基线非运转声参照（距非运转中心 {d_empty:.2f} ＜ "
                    f"距运转中心 {d_good:.2f}）→ 判剔除。")
        elif verdict == "不合格":
            v_cls = "red"
            tag = "NG" if name.startswith(cfg.ng_prefix) else "NEW"
            note = (f"异常倍数 {x:.2f}×（依据 {best}）超过判定线 {VERDICT_NG}，"
                    f"高于档案基线本底——判不合格。")
        else:
            v_cls = "green"
            tag = "GOOD" if name.startswith(cfg.good_prefix) else "NEW"
            note = (f"异常倍数 {x:.2f}×（依据 {best}）未过判定线 {VERDICT_NG}，"
                    f"在档案基线本底内——判合格。")
        z = dm.window_z(feats)
        zm = np.abs(z[:, :N_MELS].mean(axis=0))
        top = np.argsort(-zm)[:5]
        report["files"][name] = {
            "tag": tag, "verdict": verdict, "v": v_cls,
            "x": round(x, 2), "note": note, "curve": curve_pts,
            "d_good": None if d_good is None else round(d_good, 2),
            "d_empty": None if d_empty is None else round(d_empty, 2),
            "score_maha": round(s_m, 2), "score_gmm": round(s_g, 2),
            "x_maha": round(x_m, 2), "x_gmm": round(x_g, 2),
            "combined_x": round(x, 2), "best_estimator": best,
            "top_bands": [{"hz": f"{edges[i]:.0f}-{edges[i+2]:.0f}",
                           "z": round(float(z[:, i].mean()), 2)} for i in top],
            "window_threshold": thr_window}
        if verbose:
            print(f"[{tag}] {name}: maha倍数={x_m:.2f} gmm倍数={x_g:.2f} → {verdict}")
    return report


def main():
    ap = argparse.ArgumentParser(description="种子数据提纯引擎 P1")
    ap.add_argument("data_dir", nargs="?", default=".", help="数据目录（默认当前目录）")
    ap.add_argument("--instance-ms", type=int, default=None, help="覆盖窗口长度")
    ap.add_argument("--hop-ms", type=int, default=None, help="覆盖步进")
    args = ap.parse_args()
    analyze_directory(args.data_dir, cfg_override={
        "instance_ms": args.instance_ms, "hop_ms": args.hop_ms})


if __name__ == "__main__":
    main()
