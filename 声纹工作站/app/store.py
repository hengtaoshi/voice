#!/usr/bin/env python3
"""声纹提纯工作站 · 存储层（SQLite：产品档案与批次记录）

约束：SQL 全部 ? 占位符参数绑定，禁止任何字符串拼接 SQL。
"""

import json
import shutil
import sqlite3
import threading
import time

from pathlib import Path

_LOCK = threading.Lock()


def now_local():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, db_path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        legacy_dir = self._move_legacy_dir()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with _LOCK:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS profiles (
                    id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    name    TEXT UNIQUE NOT NULL,
                    created TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS batches (
                    id          TEXT PRIMARY KEY,
                    profile     TEXT NOT NULL,
                    n_files     INTEGER NOT NULL,
                    status      TEXT NOT NULL,
                    error       TEXT,
                    report_json TEXT,
                    created     TEXT NOT NULL
                );
            """)
            # 老库平滑升级：档案表补基线字段（ALTER 无法参数化，语句为固定常量）
            for sql in ("ALTER TABLE profiles ADD COLUMN baseline_json TEXT",
                        "ALTER TABLE profiles ADD COLUMN baseline_at TEXT"):
                try:
                    self.conn.execute(sql)
                except sqlite3.OperationalError:
                    pass  # 列已存在
            self.conn.commit()
            cur = self.conn.execute("SELECT 1 FROM profiles LIMIT 1")
            try:
                has_profile = cur.fetchone() is not None
            finally:
                cur.close()
            if not has_profile:
                self.conn.execute(
                    "INSERT INTO profiles (name, created) VALUES (?, ?)",
                    ("主驱动电机 · 产线A", now_local()))
                self.conn.commit()
        if legacy_dir is not None:
            self._import_legacy(legacy_dir)

    # ---- 旧 JSON 临时态迁移 ----
    def _move_legacy_dir(self):
        """误报期临时态：workstation.db 是目录（profiles.json + batches/*.json）。
        SQLite 无法对目录建库，先整体挪成 workstation.db.legacy 让位，
        建库后再导入其中数据。"""
        if not self.path.is_dir():
            return None
        legacy = self.path.with_name(self.path.name + ".legacy")
        if legacy.exists():
            shutil.rmtree(legacy)
        self.path.rename(legacy)
        return legacy

    def _import_legacy(self, legacy):
        profiles = []
        pf = legacy / "profiles.json"
        if pf.exists():
            profiles = json.loads(pf.read_text(encoding="utf-8"))
        batches = []
        bd = legacy / "batches"
        if bd.is_dir():
            for f in sorted(bd.glob("*.json")):
                batches.append(json.loads(f.read_text(encoding="utf-8")))
        with _LOCK:
            for p in profiles:
                self.conn.execute(
                    "INSERT OR IGNORE INTO profiles (name, created) VALUES (?, ?)",
                    (p["name"], p.get("created", now_local())))
            for b in batches:
                report = b.get("report")
                self.conn.execute(
                    "INSERT OR REPLACE INTO batches"
                    " (id, profile, n_files, status, error, report_json, created)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (b["id"], b.get("profile", ""), b.get("n_files", 0),
                     b.get("status", "queued"), b.get("error"),
                     json.dumps(report, ensure_ascii=False) if report is not None else None,
                     b.get("created", now_local())))
            self.conn.commit()
        shutil.rmtree(legacy)

    def _row_to_batch(self, row):
        if row is None:
            return None
        return {"id": row["id"], "profile": row["profile"],
                "n_files": row["n_files"], "status": row["status"],
                "error": row["error"], "report_json": row["report_json"],
                "created": row["created"]}

    # ---- 产品档案 ----
    def profiles(self):
        with _LOCK:
            rows = self.conn.execute(
                "SELECT id, name, created, baseline_json, baseline_at"
                " FROM profiles ORDER BY id").fetchall()
        return [{"id": r["id"], "name": r["name"], "created": r["created"],
                 "baseline_json": r["baseline_json"],
                 "baseline_at": r["baseline_at"]} for r in rows]

    def get_profile(self, name):
        with _LOCK:
            cur = self.conn.execute(
                "SELECT id, name, created, baseline_json, baseline_at"
                " FROM profiles WHERE name = ?", (name,))
            try:
                row = cur.fetchone()
            finally:
                cur.close()
        if row is None:
            return None
        return {"id": row["id"], "name": row["name"], "created": row["created"],
                "baseline_json": row["baseline_json"],
                "baseline_at": row["baseline_at"]}

    def set_baseline(self, name, baseline_json):
        with _LOCK:
            self.conn.execute(
                "UPDATE profiles SET baseline_json = ?, baseline_at = ?"
                " WHERE name = ?", (baseline_json, now_local(), name))
            self.conn.commit()

    def get_baseline(self, name):
        """档案的基线模型 dict；未建基线返回 None"""
        p = self.get_profile(name)
        if p is None or not p["baseline_json"]:
            return None
        return json.loads(p["baseline_json"])

    def add_profile(self, name):
        with _LOCK:
            try:
                cur = self.conn.execute(
                    "INSERT INTO profiles (name, created) VALUES (?, ?)",
                    (name, now_local()))
            except sqlite3.IntegrityError:
                self.conn.rollback()
                return None
            self.conn.commit()
            return cur.lastrowid

    # ---- 批次 ----
    def create_batch(self, batch_id, profile, n_files):
        with _LOCK:
            self.conn.execute(
                "INSERT INTO batches (id, profile, n_files, status, created)"
                " VALUES (?, ?, ?, 'queued', ?)",
                (batch_id, profile, n_files, now_local()))
            self.conn.commit()
        return self.get_batch(batch_id)

    def save_report(self, batch_id, report):
        self.update(batch_id, status="done",
                    report_json=json.dumps(report, ensure_ascii=False))

    def save_status(self, batch_id, status, error=None):
        self.update(batch_id, status=status, error=error)

    def update(self, batch_id, status=None, error=None, report_json=None):
        if status is not None:
            self._exec("UPDATE batches SET status = ? WHERE id = ?",
                       (status, batch_id))
        if error is not None:
            self._exec("UPDATE batches SET error = ? WHERE id = ?",
                       (error, batch_id))
        if report_json is not None:
            self._exec("UPDATE batches SET report_json = ? WHERE id = ?",
                       (report_json, batch_id))

    def _exec(self, sql, vals):
        with _LOCK:
            self.conn.execute(sql, vals)
            self.conn.commit()

    def get_batch(self, batch_id):
        # fetchone 后必须 close：单行结果不重置语句会一直持有读锁
        with _LOCK:
            cur = self.conn.execute(
                "SELECT * FROM batches WHERE id = ?", (batch_id,))
            try:
                row = cur.fetchone()
            finally:
                cur.close()
        return self._row_to_batch(row)
