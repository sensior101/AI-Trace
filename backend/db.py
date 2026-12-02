"""작업 상태 저장(SQLite). 워커 스레드와 요청 스레드가 함께 쓰므로 호출마다 연결을 연다."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager

from backend.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  stage TEXT NOT NULL,
  progress INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  ext TEXT NOT NULL,
  duration_s REAL,
  created REAL NOT NULL,
  updated REAL NOT NULL
)"""


@contextmanager
def conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with conn() as c:
        c.execute(SCHEMA)
        # 서버가 꺼질 때 돌던 작업은 이어갈 수 없으므로 실패로 정리한다.
        err = json.dumps({"code": "INTERNAL", "message": "서버가 다시 시작되어 분석이 중단되었습니다. 다시 업로드해 주세요.",
                          "retryable": True}, ensure_ascii=False)
        c.execute("UPDATE jobs SET status='failed', error=?, updated=? WHERE status IN ('queued','running')",
                  (err, time.time()))


def create(job_id: str, ext: str, duration_s: float):
    now = time.time()
    with conn() as c:
        c.execute("INSERT INTO jobs (id,status,stage,progress,ext,duration_s,created,updated) VALUES (?,?,?,?,?,?,?,?)",
                  (job_id, "queued", "queued", 0, ext, duration_s, now, now))


def update(job_id: str, **fields):
    if "error" in fields and fields["error"] is not None:
        fields["error"] = json.dumps(fields["error"], ensure_ascii=False)
    fields["updated"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    with conn() as c:
        c.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*fields.values(), job_id))


def get(job_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["error"] = json.loads(d["error"]) if d["error"] else None
    return d


def delete(job_id: str):
    with conn() as c:
        c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
