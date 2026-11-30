"""Statistik penggunaan nyata, disimpan di SQLite. Gambar/video TIDAK disimpan."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import CLASS_NAMES, DB_PATH, TIMEZONE

SOURCES = {"image": "Gambar", "camera": "Snapshot kamera", "video": "Video"}


def _connect(path: Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, session_id TEXT NOT NULL,
        source TEXT NOT NULL, total INTEGER NOT NULL, counts TEXT NOT NULL)""")
    return con


def record(source: str, counts: dict, session_id: str, path: Path = DB_PATH) -> None:
    if source not in SOURCES:
        raise ValueError(f"source tidak dikenal: {source}")
    unknown = set(counts) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"kelas tidak dikenal: {unknown}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(path)) as con, con:
        con.execute("INSERT INTO events (ts, session_id, source, total, counts) VALUES (?,?,?,?,?)",
                    (now, session_id, source, int(sum(counts.values())), json.dumps(counts)))


def load(session_id: str | None = None, path: Path = DB_PATH) -> pd.DataFrame:
    query, params = "SELECT ts, session_id, source, total, counts FROM events", ()
    if session_id:
        query, params = query + " WHERE session_id = ?", (session_id,)
    with closing(_connect(path)) as con:
        rows = con.execute(query + " ORDER BY id", params).fetchall()
    frame = pd.DataFrame(rows, columns=["ts", "session_id", "source", "total", "counts"])
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.tz_convert(TIMEZONE)
    parsed = [json.loads(c) for c in frame["counts"]]
    for name in CLASS_NAMES:
        frame[name] = [p.get(name, 0) for p in parsed]
    return frame.drop(columns="counts")


def summary(frame: pd.DataFrame) -> dict:
    return {
        "images": int((frame["source"] == "image").sum()),
        "videos": int((frame["source"] == "video").sum()),
        "snapshots": int((frame["source"] == "camera").sum()),
        "objects": int(frame["total"].sum()) if len(frame) else 0,
        "per_class": {n: int(frame[n].sum()) if len(frame) else 0 for n in CLASS_NAMES},
    }
