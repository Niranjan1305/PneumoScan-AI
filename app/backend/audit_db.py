from datetime import datetime
import os
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

DEFAULT_DB_PATH = os.path.join("data", "clinical_audit.db")

VALID_VERDICTS = (
    "confirmed_ai",
    "false_positive",
    "false_negative",
    "uncertain_escalated",
)


def get_db_path() -> str:
  return os.environ.get("CLINICAL_AUDIT_DB", DEFAULT_DB_PATH)


def init_audit_db(db_path: Optional[str] = None) -> str:
  path = db_path or get_db_path()
  parent = os.path.dirname(path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  with sqlite3.connect(path) as conn:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clinician_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            model_id TEXT NOT NULL,
            cohort TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            probability REAL NOT NULL,
            confidence_tier TEXT,
            dominant_zone TEXT,
            clinician_verdict TEXT NOT NULL,
            corrected_label TEXT NOT NULL,
            radiologist_notes TEXT
        )
        """
    )
    conn.commit()
  return path


def insert_feedback_entry(entry: Dict[str, Any], db_path: Optional[str] = None) -> Dict[str, Any]:
  path = init_audit_db(db_path)
  verdict = str(entry.get("clinician_verdict", "")).strip()
  if verdict not in VALID_VERDICTS:
    raise ValueError(f"Invalid clinician_verdict '{verdict}'. Expected one of {VALID_VERDICTS}.")

  scan_id = str(entry.get("scan_id") or uuid.uuid4())
  created_at = datetime.now().isoformat()

  row = (
      scan_id,
      created_at,
      str(entry.get("filename", "unnamed_scan")),
      str(entry.get("model_id", "densenet_unified")),
      str(entry.get("cohort", "auto")),
      str(entry.get("predicted_label", "UNKNOWN")),
      float(entry.get("probability", 0.0)),
      entry.get("confidence_tier"),
      entry.get("dominant_zone"),
      verdict,
      str(entry.get("corrected_label", "UNKNOWN")),
      str(entry.get("radiologist_notes") or ""),
  )

  with sqlite3.connect(path) as conn:
    cur = conn.execute(
        """
        INSERT INTO clinician_feedback (
            scan_id, created_at, filename, model_id, cohort,
            predicted_label, probability, confidence_tier, dominant_zone,
            clinician_verdict, corrected_label, radiologist_notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        row,
    )
    row_id = cur.lastrowid
    conn.commit()

  return {
      "id": row_id,
      "scan_id": scan_id,
      "created_at": created_at,
      "filename": row[2],
      "model_id": row[3],
      "cohort": row[4],
      "predicted_label": row[5],
      "probability": row[6],
      "confidence_tier": row[7],
      "dominant_zone": row[8],
      "clinician_verdict": row[9],
      "corrected_label": row[10],
      "radiologist_notes": row[11],
  }


def get_feedback_summary(limit: int = 20, db_path: Optional[str] = None) -> Dict[str, Any]:
  path = init_audit_db(db_path)
  with sqlite3.connect(path) as conn:
    conn.row_factory = sqlite3.Row
    counts_rows = conn.execute(
        """
        SELECT clinician_verdict, COUNT(*) AS cnt
        FROM clinician_feedback
        GROUP BY clinician_verdict
        """
    ).fetchall()
    counts = {r["clinician_verdict"]: int(r["cnt"]) for r in counts_rows}
    total = sum(counts.values())
    confirmed = counts.get("confirmed_ai", 0)
    fp_count = counts.get("false_positive", 0)
    fn_count = counts.get("false_negative", 0)
    uncert_count = counts.get("uncertain_escalated", 0)
    agreement_rate = round(confirmed / total, 4) if total > 0 else None
    agreement_pct = round(100.0 * confirmed / total, 2) if total > 0 else None

    recent_rows = conn.execute(
        """
        SELECT id, scan_id, created_at, filename, model_id, cohort,
               predicted_label, probability, confidence_tier, dominant_zone,
               clinician_verdict, corrected_label, radiologist_notes
        FROM clinician_feedback
        ORDER BY id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    recent_entries: List[Dict[str, Any]] = [dict(r) for r in recent_rows]

  return {
      "db_path": path,
      "total_reviewed": total,
      "confirmed_ai_count": confirmed,
      "false_positive_count": fp_count,
      "false_negative_count": fn_count,
      "uncertain_escalated_count": uncert_count,
      "agreement_rate": agreement_rate,
      "agreement_rate_pct": agreement_pct,
      "recent_entries": recent_entries,
  }
