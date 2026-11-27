"""
Database management module for AI Attendance System using SQLite & Pandas.
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any
import pandas as pd

from src.config import DB_PATH, SCHEMA_PATH, LOGS_DIR


class DatabaseManager:
    def __init__(self, db_path: Path = DB_PATH, schema_path: Path = SCHEMA_PATH):
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create tables if they do not exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.schema_path.exists():
            with open(self.schema_path, "r", encoding="utf-8") as f:
                schema_sql = f.read()
            with self.get_connection() as conn:
                conn.executescript(schema_sql)

    def register_student(
        self,
        roll_no: str,
        name: str,
        department: str = "Computer Science",
        semester: int = 5,
        photo_path: Optional[str] = None
    ) -> bool:
        """Register or update student in the database."""
        query = """
        INSERT INTO students (roll_no, name, department, semester, photo_path)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(roll_no) DO UPDATE SET
            name=excluded.name,
            department=excluded.department,
            semester=excluded.semester,
            photo_path=excluded.photo_path
        """
        try:
            with self.get_connection() as conn:
                conn.execute(query, (roll_no.strip(), name.strip(), department, semester, photo_path))
            return True
        except sqlite3.Error as e:
            print(f"[DB Error] Failed to register student {roll_no}: {e}")
            return False

    def get_all_students(self) -> List[Dict[str, Any]]:
        """Retrieve all registered students."""
        query = "SELECT * FROM students ORDER BY roll_no ASC"
        with self.get_connection() as conn:
            cursor = conn.execute(query)
            return [dict(row) for row in cursor.fetchall()]

    def is_attendance_marked_today(self, roll_no: str, date_str: Optional[str] = None) -> bool:
        """Check if student is already marked present for given date."""
        if not date_str:
            date_str = datetime.now().strftime("%Y-%m-%d")
        query = "SELECT 1 FROM attendance_logs WHERE roll_no = ? AND date = ?"
        with self.get_connection() as conn:
            cursor = conn.execute(query, (roll_no, date_str))
            return cursor.fetchone() is not None

    def mark_attendance(
        self,
        roll_no: str,
        name: str,
        confidence: float
    ) -> Tuple[bool, str]:
        """
        Mark attendance for the current timestamp.
        Guarantees single entry per student per day via UNIQUE constraint.
        """
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        query = """
        INSERT INTO attendance_logs (roll_no, name, date, time, confidence, status)
        VALUES (?, ?, ?, ?, ?, 'Present')
        """
        try:
            with self.get_connection() as conn:
                conn.execute(query, (roll_no, name, date_str, time_str, round(confidence, 4)))
            return True, f"Attendance marked for {name} ({roll_no}) at {time_str}"
        except sqlite3.IntegrityError:
            return False, f"Attendance already logged for {name} ({roll_no}) today"
        except sqlite3.Error as e:
            return False, f"DB error: {e}"

    def get_daily_attendance(self, date_str: Optional[str] = None) -> pd.DataFrame:
        """Fetch attendance log for a given date as a Pandas DataFrame."""
        if not date_str:
            date_str = datetime.now().strftime("%Y-%m-%d")

        query = """
        SELECT 
            s.roll_no, 
            s.name, 
            s.department, 
            s.semester,
            COALESCE(a.time, '-') AS check_in_time,
            COALESCE(a.confidence, 0.0) AS confidence,
            CASE WHEN a.status IS NOT NULL THEN 'Present' ELSE 'Absent' END AS status
        FROM students s
        LEFT JOIN attendance_logs a 
            ON s.roll_no = a.roll_no AND a.date = ?
        ORDER BY s.roll_no ASC
        """
        with self.get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(date_str,))
        return df

    def export_to_csv(self, date_str: Optional[str] = None, output_dir: Path = LOGS_DIR) -> Path:
        """Export daily attendance sheet to CSV."""
        if not date_str:
            date_str = datetime.now().strftime("%Y-%m-%d")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_file = output_dir / f"attendance_{date_str}.csv"

        df = self.get_daily_attendance(date_str)
        df.to_csv(csv_file, index=False)
        return csv_file

