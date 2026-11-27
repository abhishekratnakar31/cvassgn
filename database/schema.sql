-- SQLite Schema for AI-Powered Attendance System

CREATE TABLE IF NOT EXISTS students (
    roll_no TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT DEFAULT 'Computer Science',
    semester INTEGER DEFAULT 5,
    registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    photo_path TEXT
);

CREATE TABLE IF NOT EXISTS attendance_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no TEXT NOT NULL,
    name TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    confidence REAL NOT NULL,
    status TEXT DEFAULT 'Present',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (roll_no) REFERENCES students (roll_no),
    UNIQUE (roll_no, date)
);

CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_logs(date);
CREATE INDEX IF NOT EXISTS idx_attendance_roll ON attendance_logs(roll_no);

