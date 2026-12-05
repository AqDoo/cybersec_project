from __future__ import annotations

import json
import sqlite3
import os
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from security import hash_password, verify_password

load_dotenv()
DB_PATH = Path(os.getenv('DATABASE_PATH', 'data/security.db'))


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users(
          username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,
          role TEXT NOT NULL CHECK(role IN ('admin','teacher','viewer'))
        );
        CREATE TABLE IF NOT EXISTS audit(
          id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
          username TEXT NOT NULL, action TEXT NOT NULL,
          result TEXT NOT NULL, details TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS knowledge_chunks(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          source TEXT NOT NULL,
          chunk_no INTEGER NOT NULL,
          content TEXT NOT NULL,
          created_at TEXT NOT NULL,
          UNIQUE(source, chunk_no)
        );
        CREATE TABLE IF NOT EXISTS quarantine(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          source TEXT NOT NULL,
          content TEXT NOT NULL,
          risk_score INTEGER NOT NULL,
          risk_level TEXT NOT NULL,
          reasons TEXT NOT NULL,
          uploaded_by TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'PENDING',
          created_at TEXT NOT NULL,
          reviewed_by TEXT,
          reviewed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS account_limits(
          username TEXT NOT NULL, bucket TEXT NOT NULL,
          failures INTEGER NOT NULL DEFAULT 0,
          until_ts REAL NOT NULL DEFAULT 0,
          PRIMARY KEY(username,bucket)
        );
        CREATE TABLE IF NOT EXISTS documents(
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          source TEXT NOT NULL,
          uploaded_by TEXT NOT NULL,
          status TEXT NOT NULL,
          created_at TEXT NOT NULL,
          reviewed_at TEXT,
          reviewed_by TEXT,
          review_comment TEXT NOT NULL DEFAULT '',
          quarantine_id INTEGER UNIQUE,
          storage_key TEXT UNIQUE,
          chunks_count INTEGER NOT NULL DEFAULT 0,
          risk_score INTEGER NOT NULL DEFAULT 0,
          risk_level TEXT NOT NULL DEFAULT 'LOW'
        );
        """)
        # Backward-compatible migration for older project databases.
        existing = {row[1] for row in con.execute("PRAGMA table_info(quarantine)")}
        migrations = {
            "analysis_json": "TEXT NOT NULL DEFAULT '{}'",
            "file_data": "BLOB",
            "mime_type": "TEXT NOT NULL DEFAULT 'application/octet-stream'",
            "sha256": "TEXT NOT NULL DEFAULT ''",
        }
        for column, definition in migrations.items():
            if column not in existing:
                con.execute(f"ALTER TABLE quarantine ADD COLUMN {column} {definition}")
        columns = {row[1] for row in con.execute('PRAGMA table_info(quarantine)')}
        if 'review_comment' not in columns:
            con.execute("ALTER TABLE quarantine ADD COLUMN review_comment TEXT NOT NULL DEFAULT ''")
        # Preserve the original uploader and review outcome of old quarantine entries.
        con.execute('''INSERT OR IGNORE INTO documents(
            source,uploaded_by,status,created_at,reviewed_at,reviewed_by,
            review_comment,quarantine_id,risk_score,risk_level)
            SELECT source,uploaded_by,status,created_at,reviewed_at,reviewed_by,
                   review_comment,id,risk_score,risk_level FROM quarantine''')
        # Complete cleanup for documents reviewed by older app versions.
        con.execute("UPDATE quarantine SET content='',file_data=NULL,analysis_json='{}' WHERE status IN ('APPROVED','REJECTED') AND (file_data IS NOT NULL OR content!='')")
        if not con.execute("SELECT 1 FROM users WHERE username='admin'").fetchone():
            con.execute("INSERT INTO users VALUES(?,?,?)", ("admin", hash_password("Admin123!"), "admin"))
            con.execute("INSERT INTO users VALUES(?,?,?)", ("teacher", hash_password("Teacher123!"), "teacher"))
            con.execute("INSERT INTO users VALUES(?,?,?)", ("viewer", hash_password("Viewer123!"), "viewer"))


def authenticate(username: str, password: str):
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    return dict(row) if row and verify_password(password, row["password_hash"]) else None


def audit(username: str, action: str, result: str, details: dict | None = None):
    safe = json.dumps(details or {}, ensure_ascii=False)[:2000]
    with connect() as con:
        con.execute("INSERT INTO audit(ts,username,action,result,details) VALUES(?,?,?,?,?)", (
            datetime.now(timezone.utc).isoformat(), username, action, result, safe))


def recent_audit(limit: int = 100):
    with connect() as con:
        return [dict(x) for x in con.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]


def save_chunks(source: str, items: list[str]) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with connect() as con:
        con.execute("DELETE FROM knowledge_chunks WHERE source=?", (source,))
        con.executemany(
            "INSERT INTO knowledge_chunks(source,chunk_no,content,created_at) VALUES(?,?,?,?)",
            [(source, number, content, now) for number, content in enumerate(items, 1)],
        )
    return len(items)


def load_chunks() -> list[dict]:
    with connect() as con:
        return [dict(row) for row in con.execute(
            '''SELECT COALESCE(d.source,k.source) source,k.chunk_no,k.content,d.id document_id
               FROM knowledge_chunks k LEFT JOIN documents d ON d.storage_key=k.source
               ORDER BY k.source,k.chunk_no'''
        )]


def knowledge_stats() -> dict:
    with connect() as con:
        row = con.execute(
            "SELECT COUNT(*) chunks, COUNT(DISTINCT source) documents FROM knowledge_chunks"
        ).fetchone()
    return dict(row)


def quarantine_document(source: str, content: str, analysis: dict, username: str,
                        file_data: bytes | None = None,
                        mime_type: str = "application/octet-stream") -> int:
    import hashlib
    now = datetime.now(timezone.utc).isoformat()
    digest = hashlib.sha256(file_data or b"").hexdigest()
    with connect() as con:
        actor = con.execute('SELECT role FROM users WHERE username=?', (username,)).fetchone()
        if not actor or actor['role'] not in {'admin', 'teacher'}:
            raise PermissionError('Құжат жүктеуге құқық жеткіліксіз.')
        cursor = con.execute(
            """INSERT INTO quarantine(source,content,risk_score,risk_level,reasons,uploaded_by,created_at,
                                      analysis_json,file_data,mime_type,sha256)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (source, content, analysis["score"], analysis["level"],
             json.dumps(analysis["reasons"], ensure_ascii=False), username, now,
             json.dumps(analysis, ensure_ascii=False), file_data, mime_type, digest),
        )
        item_id = int(cursor.lastrowid)
        con.execute('''INSERT INTO documents(
            source,uploaded_by,status,created_at,quarantine_id,risk_score,risk_level)
            VALUES(?,?,'PENDING',?,?,?,?)''',
            (source, username, now, item_id, analysis['score'], analysis['level']))
        return item_id


def pending_quarantine() -> list[dict]:
    with connect() as con:
        return [dict(row) for row in con.execute(
            """SELECT id,source,risk_score,risk_level,reasons,uploaded_by,created_at,
                      substr(content,1,1200) preview,analysis_json,mime_type,sha256,
                      length(file_data) file_size
               FROM quarantine WHERE status='PENDING' ORDER BY id DESC"""
        )]


def quarantine_file(item_id: int) -> dict | None:
    with connect() as con:
        row = con.execute(
            "SELECT source,file_data,mime_type,sha256 FROM quarantine WHERE id=? AND status='PENDING'",
            (item_id,),
        ).fetchone()
    return dict(row) if row else None


def review_quarantine(item_id: int, decision: str, reviewer: str,
                      comment: str = '') -> dict | None:
    if decision not in {"APPROVED", "REJECTED"}:
        raise ValueError("Қате шешім")
    now = datetime.now(timezone.utc).isoformat()
    from security import redact_pii, redact_secrets
    comment = redact_secrets(redact_pii(comment.strip()))[:1000]
    with connect() as con:
        con.execute('BEGIN IMMEDIATE')
        actor = con.execute('SELECT role FROM users WHERE username=?', (reviewer,)).fetchone()
        if not actor or actor['role'] != 'admin':
            raise PermissionError('Карантин шешімін тек Admin қабылдайды.')
        row = con.execute("SELECT * FROM quarantine WHERE id=? AND status='PENDING'", (item_id,)).fetchone()
        if not row:
            return None
        con.execute('''INSERT OR IGNORE INTO documents(
            source,uploaded_by,status,created_at,quarantine_id,risk_score,risk_level)
            VALUES(?,?,'PENDING',?,?,?,?)''',
            (row['source'],row['uploaded_by'],row['created_at'],item_id,row['risk_score'],row['risk_level']))
        doc = con.execute('SELECT * FROM documents WHERE quarantine_id=?', (item_id,)).fetchone()
        storage_key = doc['storage_key'] or f"document:{doc['id']}"
        if decision == 'APPROVED':
            from rag import chunks
            from security import redact_pii, redact_secrets
            items = chunks(redact_secrets(redact_pii(row['content'])))
            if not items:
                raise ValueError('Құжатта индекстеуге жарамды мәтін жоқ.')
            con.execute('DELETE FROM knowledge_chunks WHERE source=?', (storage_key,))
            con.executemany(
                'INSERT INTO knowledge_chunks(source,chunk_no,content,created_at) VALUES(?,?,?,?)',
                [(storage_key, n, text, now) for n, text in enumerate(items, 1)],
            )
        con.execute(
            "UPDATE quarantine SET status=?,reviewed_by=?,reviewed_at=?,review_comment=?,content='',file_data=NULL,analysis_json='{}' WHERE id=?",
            (decision, reviewer, now, comment, item_id),
        )
        con.execute('''UPDATE documents SET status=?,reviewed_by=?,reviewed_at=?,
            review_comment=?,storage_key=?,chunks_count=? WHERE id=?''',
            (decision, reviewer, now, comment, storage_key,
             len(items) if decision == 'APPROVED' else 0, doc['id']))
        result = {'id': row['id'], 'source': row['source']}
        if decision == 'APPROVED':
            result['chunks'] = len(items)
        return result


def login_status(username: str, now: float) -> int:
    with connect() as con:
        row = con.execute("SELECT until_ts FROM account_limits WHERE username=? AND bucket='login'", (username,)).fetchone()
    return max(0, int(row['until_ts'] - now) + 1) if row and row['until_ts'] > now else 0


def record_login(username: str, success: bool, now: float):
    with connect() as con:
        con.execute('BEGIN IMMEDIATE')
        row = con.execute("SELECT * FROM account_limits WHERE username=? AND bucket='login'", (username,)).fetchone()
        failures = 0 if success else ((row['failures'] if row and not row['until_ts'] else 0) + 1)
        until = now + 30 if failures >= 5 else 0
        if until:
            failures = 0
        con.execute("INSERT OR REPLACE INTO account_limits VALUES(?,'login',?,?)", (username, failures, until))


def reserve_generation(username: str, now: float, seconds: int = 15) -> int:
    with connect() as con:
        con.execute('BEGIN IMMEDIATE')
        row = con.execute("SELECT until_ts FROM account_limits WHERE username=? AND bucket='generate'", (username,)).fetchone()
        if row and row['until_ts'] > now:
            return int(row['until_ts'] - now) + 1
        con.execute("INSERT OR REPLACE INTO account_limits VALUES(?,'generate',0,?)", (username, now + seconds))
    return 0


def index_document(source: str, text: str, analysis: dict, username: str) -> dict:
    """Register a normal upload and its index as one transaction and one version."""
    from rag import chunks
    from security import redact_pii, redact_secrets
    if analysis.get('level') != 'LOW':
        raise ValueError('Күмәнді құжат алдымен карантинде тексерілуі тиіс.')
    items = chunks(redact_secrets(redact_pii(text)))
    if not items:
        raise ValueError('Құжатта индекстеуге жарамды мәтін жоқ.')
    now = datetime.now(timezone.utc).isoformat()
    with connect() as con:
        con.execute('BEGIN IMMEDIATE')
        actor = con.execute('SELECT role FROM users WHERE username=?', (username,)).fetchone()
        if not actor or actor['role'] not in {'admin', 'teacher'}:
            raise PermissionError('Құжат жүктеуге құқық жеткіліксіз.')
        cursor = con.execute('''INSERT INTO documents(
            source,uploaded_by,status,created_at,chunks_count,risk_score,risk_level)
            VALUES(?,?,'INDEXED',?,?,?,?)''',
            (source, username, now, len(items), analysis['score'], analysis['level']))
        doc_id = cursor.lastrowid
        key = f'document:{doc_id}'
        con.execute('UPDATE documents SET storage_key=? WHERE id=?', (key, doc_id))
        con.executemany('INSERT INTO knowledge_chunks(source,chunk_no,content,created_at) VALUES(?,?,?,?)',
                        [(key, n, item, now) for n, item in enumerate(items, 1)])
    return {'id': doc_id, 'chunks': len(items)}


def my_documents(username: str) -> list[dict]:
    with connect() as con:
        return [dict(row) for row in con.execute(
            'SELECT * FROM documents WHERE uploaded_by=? ORDER BY id DESC', (username,))]


def available_documents(username: str) -> list[dict]:
    with connect() as con:
        actor = con.execute('SELECT role FROM users WHERE username=?', (username,)).fetchone()
        if not actor or actor['role'] not in {'admin', 'teacher'}:
            return []
        return [dict(row) for row in con.execute('''SELECT * FROM documents
            WHERE status IN ('APPROVED','INDEXED') AND storage_key IS NOT NULL
            AND (?='admin' OR uploaded_by=?) ORDER BY id DESC''', (actor['role'],username))]


def load_chunks_for_user(username: str, document_id: int | None = None) -> list[dict]:
    """New uploads are owner scoped. Legacy unmapped chunks remain shared for compatibility."""
    with connect() as con:
        actor = con.execute('SELECT role FROM users WHERE username=?', (username,)).fetchone()
        if not actor or actor['role'] not in {'admin', 'teacher'}:
            return []
        return [dict(row) for row in con.execute('''
            SELECT COALESCE(d.source,k.source) source,k.chunk_no,k.content,d.id document_id
            FROM knowledge_chunks k LEFT JOIN documents d ON d.storage_key=k.source
            WHERE (?='admin' OR d.uploaded_by=? OR d.id IS NULL)
              AND (d.id IS NULL OR d.status IN ('APPROVED','INDEXED'))
              AND (? IS NULL OR d.id=?) ORDER BY k.source,k.chunk_no''',
            (actor['role'], username, document_id, document_id))]


