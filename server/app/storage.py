"""SQLite storage, scoped libraries and transactional v2 migrations."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

LOCAL_OWNER = "local"
SYSTEM_COLLECTION = "system-ai"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def uid() -> str:
    return uuid.uuid4().hex


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.pdf_dir = self.root / "papers"
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "paperpilot.sqlite3"
        with self.connect(system_write=True) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections(id),
                    title TEXT NOT NULL, filename TEXT NOT NULL, sha256 TEXT NOT NULL,
                    text TEXT NOT NULL, total_pages INTEGER NOT NULL, indexed_pages INTEGER NOT NULL,
                    character_count INTEGER NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(collection_id,sha256));
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    page_start INTEGER, page_end INTEGER, section TEXT, text TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS chunks_paper ON chunks(paper_id);
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, settings TEXT NOT NULL DEFAULT '{}');
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS message_history ON messages(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS conversation_memory (
                    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
                    through_message_id TEXT NOT NULL, summary TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    session_hash TEXT NOT NULL, request_id TEXT NOT NULL, status TEXT NOT NULL,
                    settings TEXT NOT NULL, error TEXT, output_message_id TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(conversation_id, request_id));
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_run ON runs(conversation_id)
                    WHERE status IN ('pending','running');
                CREATE TABLE IF NOT EXISTS events (
                    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL, event TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(run_id,seq));
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY, paper_id TEXT REFERENCES papers(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL, title TEXT NOT NULL, payload TEXT NOT NULL,
                    markdown TEXT NOT NULL, created_at TEXT NOT NULL);
            """)
        self._migrate()
        with self.connect(system_write=True) as db:
            db.execute("INSERT OR IGNORE INTO collections(id,name,created_at,scope,owner_id) VALUES ('library','我的论文库',?,'personal',?)", (now(), LOCAL_OWNER))
            db.execute("INSERT OR IGNORE INTO collections(id,name,created_at,scope,owner_id) VALUES (?, '系统论文库',?,'system',NULL)", (SYSTEM_COLLECTION, now()))
            db.executescript("""
                DROP TRIGGER IF EXISTS immutable_system_collection_update;
                CREATE TRIGGER immutable_system_collection_update BEFORE UPDATE ON collections
                WHEN (OLD.scope='system' OR NEW.scope='system') AND system_write_allowed()=0 BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_collection_delete BEFORE DELETE ON collections
                WHEN OLD.scope='system' AND system_write_allowed()=0 BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_collection_insert BEFORE INSERT ON collections
                WHEN NEW.scope='system' AND system_write_allowed()=0 BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_paper_insert BEFORE INSERT ON papers
                WHEN (SELECT scope FROM collections WHERE id=NEW.collection_id)='system' AND system_write_allowed()=0
                BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_paper_update BEFORE UPDATE ON papers
                WHEN ((SELECT scope FROM collections WHERE id=OLD.collection_id)='system'
                   OR (SELECT scope FROM collections WHERE id=NEW.collection_id)='system') AND system_write_allowed()=0
                BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_paper_delete BEFORE DELETE ON papers
                WHEN (SELECT scope FROM collections WHERE id=OLD.collection_id)='system' AND system_write_allowed()=0
                BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_chunk_insert BEFORE INSERT ON chunks
                WHEN (SELECT c.scope FROM papers p JOIN collections c ON p.collection_id=c.id WHERE p.id=NEW.paper_id)='system'
                AND system_write_allowed()=0 BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                DROP TRIGGER IF EXISTS immutable_system_chunk_update;
                CREATE TRIGGER immutable_system_chunk_update BEFORE UPDATE ON chunks
                WHEN ((SELECT c.scope FROM papers p JOIN collections c ON p.collection_id=c.id WHERE p.id=OLD.paper_id)='system'
                  OR (SELECT c.scope FROM papers p JOIN collections c ON p.collection_id=c.id WHERE p.id=NEW.paper_id)='system')
                AND system_write_allowed()=0 BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_system_chunk_delete BEFORE DELETE ON chunks
                WHEN (SELECT c.scope FROM papers p JOIN collections c ON p.collection_id=c.id WHERE p.id=OLD.paper_id)='system'
                AND system_write_allowed()=0 BEGIN SELECT RAISE(ABORT,'system_library_read_only'); END;
            """)

    def _migrate(self):
        with self.connect(system_write=True) as db:
            additions = {
                "collections": {"scope": "TEXT NOT NULL DEFAULT 'personal'", "owner_id": "TEXT DEFAULT 'local'"},
                "papers": {"metadata": "TEXT NOT NULL DEFAULT '{}'"},
                "conversations": {"owner_id": "TEXT NOT NULL DEFAULT 'local'"},
                "artifacts": {"owner_id": "TEXT NOT NULL DEFAULT 'local'", "cache_key": "TEXT", "workflow_run_id": "TEXT"},
                "runs": {"outcome": "TEXT NOT NULL DEFAULT 'pending'", "task_type": "TEXT NOT NULL DEFAULT 'auto'"},
            }
            for table, columns in additions.items():
                existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, kind in columns.items():
                    if name not in existing:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            global_digest = any(
                [r["name"] for r in db.execute(f"PRAGMA index_info('{index['name']}')")] == ["sha256"]
                for index in db.execute("PRAGMA index_list(papers)") if index["unique"]
            )
        if global_digest:
            # Preserve existing IDs and child rows while replacing the global
            # digest constraint with per-collection deduplication.
            with self.connect(system_write=True) as db:
                db.execute("PRAGMA foreign_keys=OFF")
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE papers_next (
                    id TEXT PRIMARY KEY,collection_id TEXT NOT NULL REFERENCES collections(id),
                    title TEXT NOT NULL,filename TEXT NOT NULL,sha256 TEXT NOT NULL,text TEXT NOT NULL,
                    total_pages INTEGER NOT NULL,indexed_pages INTEGER NOT NULL,character_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,metadata TEXT NOT NULL DEFAULT '{}',UNIQUE(collection_id,sha256))""")
                db.execute("INSERT INTO papers_next SELECT id,collection_id,title,filename,sha256,text,total_pages,indexed_pages,character_count,created_at,metadata FROM papers")
                db.execute("DROP TABLE papers")
                db.execute("ALTER TABLE papers_next RENAME TO papers")
                if db.execute("PRAGMA foreign_key_check").fetchone():
                    raise RuntimeError("Database migration failed its foreign-key check.")
        with self.connect(system_write=True) as db:
            db.executescript("""
                CREATE INDEX IF NOT EXISTS artifact_cache ON artifacts(paper_id,cache_key,created_at);
                CREATE TABLE IF NOT EXISTS research_notes (
                    id TEXT PRIMARY KEY,owner_id TEXT NOT NULL,title TEXT NOT NULL,content TEXT NOT NULL,
                    paper_ids TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    id TEXT PRIMARY KEY,paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
                    focus TEXT NOT NULL,cache_key TEXT NOT NULL,version TEXT NOT NULL,revision TEXT NOT NULL,
                    model TEXT NOT NULL,status TEXT NOT NULL,last_node TEXT NOT NULL DEFAULT '',
                    quality TEXT NOT NULL DEFAULT 'pending',artifact_id TEXT,error TEXT,
                    usage TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS document_profiles (
                    paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
                    revision TEXT NOT NULL,version TEXT NOT NULL,payload TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS tool_invocations (
                    id TEXT NOT NULL,run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,operation_key TEXT NOT NULL,status TEXT NOT NULL,
                    result TEXT,error_code TEXT,started_at TEXT NOT NULL,finished_at TEXT,
                    PRIMARY KEY(run_id,id));
                CREATE INDEX IF NOT EXISTS invocation_run ON tool_invocations(run_id,started_at);
                CREATE TABLE IF NOT EXISTS semantic_vectors (
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    model_version TEXT NOT NULL,text_hash TEXT NOT NULL,vector BLOB NOT NULL,
                    PRIMARY KEY(chunk_id,model_version));
                CREATE TABLE IF NOT EXISTS external_references (
                    id TEXT PRIMARY KEY,owner_id TEXT NOT NULL,provider TEXT NOT NULL,external_id TEXT NOT NULL,
                    payload TEXT NOT NULL,created_at TEXT NOT NULL,UNIQUE(owner_id,provider,external_id));
                PRAGMA user_version=3;
            """)
            db.execute("UPDATE runs SET outcome=CASE WHEN status='failed' THEN 'failed' ELSE 'unknown' END WHERE outcome='pending' AND status NOT IN ('pending','running')")

    def recover_interrupted(self):
        """Called once by the API process, never by maintenance readers."""
        with self.connect() as db:
            db.execute("UPDATE runs SET status='interrupted',outcome='unknown',error='服务已重启，请重新发起任务。',updated_at=? WHERE status IN ('pending','running')", (now(),))
            db.execute("UPDATE workflow_runs SET status='interrupted',error='服务已重启，可显式恢复未完成分析。',updated_at=? WHERE status='running'", (now(),))

    @contextmanager
    def connect(self, *, system_write=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.create_function("system_write_allowed", 0, lambda: int(system_write))
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def rows(self, sql: str, args=()) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()) -> dict | None:
        rows = self.rows(sql, args)
        return rows[0] if rows else None

    def execute(self, sql: str, args=()):
        with self.connect() as db:
            db.execute(sql, args)

    def _paper_value(self, value: dict | None, include_text=False) -> dict | None:
        if value is None:
            return None
        value["metadata"] = json.loads(value.get("metadata") or "{}")
        value["read_only"] = value["library_scope"] == "system"
        value["has_pdf"] = (self.pdf_dir / f"{value['id']}.pdf").is_file()
        value["full_text_status"] = value["metadata"].get("full_text_status", "full_text")
        profile = value.pop('document_profile_payload', None)
        if profile:
            data = json.loads(profile)
            value["document_profile"] = data
            value["original_title"] = value["title"]
            value["title"] = data["display_title"]
        if not include_text:
            value.pop("text", None)
        return value

    def paper(self, paper_id: str, include_text=False) -> dict | None:
        row = self.one("""SELECT p.*,c.scope AS library_scope,dp.payload AS document_profile_payload FROM papers p JOIN collections c ON c.id=p.collection_id LEFT JOIN document_profiles dp ON dp.paper_id=p.id
            WHERE p.id=? AND (c.scope='system' OR c.owner_id=?)""", (paper_id, LOCAL_OWNER))
        return self._paper_value(row, include_text)

    def papers(self, collection_id: str | None = None, library_scope: str | None = None) -> list[dict]:
        clauses, args = ["(c.scope='system' OR c.owner_id=?)"], [LOCAL_OWNER]
        if collection_id:
            clauses.append("p.collection_id=?")
            args.append(collection_id)
        if library_scope in {"personal", "system"}:
            clauses.append("c.scope=?")
            args.append(library_scope)
        rows = self.rows("""SELECT p.id,p.collection_id,p.title,p.filename,p.total_pages,p.indexed_pages,
            p.character_count,p.created_at,p.metadata,c.scope AS library_scope,dp.payload AS document_profile_payload
            FROM papers p JOIN collections c ON c.id=p.collection_id LEFT JOIN document_profiles dp ON dp.paper_id=p.id WHERE """ + " AND ".join(clauses) + " ORDER BY p.created_at DESC", args)
        return [self._paper_value(row) for row in rows]

    def chunks(self, paper_ids: list[str]) -> list[dict]:
        visible = [p for p in paper_ids if self.paper(p)]
        if not visible:
            return []
        marks = ",".join("?" for _ in visible)
        return self.rows(f"SELECT * FROM chunks WHERE paper_id IN ({marks}) ORDER BY paper_id,page_start,id", visible)

    def messages(self, conversation_id: str) -> list[dict]:
        rows = self.rows("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at,rowid", (conversation_id,))
        for row in rows:
            row["metadata"] = json.loads(row["metadata"])
        return rows

    def add_message(self, conversation_id: str, role: str, content: str, metadata: dict | None = None) -> str:
        message_id = uid()
        with self.connect() as db:
            db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?)", (message_id, conversation_id, role, content, encode(metadata or {}), now()))
            db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), conversation_id))
        return message_id

    def event(self, run_id: str, event: str, data: dict):
        with self.connect() as db:
            db.execute("INSERT INTO events SELECT ?,COALESCE(MAX(seq),0)+1,?,? FROM events WHERE run_id=?", (run_id, event, encode(data), run_id))

    def events(self, run_id: str, after: int) -> list[dict]:
        rows = self.rows("SELECT seq,event,data FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 200", (run_id, after))
        for row in rows:
            row["data"] = json.loads(row["data"])
        return rows

    def add_artifact(self, kind: str, title: str, payload: dict, markdown: str, paper_id: str | None = None, *, cache_key=None, workflow_run_id=None) -> dict:
        artifact_id = uid()
        self.execute("""INSERT INTO artifacts(id,paper_id,kind,title,payload,markdown,created_at,owner_id,cache_key,workflow_run_id)
            VALUES (?,?,?,?,?,?,?,?,?,?)""", (artifact_id, paper_id, kind, title, encode(payload), markdown, now(), LOCAL_OWNER, cache_key, workflow_run_id))
        return {"id": artifact_id, "kind": kind, "title": title, "paper_id": paper_id}

    def artifact(self, artifact_id: str) -> dict | None:
        row = self.one("SELECT * FROM artifacts WHERE id=? AND owner_id=?", (artifact_id, LOCAL_OWNER))
        if row:
            row["payload"] = json.loads(row["payload"])
        return row

    def latest_analysis(self, paper_id: str, cache_key: str | None = None) -> dict | None:
        condition, args = (" AND cache_key=?", (paper_id, LOCAL_OWNER, cache_key)) if cache_key else ("", (paper_id, LOCAL_OWNER))
        row = self.one("SELECT id FROM artifacts WHERE paper_id=? AND owner_id=? AND kind='analysis'" + condition + " ORDER BY created_at DESC LIMIT 1", args)
        return self.artifact(row["id"]) if row else None

    def save_note(self, title: str, content: str, paper_ids: list[str]) -> dict:
        if any(not self.paper(p) for p in paper_ids):
            raise ValueError("笔记中包含不可访问的论文。")
        note_id, timestamp = uid(), now()
        self.execute("INSERT INTO research_notes VALUES (?,?,?,?,?,?,?)", (note_id, LOCAL_OWNER, title, content, encode(paper_ids), timestamp, timestamp))
        return {"id": note_id, "title": title, "content": content, "paper_ids": paper_ids, "created_at": timestamp}

    def notes(self, query="") -> list[dict]:
        rows = self.rows("SELECT * FROM research_notes WHERE owner_id=? ORDER BY updated_at DESC LIMIT 200", (LOCAL_OWNER,))
        terms = query.casefold().split()
        for row in rows:
            row["paper_ids"] = json.loads(row["paper_ids"])
        if terms:
            rows = [r for r in rows if all(t in (r["title"] + " " + r["content"]).casefold() for t in terms)]
        return rows[:30]

