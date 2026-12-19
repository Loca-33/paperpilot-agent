"""FastAPI entry point for the local PaperPilot workspace."""

import asyncio
import json
import re
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from research.models import PaperAnalysis, ReproductionPlan
from research.workspace_generator import build_reproduction_workspace

from .config import (
    ALLOWED_ORIGINS, COOKIE_NAME, DATA_DIR, DEFAULT_MODEL, MAX_UPLOAD_BYTES,
    ROOT, SAVED_CREDENTIAL_COOKIE_SECONDS, SESSION_SECONDS,
)
from .credential_vault import CredentialStorageError, CredentialVault
from .library import choose_scope, ingest
from .schemas import ConversationInput, CredentialsInput, NameInput, RunInput, NoteInput, ResumeInput, ReferenceInput
from .sessions import Session, Sessions
from .storage import Store, encode, now, uid


def create_app(data_dir: Path | None = None, gateway_factory=None, *, seed_system=True) -> FastAPI:
    from .runtime import RunManager
    store = Store(Path(data_dir or DATA_DIR))
    store.recover_interrupted()
    if seed_system:
        from .catalog import install_catalog
        install_catalog(store)
    from .documents import refresh_personal_profiles
    from .semantic_index import index_status, index_pending
    refresh_personal_profiles(store)
    sessions = Sessions()
    vault = CredentialVault(store.root)
    manager = RunManager(store, gateway_factory=gateway_factory)
    uploads = asyncio.Semaphore(2)

    @asynccontextmanager
    async def lifespan(app):
        stopping = threading.Event()
        async def maintain_index():
            while not stopping.is_set():
                info = index_status(store)
                if info["available"] and info["indexed_chunks"] < info["total_chunks"]:
                    await asyncio.to_thread(index_pending, store, stop_event=stopping)
                await asyncio.sleep(5)
        indexing = asyncio.create_task(maintain_index())
        try:
            yield
        finally:
            stopping.set()
            indexing.cancel()
            await asyncio.gather(indexing, return_exceptions=True)
            await manager.close()
            for value in sessions.values.values():
                value.api_key = ""
            sessions.values.clear()

    app = FastAPI(title="PaperPilot Research Workspace", version="3.1.0", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.state.store, app.state.sessions, app.state.manager = store, sessions, manager
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver", "backend"])

    @app.middleware("http")
    async def browser_boundary(request: Request, call_next):
        if request.url.path.startswith("/api/v1") and request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("x-paperpilot-client") != "web" or (origin and origin not in ALLOWED_ORIGINS):
                return JSONResponse({"detail": "请求来源不受信任，请从本地 PaperPilot 网页操作。"}, status_code=403)
        if request.url.path == "/api/v1/papers" and request.method == "POST":
            # Reject before multipart parsing can spool a large body to disk.
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"detail": "上传内容长度无效。"}, status_code=400)
            if length > MAX_UPLOAD_BYTES + 65536:
                return JSONResponse({"detail": "每篇 PDF 不能超过 20 MB。"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def input_error(request, exc):
        # ValidationError normally echoes rejected input, including passwords.
        return JSONResponse({"detail": "输入格式或长度不符合要求，请检查后重试。"}, status_code=422)

    def find_session(token: str | None) -> Session | None:
        value = sessions.get(token)
        if value:
            return value
        try:
            saved = vault.load(token)
        except CredentialStorageError:
            raise HTTPException(503, "无法读取本机的 DeepSeek 配置，请检查数据目录后重试。") from None
        if saved is None:
            return None
        api_key, model = saved
        return sessions.create(saved_token=token, api_key=api_key, model=model)

    def set_session_cookie(request: Request, response: Response, value: Session):
        max_age = SAVED_CREDENTIAL_COOKIE_SECONDS if value.api_key else SESSION_SECONDS
        response.set_cookie(
            COOKIE_NAME, value.token, httponly=True, samesite="strict",
            secure=request.url.scheme == "https", max_age=max_age, path="/",
        )

    async def session_required(request: Request) -> Session:
        value = find_session(request.cookies.get(COOKIE_NAME))
        if not value:
            raise HTTPException(401, "当前会话已过期，请刷新页面重新连接。")
        return value

    def session_info(value: Session) -> dict:
        return {"configured": bool(value.api_key), "model": value.model, "workspace": "local-single-user", "engine": "miiflow-agent 2.0.1 + LangGraph", "version": "3.1.0"}

    def paper_required(paper_id: str):
        paper = store.paper(paper_id)
        if not paper:
            raise HTTPException(404, "论文不存在或已删除。")
        return paper

    def conversation_required(conversation_id: str):
        value = store.one("SELECT * FROM conversations WHERE id=?", (conversation_id,))
        if not value:
            raise HTTPException(404, "对话不存在。")
        value["settings"] = json.loads(value["settings"])
        return value

    def run_required(run_id: str, session: Session):
        value = store.one("SELECT * FROM runs WHERE id=? AND session_hash=?", (run_id, session.fingerprint))
        if not value:
            raise HTTPException(404, "任务不存在，或不属于当前浏览器会话。")
        return value

    @app.get("/api/v1/health")
    async def health():
        return {"status": "ok", "version": "3.1.0", "engine": "miiflow-agent 2.0.1 + LangGraph"}

    @app.get("/api/v1/session")
    async def bootstrap(request: Request, response: Response):
        value = find_session(request.cookies.get(COOKIE_NAME))
        if not value:
            value = sessions.create()
            set_session_cookie(request, response, value)
        elif value.api_key:
            set_session_cookie(request, response, value)
        return session_info(value)

    @app.put("/api/v1/session/credentials")
    async def credentials(
        request: Request, response: Response, body: CredentialsInput,
        value: Session = Depends(session_required),
    ):
        key = value.api_key if body.api_key is None else body.api_key.strip()
        model = value.model if body.model is None else body.model.strip()
        if not key:
            raise HTTPException(422, "请填写 DeepSeek API Key。")
        if not re.fullmatch(r"[!-~]{10,512}", key):
            raise HTTPException(422, "API Key 格式不正确。")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", model):
            raise HTTPException(422, "模型名称应使用官方模型 ID。")
        try:
            vault.save(value.token, key, model)
        except CredentialStorageError:
            raise HTTPException(503, "无法保存 DeepSeek 配置，请检查数据目录的写入权限。") from None
        value.api_key, value.model = key, model
        set_session_cookie(request, response, value)
        return session_info(value)

    @app.delete("/api/v1/session/credentials")
    async def clear_credentials(value: Session = Depends(session_required)):
        try:
            vault.clear(value.token)
        except CredentialStorageError:
            raise HTTPException(503, "无法清除 DeepSeek 配置，请检查数据目录的写入权限。") from None
        value.api_key, value.model = "", DEFAULT_MODEL
        await manager.cancel_session(value.fingerprint)
        return session_info(value)

    @app.get("/api/v1/collections")
    async def collections(value: Session = Depends(session_required)):
        return store.rows("SELECT c.id,c.name,c.scope,c.created_at,COUNT(p.id) AS paper_count FROM collections c LEFT JOIN papers p ON p.collection_id=c.id GROUP BY c.id ORDER BY c.created_at")

    @app.post("/api/v1/collections", status_code=201)
    async def create_collection(body: NameInput, value: Session = Depends(session_required)):
        if not body.name.strip():
            raise HTTPException(422, "名称不能为空。")
        collection_id = uid()
        store.execute("INSERT INTO collections(id,name,created_at,scope,owner_id) VALUES (?,?,?,'personal','local')", (collection_id, body.name.strip(), now()))
        return {"id": collection_id, "name": body.name.strip()}

    @app.get("/api/v1/papers")
    async def papers(collection_id: str | None = None, library_scope: str = "personal", value: Session = Depends(session_required)):
        if library_scope not in {"personal", "system", "both"}:
            raise HTTPException(422, "论文库范围无效。")
        rows = store.papers(collection_id, library_scope)
        return sorted(rows, key=lambda p: p["metadata"].get("citation_count", 0), reverse=True) if library_scope == "system" else rows

    @app.get("/api/v1/index/status")
    async def semantic_index_status(value: Session = Depends(session_required)):
        return index_status(store)

    @app.post("/api/v1/papers", status_code=201)
    async def upload_paper(file: UploadFile = File(...), collection_id: str = Form("library"), value: Session = Depends(session_required)):
        destination = store.one("SELECT scope FROM collections WHERE id=?", (collection_id,))
        if destination and destination["scope"] == "system":
            await file.close()
            raise HTTPException(403, "系统论文库只读，不能上传或替换资料。")
        if not (file.filename or "").lower().endswith(".pdf"):
            await file.close()
            raise HTTPException(415, "当前仅支持 PDF 文件。")
        content = bytearray()
        try:
            while block := await file.read(65536):
                content.extend(block)
                if len(content) > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "每篇 PDF 不能超过 20 MB。")
            async with uploads:
                return await asyncio.to_thread(ingest, store, bytes(content), file.filename or "paper.pdf", collection_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except sqlite3.IntegrityError:
            raise HTTPException(409, "这篇论文可能已被另一上传任务保存，请刷新论文库。")
        finally:
            await file.close()

    @app.get("/api/v1/papers/{paper_id}")
    async def paper_detail(paper_id: str, value: Session = Depends(session_required)):
        return paper_required(paper_id)

    @app.get("/api/v1/papers/{paper_id}/profile")
    async def document_profile(paper_id: str, value: Session = Depends(session_required)):
        paper_required(paper_id)
        from .documents import get_profile
        return {**get_profile(store, paper_id), "semantic_index": index_status(store, paper_id)}

    @app.patch("/api/v1/papers/{paper_id}")
    async def rename_paper(paper_id: str, body: NameInput, value: Session = Depends(session_required)):
        paper = paper_required(paper_id)
        if paper["read_only"]:
            raise HTTPException(403, "系统论文库只读，不能修改标题。")
        if not body.name.strip():
            raise HTTPException(422, "标题不能为空。")
        metadata = {**paper["metadata"], "display_title_override": body.name.strip()}
        store.execute("UPDATE papers SET metadata=? WHERE id=?", (encode(metadata), paper_id))
        from .documents import get_profile
        get_profile(store, paper_id, refresh=True)
        return paper_required(paper_id)

    @app.get("/api/v1/papers/{paper_id}/file")
    async def paper_file(paper_id: str, value: Session = Depends(session_required)):
        paper = paper_required(paper_id)
        path = store.pdf_dir / f"{paper['id']}.pdf"
        if not path.is_file():
            raise HTTPException(404, "原始 PDF 文件不存在。")
        return FileResponse(path, media_type="application/pdf", filename=paper["filename"], content_disposition_type="inline")

    @app.delete("/api/v1/papers/{paper_id}", status_code=204)
    async def delete_paper(paper_id: str, value: Session = Depends(session_required)):
        paper = paper_required(paper_id)
        if paper["read_only"]:
            raise HTTPException(403, "系统论文库只读，不能修改或删除。")
        if manager.has_active_runs():
            raise HTTPException(409, "请先停止正在运行的任务，再删除论文。")
        # Stored IDs are generated by this application, never a supplied path.
        if not re.fullmatch(r"[0-9a-f]{32}", paper["id"]):
            raise HTTPException(400, "论文标识无效。")
        store.execute("DELETE FROM papers WHERE id=?", (paper_id,))
        (store.pdf_dir / f"{paper_id}.pdf").unlink(missing_ok=True)
        return Response(status_code=204)

    @app.get("/api/v1/papers/{paper_id}/artifacts")
    async def paper_artifacts(paper_id: str, value: Session = Depends(session_required)):
        paper_required(paper_id)
        return store.rows("SELECT id,paper_id,kind,title,created_at FROM artifacts WHERE paper_id=? AND owner_id='local' ORDER BY created_at DESC", (paper_id,))

    @app.get("/api/v1/papers/{paper_id}/outline")
    async def paper_outline(paper_id: str, value: Session = Depends(session_required)):
        from .outlines import get_outline
        paper_required(paper_id)
        return get_outline(store, paper_id)

    @app.get("/api/v1/papers/{paper_id}/workflows")
    async def paper_workflows(paper_id: str, value: Session = Depends(session_required)):
        paper_required(paper_id)
        return store.rows("SELECT id,paper_id,focus,model,status,last_node,quality,error,artifact_id,created_at,updated_at FROM workflow_runs WHERE paper_id=? ORDER BY created_at DESC LIMIT 20", (paper_id,))

    @app.post("/api/v1/workflows/{workflow_id}/resume", status_code=202)
    async def resume_workflow(workflow_id: str, body: ResumeInput, value: Session = Depends(session_required)):
        workflow = store.one("SELECT * FROM workflow_runs WHERE id=?", (workflow_id,))
        if not workflow:
            raise HTTPException(404, "分析任务不存在。")
        paper = paper_required(workflow["paper_id"])
        if workflow["status"] not in {"interrupted", "failed", "cancelled"}:
            raise HTTPException(409, "该分析已完成或正在运行。")
        if not value.api_key:
            raise HTTPException(400, "请先配置自己的 DeepSeek API Key。")
        from .workflows.analysis_graph import WORKFLOW_VERSION
        if workflow["model"] != value.model or workflow["version"] != WORKFLOW_VERSION or workflow["revision"] != paper["sha256"]:
            raise HTTPException(409, "模型、论文或工作流版本已变化，请使用原模型恢复，或重新发起分析。")
        # Reuse a conversation created for the same resume request.
        existing = store.one("SELECT conversation_id,id,status FROM runs WHERE request_id=? AND session_hash=?", (body.request_id, value.fingerprint))
        if existing:
            return {"id": existing["id"], "status": existing["status"], "conversation_id": existing["conversation_id"]}
        conversation = await create_conversation(ConversationInput(title="恢复论文分析"), value)
        result = await create_run(conversation["id"], RunInput(message="从检查点继续分析：" + workflow["focus"], source_mode="papers", paper_ids=[workflow["paper_id"]], resume_workflow_id=workflow_id, request_id=body.request_id), value)
        return {**result, "conversation_id": conversation["id"]}

    @app.get("/api/v1/system-library")
    async def system_library(value: Session = Depends(session_required)):
        from .catalog import load_catalog
        catalog = load_catalog()
        entries = store.papers(library_scope="system")
        return {"version": catalog["version"], "selection_method": catalog["selection_method"], "ranking_queries": catalog["ranking_queries"], "papers": len(entries), "full_text": sum(p["full_text_status"] == "full_text" for p in entries), "read_only": True}

    @app.get("/api/v1/discovery")
    async def discover_papers(query: str, sort: str = "relevance", value: Session = Depends(session_required)):
        from .discovery import search_external
        try:
            return await search_external(query, 8, sort)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/v1/references")
    async def references(value: Session = Depends(session_required)):
        from .references import list_references
        return list_references(store)

    @app.post("/api/v1/references", status_code=201)
    async def save_reference(body: ReferenceInput, value: Session = Depends(session_required)):
        from .references import save_reference as save
        return save(store, body.model_dump())

    @app.delete("/api/v1/references/{reference_id}", status_code=204)
    async def delete_reference(reference_id: str, value: Session = Depends(session_required)):
        store.execute("DELETE FROM external_references WHERE id=? AND owner_id='local'", (reference_id,))
        return Response(status_code=204)

    @app.get("/api/v1/notes")
    async def notes(query: str = "", value: Session = Depends(session_required)):
        return store.notes(query[:300])

    @app.post("/api/v1/notes", status_code=201)
    async def create_note(body: NoteInput, value: Session = Depends(session_required)):
        if not body.title.strip() or not body.content.strip():
            raise HTTPException(422, "笔记标题和内容不能为空。")
        try:
            return store.save_note(body.title.strip(), body.content.strip(), body.paper_ids)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/api/v1/notes/{note_id}")
    async def update_note(note_id: str, body: NoteInput, value: Session = Depends(session_required)):
        if not store.one("SELECT id FROM research_notes WHERE id=? AND owner_id='local'", (note_id,)):
            raise HTTPException(404, "笔记不存在。")
        if not body.title.strip() or not body.content.strip() or any(not store.paper(p) for p in body.paper_ids):
            raise HTTPException(422, "笔记内容或论文范围无效。")
        store.execute("UPDATE research_notes SET title=?,content=?,paper_ids=?,updated_at=? WHERE id=? AND owner_id='local'", (body.title.strip(), body.content.strip(), encode(body.paper_ids), now(), note_id))
        return next(n for n in store.notes() if n["id"] == note_id)

    @app.delete("/api/v1/notes/{note_id}", status_code=204)
    async def delete_note(note_id: str, value: Session = Depends(session_required)):
        if not store.one("SELECT id FROM research_notes WHERE id=? AND owner_id='local'", (note_id,)):
            raise HTTPException(404, "笔记不存在。")
        store.execute("DELETE FROM research_notes WHERE id=? AND owner_id='local'", (note_id,))
        return Response(status_code=204)

    @app.get("/api/v1/conversations")
    async def conversations(value: Session = Depends(session_required)):
        rows = store.rows("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 150")
        for row in rows:
            row["settings"] = json.loads(row["settings"])
        return rows

    @app.post("/api/v1/conversations", status_code=201)
    async def create_conversation(body: ConversationInput, value: Session = Depends(session_required)):
        conversation_id, timestamp = uid(), now()
        title = body.title.strip() or "新对话"
        store.execute("INSERT INTO conversations(id,title,created_at,updated_at,settings) VALUES (?,?,?,?,?)", (conversation_id, title, timestamp, timestamp, "{}"))
        return conversation_required(conversation_id)

    @app.get("/api/v1/conversations/{conversation_id}")
    async def conversation_detail(conversation_id: str, value: Session = Depends(session_required)):
        conversation = conversation_required(conversation_id)
        active = store.one("SELECT id,status FROM runs WHERE conversation_id=? AND session_hash=? AND status IN ('pending','running') ORDER BY created_at DESC LIMIT 1", (conversation_id, value.fingerprint))
        return {**conversation, "messages": store.messages(conversation_id), "active_run": active}

    @app.patch("/api/v1/conversations/{conversation_id}")
    async def rename_conversation(conversation_id: str, body: NameInput, value: Session = Depends(session_required)):
        conversation_required(conversation_id)
        if not body.name.strip():
            raise HTTPException(422, "名称不能为空。")
        store.execute("UPDATE conversations SET title=?,updated_at=? WHERE id=?", (body.name.strip(), now(), conversation_id))
        return conversation_required(conversation_id)

    @app.delete("/api/v1/conversations/{conversation_id}", status_code=204)
    async def delete_conversation(conversation_id: str, value: Session = Depends(session_required)):
        conversation_required(conversation_id)
        if store.one("SELECT id FROM runs WHERE conversation_id=? AND status IN ('pending','running')", (conversation_id,)):
            raise HTTPException(409, "请先停止该对话的任务。")
        store.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
        return Response(status_code=204)

    @app.post("/api/v1/conversations/{conversation_id}/runs", status_code=202)
    async def create_run(conversation_id: str, body: RunInput, value: Session = Depends(session_required)):
        conversation_required(conversation_id)
        if not value.api_key:
            raise HTTPException(400, "请先在设置中填入自己的 DeepSeek API Key。")
        text = body.message.strip()
        if not text:
            raise HTTPException(422, "问题不能为空。")
        existing = store.one("SELECT id,status,session_hash FROM runs WHERE conversation_id=? AND request_id=?", (conversation_id, body.request_id))
        if existing:
            if existing["session_hash"] != value.fingerprint:
                raise HTTPException(409, "请求标识已被使用，请重新发送。")
            return {"id": existing["id"], "status": existing["status"]}
        if len(manager.tasks) >= 4:
            raise HTTPException(429, "当前已有多个任务，请等待或停止部分任务。")
        try:
            scope = [] if body.source_mode == "general" else choose_scope(store, body.paper_ids, body.collection_id, body.library_scope)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if body.resume_workflow_id:
            workflow = store.one("SELECT * FROM workflow_runs WHERE id=?", (body.resume_workflow_id,))
            if not workflow or workflow["paper_id"] not in scope or workflow["status"] not in {"interrupted", "failed", "cancelled"}:
                raise HTTPException(400, "当前任务不可恢复或不在所选范围内。")
        settings = {"source_mode": body.source_mode, "paper_ids": body.paper_ids, "collection_id": body.collection_id, "library_scope": body.library_scope}
        run_id, timestamp = uid(), now()
        user_metadata = {"retrieval_scope": {"source_mode": body.source_mode, "paper_ids": sorted(set(scope))}}
        try:
            with store.connect() as db:
                db.execute("INSERT INTO runs(id,conversation_id,session_hash,request_id,status,settings,error,output_message_id,created_at,updated_at,task_type) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (run_id, conversation_id, value.fingerprint, body.request_id, "pending", encode(settings), None, None, timestamp, timestamp, body.task_type))
                db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?)", (uid(), conversation_id, "user", text, encode(user_metadata), timestamp))
                db.execute("UPDATE conversations SET settings=?,updated_at=? WHERE id=?", (encode(settings), timestamp, conversation_id))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "这段对话已有任务正在运行，请等待或停止后重试。")
        manager.start(run_id, conversation_id, text, body.source_mode, scope, value.api_key, value.model, body.resume_workflow_id, body.task_type, body.paper_ids)
        return {"id": run_id, "status": "pending"}

    @app.get("/api/v1/runs/{run_id}")
    async def run_detail(run_id: str, value: Session = Depends(session_required)):
        run = run_required(run_id, value)
        result = {key: run[key] for key in ("id", "conversation_id", "status", "outcome", "task_type", "error", "created_at", "updated_at", "output_message_id")}
        result["tools"] = store.rows("SELECT id,name,status,error_code,started_at,finished_at FROM tool_invocations WHERE run_id=? ORDER BY started_at", (run_id,))
        return result

    @app.post("/api/v1/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, value: Session = Depends(session_required)):
        run_required(run_id, value)
        await manager.cancel(run_id)
        return {"id": run_id, "status": store.one("SELECT status FROM runs WHERE id=?", (run_id,))["status"]}

    @app.get("/api/v1/runs/{run_id}/events")
    async def stream_run(run_id: str, request: Request, after: int = 0, value: Session = Depends(session_required)):
        run_required(run_id, value)
        try:
            cursor = max(0, after, int(request.headers.get("last-event-id", "0")))
        except ValueError:
            raise HTTPException(400, "事件位置无效。")

        async def events():
            nonlocal cursor
            ticks = 0
            while True:
                if await request.is_disconnected():
                    return
                # Read status first. A run can finish while a chunk is in flight;
                # reading it last could close the stream before its remaining text.
                run = store.one("SELECT status,error,outcome FROM runs WHERE id=?", (run_id,))
                if not run:
                    return
                rows = store.events(run_id, cursor)
                for row in rows:
                    cursor = row["seq"]
                    yield f"id: {cursor}\nevent: {row['event']}\ndata: {encode(row['data'])}\n\n"
                    if row["event"] in {"complete", "failed", "cancelled", "interrupted"}:
                        return
                if len(rows) == 200:
                    continue
                if run["status"] not in {"pending", "running"}:
                    # Terminal event also closes a fresh/reconnected stream.
                    event = "complete" if run["status"] == "completed" else run["status"]
                    terminal = {"message": run["error"] or "", "run_id": run_id, "outcome": run["outcome"]}
                    yield f"id: {cursor + 1}\nevent: {event}\ndata: {encode(terminal)}\n\n"
                    return
                ticks += 1
                if ticks % 25 == 0:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(.3)
        return StreamingResponse(events(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})

    @app.get("/api/v1/artifacts/{artifact_id}")
    async def artifact_detail(artifact_id: str, value: Session = Depends(session_required)):
        artifact = store.artifact(artifact_id)
        if not artifact:
            raise HTTPException(404, "研究成果不存在。")
        return artifact

    @app.get("/api/v1/artifacts/{artifact_id}/download")
    async def download_artifact(artifact_id: str, format: str = "md", value: Session = Depends(session_required)):
        artifact = store.artifact(artifact_id)
        if not artifact:
            raise HTTPException(404, "研究成果不存在。")
        paper = paper_required(artifact["paper_id"]) if artifact["paper_id"] else None
        label = paper["filename"].rsplit(".", 1)[0] if paper else artifact["title"]
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", label)[:75].strip(" .") or "paperpilot"
        stem = f"{stem}_{artifact['kind']}_{artifact['id'][:8]}"
        filename = f"{stem}.{format}"
        if format == "md":
            content, media = artifact["markdown"].encode(), "text/markdown; charset=utf-8"
        elif format == "json":
            content, media = json.dumps(artifact["payload"], ensure_ascii=False, indent=2).encode(), "application/json"
        elif format == "zip" and artifact["kind"] == "plan" and artifact["paper_id"]:
            basis_id = artifact["payload"].get("basis_analysis_id")
            reading = store.artifact(basis_id) if basis_id else store.latest_analysis(artifact["paper_id"]) if "planning_depth" not in artifact["payload"] else None
            if reading and reading["paper_id"] != artifact["paper_id"]:
                reading = None
            # A light plan intentionally does not create a full analysis. Its
            # safe skeleton must still be downloadable without another API call.
            facts = reading["payload"] if reading else {"title": paper["title"], "explicit_missing_information": ["本工程基于轻量实验建议生成，未提取完整论文事实；配置需要人工核对。"]}
            plan = ReproductionPlan.model_validate(artifact["payload"])
            analysis = PaperAnalysis(
                title=facts.get("title", "未找到"), authors=facts.get("authors", []),
                one_sentence_summary=facts.get("one_sentence_summary", ""),
                research_problem=facts.get("research_problem", ""), core_contributions=facts.get("core_contributions", []),
                method_summary=facts.get("method_summary", ""), datasets=facts.get("datasets", []),
                baselines=facts.get("baselines", []), metrics=facts.get("metrics", []),
                experiment_setup=facts.get("experiment_setup", []), code_url=facts.get("code_url"), dataset_url=facts.get("dataset_url"),
                missing_information=facts.get("explicit_missing_information", []), evidence=facts.get("evidence", []),
                **plan.model_dump(),
            )
            paper = paper_required(artifact["paper_id"])
            content, media = build_reproduction_workspace(analysis, paper["filename"]), "application/zip"
        else:
            raise HTTPException(400, "不支持这种导出格式。")
        return Response(content=content, media_type=media, headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"})

    dist = ROOT / "web" / "dist"
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "接口不存在。")
        if not (dist / "index.html").is_file():
            return JSONResponse({"message": "后端已启动。开发时请打开 http://localhost:5173；或先构建 web 前端。"})
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
