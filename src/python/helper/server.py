"""FastAPI app for the helper UI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, engine, ingest, llm, store

app = FastAPI(title="AI Chat Helper")
app.mount("/static", StaticFiles(directory=str(config.WEB_ROOT)), name="static")

# One generation at a time: a single GPU is fastest when a turn has the whole KV cache to itself.
_gpu_lock = asyncio.Lock()
_active: Dict[str, engine.Turn] = {}
_SAFE_NAME = re.compile(r"[^\w.\- ()+@,]")

# Read-only sync for outside clients (nvim): every subscriber to /api/chats/{id}/events gets an
# asyncio.Event that is set whenever that chat changes; it then re-reads the chat and sends the diff.
_watchers: Dict[str, set] = {}


def _notify(chat_id: str) -> None:
    for ev in list(_watchers.get(chat_id, ())):
        ev.set()


def _wire_message(m: Dict[str, Any]) -> Dict[str, Any]:
    out = {"id": m["id"], "role": m["role"], "content": m.get("content") or "",
           "origin": "import" if m.get("imported") else "web"}
    if m.get("reasoning"):
        out["reasoning"] = m["reasoning"]
    if m.get("attachments"):
        out["attachments"] = [a["name"] for a in m["attachments"]]
    return out


def _resume_point(chat: Dict[str, Any], after: Optional[str]) -> Tuple[int, Optional[str]]:
    """Index of the first message the client hasn't seen, plus a truncation it missed (from_id).

    `after` missing: start at the end (live only). `after` deleted since: report the truncation
    that removed it and resume after the message that preceded it.
    """
    ids = [m["id"] for m in chat["messages"]]
    if not after:
        return len(ids), None
    if after in ids:
        return ids.index(after) + 1, None
    for t in reversed(chat.get("truncations") or []):
        if after in t.get("ids", []):
            prev = t.get("prev_id")
            return (ids.index(prev) + 1 if prev in ids else 0), t["from_id"]
    return len(ids), after  # unknown id: drop it and everything after; continue live


def _chat_or_404(chat_id: str) -> Dict[str, Any]:
    try:
        return store.load_chat(chat_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "chat not found")


def _clean_name(name: str) -> str:
    name = Path(name or "file").name
    return _SAFE_NAME.sub("_", name)[:160] or "file"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(config.WEB_ROOT / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
async def status() -> Dict[str, Any]:
    info = await llm.model_info(refresh=True)
    return {
        "model": info.get("id"),
        "ready": bool(info.get("ready")),
        "max_model_len": info.get("max_model_len"),
        "vision": config.VISION_ENABLED,
        "max_images": config.MAX_IMAGES_IN_CONTEXT,
        "busy": _gpu_lock.locked(),
        "upload_max_bytes": config.UPLOAD_MAX_BYTES,
    }


# --- chats -------------------------------------------------------------------

@app.get("/api/chats")
async def chats() -> List[Dict[str, Any]]:
    return store.list_chats()


@app.post("/api/chats")
async def create_chat() -> Dict[str, Any]:
    return store.create_chat()


class ImportMessage(BaseModel):
    id: Optional[str] = None  # server id, for messages the client got from this server (sync)
    role: str  # user | assistant (aliases: me, human / agent, llm, model); others are skipped
    content: str = ""
    reasoning: Optional[str] = None


class ImportBody(BaseModel):
    messages: List[ImportMessage]
    source: Optional[str] = None  # stable id of the outside conversation; repeat imports sync into one chat
    title: Optional[str] = None  # omitted: the model writes one


_ROLES = {"user": "user", "me": "user", "human": "user",
          "assistant": "assistant", "agent": "assistant", "llm": "assistant", "model": "assistant"}


def _import_digest(messages: List[Dict[str, str]]) -> str:
    h = hashlib.sha256()
    for m in messages:
        h.update(f"{m['role']}\x00{m['content'].rstrip()}\x01".encode("utf-8"))
    return h.hexdigest()


@app.post("/api/chats/import")
async def import_chat(body: ImportBody) -> Dict[str, Any]:
    """Bring an outside conversation (nvim) in as real chat history.

    With `source`, the same conversation always lands in the same chat: send the whole
    conversation every time and only messages not imported yet are appended. If the earlier
    messages no longer match (the outside chat was cleared or edited), a fresh chat is started
    and the old one is kept as it was.
    """
    incoming, skipped = [], 0
    for m in body.messages:
        role = _ROLES.get(m.role.strip().lower())
        if not role or not (m.content or "").strip():
            skipped += 1
            continue
        incoming.append({"id": (m.id or "").strip() or None, "role": role,
                         "content": m.content, "reasoning": m.reasoning or ""})
    if sum(len(m["content"]) for m in incoming) > config.EXTRACT_MAX_CHARS:
        raise HTTPException(413, "conversation too large to import")

    def plan(chat: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Messages to append, or None if the conversation no longer matches this chat.

        A message with an id is already present when that id is in the chat (unknown ids, e.g.
        deleted in the web UI since, are skipped). Messages without an id are matched in order,
        by content, against what was imported before; past the end of that, they are new.
        """
        known = {m["id"] for m in chat["messages"]}
        sent_ids = {m["id"] for m in incoming if m["id"]}
        before = [m for m in chat["messages"] if m.get("imported") and m["id"] not in sent_ids]
        new, i = [], 0
        for m in incoming:
            if m["id"]:
                if m["id"] not in known:
                    new.append(None)  # counted as skipped
                continue
            if i < len(before):
                if _import_digest([m]) != _import_digest([before[i]]):
                    return None
                i += 1
            else:
                new.append(m)
        return new

    source = (body.source or "").strip()[:200] or None
    chat, created, new = None, False, None
    if source and (existing := store.find_chat_by_source(source)):
        old = store.load_chat(existing)
        new = plan(old)
        if new is not None:
            chat = old
        else:
            old["import"] = {**(old.get("import") or {}), "source": None, "detached_from": source}
            store.save_chat(old)
            _notify(old["id"])
    if chat is None:
        first_user = next((m["content"] for m in incoming if m["role"] == "user"), "Imported chat")
        chat = store.create_chat(" ".join(first_user.split())[:60] or "Imported chat")
        chat["import"] = {"source": source}
        created = True
        new = [m for m in incoming]  # a fresh chat takes everything, ids or not
    if chat["id"] in _active:
        raise HTTPException(409, "this chat is generating a reply; try again when it finishes")

    skipped += sum(1 for m in new if m is None)
    new = [m for m in new if m is not None]
    for m in new:
        extra = {"imported": True}
        if m["reasoning"]:
            extra["reasoning"] = m["reasoning"]
        chat["messages"].append(store.new_message(m["role"], m["content"], **extra))
    chat["import"]["at"] = time.time()

    if body.title and body.title.strip():
        chat["title"], chat["title_user"] = body.title.strip()[:120], True
    elif created and incoming and not chat.get("title_user"):
        first = next((m["content"] for m in incoming if m["role"] == "user"), "")
        last_user = next((m["content"] for m in reversed(incoming) if m["role"] == "user"), first)
        last_reply = next((m["content"] for m in reversed(incoming) if m["role"] == "assistant"), "")
        if last_reply:
            title = await engine.smart_title(first, last_user, last_reply)
            if title:
                chat["title"] = title
    store.save_chat(chat)
    _notify(chat["id"])
    return {"id": chat["id"], "chat_id": chat["id"], "url": f"/?chat={chat['id']}", "created": created,
            "added": len(new), "skipped": skipped, "title": chat["title"],
            "message_ids": [m["id"] for m in chat["messages"]]}


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str) -> Dict[str, Any]:
    chat = _chat_or_404(chat_id)
    return {
        **chat,
        "files": store.list_files(chat_id),
        "memory": store.read_memory(chat_id),
        "generating": chat_id in _active,
    }


class ChatPatch(BaseModel):
    title: Optional[str] = None


@app.patch("/api/chats/{chat_id}")
async def patch_chat(chat_id: str, body: ChatPatch) -> Dict[str, Any]:
    chat = _chat_or_404(chat_id)
    if body.title is not None:
        title = body.title.strip()[:120]
        if title:
            chat["title"], chat["title_user"] = title, True  # the model leaves it alone from now on
        else:
            chat["title_user"] = False  # cleared: let the model title it again after the next reply
    store.save_chat(chat)
    return {"ok": True}


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str) -> Dict[str, Any]:
    _chat_or_404(chat_id)
    if chat_id in _active:
        _active[chat_id].cancelled = True
    store.delete_chat(chat_id)
    _notify(chat_id)
    return {"ok": True}


@app.delete("/api/chats/{chat_id}/messages/{message_id}")
async def truncate_messages(chat_id: str, message_id: str) -> Dict[str, Any]:
    """Delete a message and everything after it (used by edit / regenerate)."""
    if chat_id in _active:
        raise HTTPException(409, "chat is generating")
    chat = _chat_or_404(chat_id)
    idx = next((i for i, m in enumerate(chat["messages"]) if m["id"] == message_id), None)
    if idx is None:
        raise HTTPException(404, "message not found")
    log = chat.setdefault("truncations", [])
    log.append({"from_id": message_id, "prev_id": chat["messages"][idx - 1]["id"] if idx else None,
                "ids": [m["id"] for m in chat["messages"][idx:]], "at": time.time()})
    del log[:-20]
    chat["messages"] = chat["messages"][:idx]
    chat["compacted_upto"] = min(chat.get("compacted_upto", 0), idx)
    store.save_chat(chat)
    _notify(chat_id)
    return {"ok": True}


# --- memory ------------------------------------------------------------------

@app.get("/api/chats/{chat_id}/memory", response_class=PlainTextResponse)
async def get_memory(chat_id: str) -> str:
    _chat_or_404(chat_id)
    return store.read_memory(chat_id)


class MemoryBody(BaseModel):
    text: str


@app.put("/api/chats/{chat_id}/memory")
async def put_memory(chat_id: str, body: MemoryBody) -> Dict[str, Any]:
    _chat_or_404(chat_id)
    store.write_memory(chat_id, body.text or store.MEMORY_TEMPLATE)
    return {"ok": True}


# --- files -------------------------------------------------------------------

async def _ingest(chat_id: str, name: str, data: bytes, mime: str) -> Dict[str, Any]:
    name = _clean_name(name)
    text, kind = await asyncio.to_thread(ingest.extract_bytes, data, name, mime)
    file_id = store.new_file_id()
    folder = store.files_dir(chat_id) / file_id
    folder.mkdir(parents=True)
    suffix = Path(name).suffix.lower()[:12]
    (folder / f"original{suffix}").write_bytes(data)
    if kind != "image":
        (folder / "text.txt").write_text(text, encoding="utf-8")
    tokens = 280 if kind == "image" else await llm.count_tokens(text)
    meta = {
        "id": file_id,
        "name": name,
        "kind": kind,
        "mime": mime or mimetypes.guess_type(name)[0] or "application/octet-stream",
        "bytes": len(data),
        "chars": len(text),
        "tokens": tokens,
        "enabled": True,
        "added": time.time(),
    }
    store.save_file_meta(chat_id, meta)
    return meta


@app.post("/api/chats/{chat_id}/files")
async def upload_files(chat_id: str, files: List[UploadFile] = File(...)) -> List[Dict[str, Any]]:
    _chat_or_404(chat_id)
    out = []
    for upload in files:
        data = await upload.read()
        if len(data) > config.UPLOAD_MAX_BYTES:
            raise HTTPException(413, f"{upload.filename} exceeds {config.UPLOAD_MAX_BYTES // (1024 * 1024)} MB")
        if ingest.kind_for(upload.filename or "", upload.content_type or "") == "image" and not config.VISION_ENABLED:
            raise HTTPException(415, "Image input is disabled (HELPER_VISION=0)")
        out.append(await _ingest(chat_id, upload.filename or "file", data, upload.content_type or ""))
    return out


class PasteBody(BaseModel):
    text: str
    name: Optional[str] = None


@app.post("/api/chats/{chat_id}/paste")
async def paste_as_file(chat_id: str, body: PasteBody) -> Dict[str, Any]:
    _chat_or_404(chat_id)
    name = body.name or f"pasted-{time.strftime('%H%M%S')}.txt"
    return await _ingest(chat_id, name, body.text.encode("utf-8"), "text/plain")


class FilePatch(BaseModel):
    enabled: Optional[bool] = None


@app.patch("/api/chats/{chat_id}/files/{file_id}")
async def patch_file(chat_id: str, file_id: str, body: FilePatch) -> Dict[str, Any]:
    _chat_or_404(chat_id)
    try:
        meta = store.get_file_meta(chat_id, file_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "file not found")
    if body.enabled is not None:
        meta["enabled"] = body.enabled
    store.save_file_meta(chat_id, meta)
    return meta


@app.delete("/api/chats/{chat_id}/files/{file_id}")
async def delete_file(chat_id: str, file_id: str) -> Dict[str, Any]:
    _chat_or_404(chat_id)
    try:
        store.delete_file(chat_id, file_id)
    except KeyError:
        raise HTTPException(404, "file not found")
    return {"ok": True}


@app.get("/api/chats/{chat_id}/files/{file_id}/raw")
async def file_raw(chat_id: str, file_id: str) -> FileResponse:
    try:
        meta = store.get_file_meta(chat_id, file_id)
        path = store.find_original(chat_id, file_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "file not found")
    if not path:
        raise HTTPException(404, "file not found")
    return FileResponse(path, media_type=meta.get("mime"), filename=meta["name"], content_disposition_type="inline")


@app.get("/api/chats/{chat_id}/files/{file_id}/text", response_class=PlainTextResponse)
async def file_text(chat_id: str, file_id: str) -> str:
    try:
        return store.read_file_text(chat_id, file_id)
    except KeyError:
        raise HTTPException(404, "file not found")


# --- turns -------------------------------------------------------------------

class TurnBody(BaseModel):
    text: str = ""
    attachments: List[str] = []
    thinking: bool = True


def _sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _close_dangling_turn(chat_id: str, text: str) -> None:
    """Keep user/assistant alternation intact (Gemma's template requires it) after errors or stops."""
    try:
        chat = store.load_chat(chat_id)
    except (KeyError, FileNotFoundError):
        return
    if chat["messages"] and chat["messages"][-1]["role"] == "user":
        chat["messages"].append(store.new_message("assistant", text, error=True))
        store.save_chat(chat)


@app.post("/api/chats/{chat_id}/turn")
async def turn(chat_id: str, body: TurnBody, request: Request) -> StreamingResponse:
    _chat_or_404(chat_id)
    if chat_id in _active:
        raise HTTPException(409, "already generating in this chat")
    if not body.text.strip() and not body.attachments:
        raise HTTPException(400, "empty message")
    worker = engine.Turn(chat_id, thinking=body.thinking)
    _active[chat_id] = worker

    async def events():
        _notify(chat_id)  # generating: true
        try:
            if _gpu_lock.locked():
                yield _sse({"type": "status", "text": "Waiting for another chat to finish…"})
            async with _gpu_lock:
                async for event in worker.run(body.text, body.attachments):
                    if await request.is_disconnected():
                        worker.cancelled = True
                    if event["type"] in {"user_saved", "done"}:
                        _notify(chat_id)
                    yield _sse(event)
        except Exception as exc:
            _close_dangling_turn(chat_id, f"⚠️ {exc or exc.__class__.__name__}")
            yield _sse({"type": "error", "text": str(exc) or exc.__class__.__name__})
        else:
            _close_dangling_turn(chat_id, "_(stopped)_")
        finally:
            _active.pop(chat_id, None)
            _notify(chat_id)  # generating: false, plus any closing message

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/chats/{chat_id}/events")
async def chat_events(chat_id: str, request: Request, after: Optional[str] = None) -> StreamingResponse:
    """Read-only live sync (SSE): finished messages, generating on/off, truncations."""
    chat = _chat_or_404(chat_id)
    start, missed = _resume_point(chat, after)
    wake = asyncio.Event()
    _watchers.setdefault(chat_id, set()).add(wake)

    async def stream():
        sent = [m["id"] for m in chat["messages"][:start]]
        generating = None
        try:
            if missed:
                yield _sse({"type": "truncated", "from_id": missed})
            wake.set()  # first pass sends the catch-up and the current generating state
            while True:
                try:
                    await asyncio.wait_for(wake.wait(), timeout=15)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        return
                    yield ": ping\n\n"
                    continue
                wake.clear()
                try:
                    current = store.load_chat(chat_id)
                except (KeyError, FileNotFoundError):
                    yield _sse({"type": "deleted"})
                    return
                msgs = current["messages"]
                ids = [m["id"] for m in msgs]
                keep = 0
                while keep < len(sent) and keep < len(ids) and sent[keep] == ids[keep]:
                    keep += 1
                if keep < len(sent):
                    yield _sse({"type": "truncated", "from_id": sent[keep]})
                    sent = sent[:keep]
                for m in msgs[keep:]:
                    yield _sse({"type": "message", "message": _wire_message(m)})
                    sent.append(m["id"])
                now = chat_id in _active
                if now != generating:
                    generating = now
                    yield _sse({"type": "generating", "value": now})
        finally:
            _watchers.get(chat_id, set()).discard(wake)
            if not _watchers.get(chat_id):
                _watchers.pop(chat_id, None)

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/chats/{chat_id}/messages")
async def chat_messages(chat_id: str, request: Request, after: Optional[str] = None):
    """Polling fallback for the same sync; ETag/If-None-Match makes an unchanged poll a 304."""
    chat = _chat_or_404(chat_id)
    generating = chat_id in _active
    etag = f'"{chat.get("updated", 0)}-{int(generating)}-{after or ""}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    if after:
        start, missed = _resume_point(chat, after)
    else:
        start, missed = 0, None  # no cursor: the whole chat
    return JSONResponse(
        {"messages": [_wire_message(m) for m in chat["messages"][start:]],
         "generating": generating, "truncated_from": missed},
        headers={"ETag": etag},
    )


@app.post("/api/chats/{chat_id}/cancel")
async def cancel(chat_id: str) -> Dict[str, Any]:
    worker = _active.get(chat_id)
    if worker:
        worker.cancelled = True
    return {"ok": bool(worker)}


@app.exception_handler(KeyError)
async def _key_error(_: Request, exc: KeyError) -> JSONResponse:
    return JSONResponse({"detail": f"not found: {exc}"}, status_code=404)


def build_uvicorn_run_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "host": os.getenv("APP_HOST", "0.0.0.0"),
        "port": int(os.getenv("APP_PORT") or os.getenv("PORT") or 8000),
        # long-lived sync streams (nvim) would otherwise hold a shutdown open indefinitely
        "timeout_graceful_shutdown": 3,
    }
    cert, key = os.getenv("SSL_CERTFILE", "").strip(), os.getenv("SSL_KEYFILE", "").strip()
    if cert and key:
        kwargs.update(ssl_certfile=cert, ssl_keyfile=key)
    return kwargs
