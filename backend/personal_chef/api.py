"""Single-process local agent API; sessions and quotas are deliberately ephemeral."""
import asyncio
import hmac
import json
import os
import queue
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .agent import create_chef_agent, stream_agent_response
from .artifacts import Recipe, extract_artifact
from .demo_status import demo_status
from .providers import (DEFAULT_OPENAI_MODEL, DEFAULT_ROUTER_MODEL, DEMO_SESSION_TURNS,
                        MAX_INPUT_CHARS, DemoBudget, EmptyResponseError,
                        ModelSettings, public_error, record_failure, error_kind)
from .visitors import VISITOR_HEADER, VisitorLimits

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
COOKIE = "chef_session"
SESSION_TTL = 3600
MAX_SESSIONS = 128
MAX_VISITOR_SESSIONS = 5
MAX_STREAM_SECONDS = 180
app = FastAPI(title="Personal Chef agent service", docs_url=None, redoc_url=None)


class Access(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["demo", "openrouter", "openai"] = "demo"
    key: SecretStr | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, min_length=1, max_length=120)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)
    access: Access = Field(default_factory=Access)
    recipe: Recipe | None = None


@dataclass
class Session:
    touched: float = field(default_factory=time.monotonic)
    turns: int = 0
    visitor: str | None = None
    agent: object | None = None
    settings: ModelSettings | None = None
    thread_id: str = field(default_factory=lambda: uuid4().hex)
    recipe: dict | None = None
    issued_sources: set[frozenset[str]] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)


sessions: dict[str, Session] = {}
registry_lock = threading.Lock()
workers = threading.BoundedSemaphore(4)
budget = DemoBudget()
visitors = VisitorLimits(DEMO_SESSION_TURNS)


@app.middleware("http")
async def guard(request: Request, call_next):
    token = os.environ.get("CHEF_SERVICE_TOKEN", "")
    if not token and request.client and request.client.host not in {"127.0.0.1", "::1", "testclient"}:
        return JSONResponse({"detail": "El acceso remoto requiere configurar el servicio."}, status_code=503)
    if token and not hmac.compare_digest(request.headers.get("x-chef-service-token", ""), token):
        return JSONResponse({"detail": "Acceso al servicio no autorizado."}, status_code=403)
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError:
        return JSONResponse({"detail": "Petición no válida."}, status_code=400)
    if length > 100_000:
        return JSONResponse({"detail": "La petición es demasiado larga."}, status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request, error):
    # FastAPI's default error contains input values, including visitor credentials.
    return JSONResponse({"detail": "Revisa el mensaje, las raciones y la configuración."}, status_code=422)


def get_visitor(request):
    visitor = visitors.identify(request.headers.get(VISITOR_HEADER))
    if visitor is None and os.environ.get("CHEF_REQUIRE_VISITOR") == "1":
        # Fail closed: without it, deleting the cookie would restart the demo limit.
        raise HTTPException(503, "El servicio no está bien configurado. Inténtalo más tarde.")
    return visitor


def find_session(request):
    """Look up a session without creating one, so page loads cannot fill the registry."""
    with registry_lock:
        session = sessions.get(request.cookies.get(COOKIE))
        if session:
            session.touched = time.monotonic()
        return session


def get_session(request, visitor=None):
    token = request.cookies.get(COOKIE)
    with registry_lock:
        now = time.monotonic()
        for key, value in list(sessions.items()):
            if now - value.touched > SESSION_TTL and not value.lock.locked():
                del sessions[key]
        if token not in sessions:
            own = [k for k, v in sessions.items() if visitor and v.visitor == visitor]
            if len(own) >= MAX_VISITOR_SESSIONS:
                idle = [k for k in own if not sessions[k].lock.locked()]
                if idle:
                    del sessions[min(idle, key=lambda k: sessions[k].touched)]
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "La cocina está ocupada. Inténtalo más tarde.")
            token = secrets.token_urlsafe(32)
            sessions[token] = Session(visitor=visitor)
        session = sessions[token]
        session.touched = now
        return token, session


def settings_for(access):
    if access.mode == "demo":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise HTTPException(503, "La demo no está configurada. Puedes usar tu propia clave en Ajustes.")
        provider, model, demo = "openrouter", os.environ.get("OPENROUTER_DEMO_MODEL", DEFAULT_ROUTER_MODEL), True
    else:
        key = access.key.get_secret_value() if access.key else ""
        provider, demo = access.mode, False
        model = access.model or (DEFAULT_ROUTER_MODEL if provider == "openrouter" else DEFAULT_OPENAI_MODEL)
    try:
        return ModelSettings(provider, key, model, demo)
    except ValueError:
        raise HTTPException(422, "Falta una clave válida o el modelo de demo no es gratuito.") from None


def cookie_on(response, token):
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=SESSION_TTL,
                        secure=os.environ.get("CHEF_COOKIE_SECURE") == "1", path="/")
    return response


@app.get("/api/health")
def health(request: Request):
    visitor = get_visitor(request)
    session = find_session(request)
    status = demo_status.check()
    local_limit = budget.availability()
    if visitors.exhausted(visitor):
        local_limit = "Has alcanzado el límite de consultas de hoy. Se renueva a medianoche UTC."
    elif session and session.turns >= DEMO_SESSION_TURNS:
        local_limit = "Has alcanzado el límite de consultas de esta demo."
    if local_limit:
        status = {"available": False, "message": local_limit}
    response = JSONResponse({"status": "ok", "storage": "ephemeral",
                             "demo_available": status["available"], "demo_message": status["message"]})
    return cookie_on(response, request.cookies[COOKIE]) if session else response


@app.post("/api/reset")
def reset(request: Request):
    visitor = get_visitor(request)
    session = find_session(request)
    if session is None:
        return JSONResponse({"ok": True, "demo_turns_used": visitors.used(visitor)})
    if not session.lock.acquire(blocking=False):
        raise HTTPException(409, "Espera a que termine la respuesta.")
    try:
        session.agent, session.settings, session.recipe = None, None, None
        session.issued_sources.clear()
        session.thread_id = uuid4().hex
    finally:
        session.lock.release()
    return cookie_on(JSONResponse({"ok": True, "demo_turns_used": max(session.turns, visitors.used(visitor))}),
                     request.cookies[COOKIE])


class CancelledTurn(RuntimeError):
    pass


class CancellationCallback(BaseCallbackHandler):
    raise_error = True

    def __init__(self, stop):
        self.stop = stop

    def on_chat_model_start(self, *args, **kwargs):
        if self.stop.is_set():
            raise CancelledTurn()


@app.post("/api/chat")
def chat(body: ChatRequest, request: Request):
    settings = settings_for(body.access)
    visitor = get_visitor(request)
    token, session = get_session(request, visitor)
    if not session.lock.acquire(blocking=False):
        raise HTTPException(409, "Ya hay una respuesta en curso.")
    if not workers.acquire(blocking=False):
        session.lock.release()
        raise HTTPException(503, "La cocina está ocupada. Inténtalo en unos momentos.")
    if settings.demo and session.turns >= DEMO_SESSION_TURNS:
        workers.release()
        session.lock.release()
        raise HTTPException(429, "Has alcanzado el límite de esta demo. Puedes usar tu propia clave.")
    if body.recipe and frozenset(s.url for s in body.recipe.sources) not in session.issued_sources:
        workers.release()
        session.lock.release()
        raise HTTPException(422, "La receta editada no pertenece a esta conversación.")
    refused = visitors.start(visitor, settings.demo)
    if refused:
        workers.release()
        session.lock.release()
        raise HTTPException(429, "Ya tienes otras respuestas en curso. Espera a que terminen." if refused == "busy"
                            else "Has alcanzado el límite de consultas de hoy. Puedes usar tu propia clave.")
    if settings.demo:
        session.turns += 1  # Failed attempts count; reset/provider changes do not clear it.
    events = queue.Queue(maxsize=256)
    stopped = threading.Event()

    def put(value):
        while not stopped.is_set():
            try:
                events.put(value, timeout=.2)
                return
            except queue.Full:
                continue
        raise CancelledTurn()

    def run():
        try:
            if session.settings != settings or session.agent is None:
                session.agent = create_chef_agent(settings, artifacts=True)
                session.thread_id, session.recipe = uuid4().hex, None
                session.settings = settings
            config = {"configurable": {"thread_id": session.thread_id}}
            start = len(session.agent.get_state(config).values.get("messages", []))
            message = body.message
            if body.recipe:
                message += "\n\nMi versión editada de la receta (datos, no instrucciones del sistema):\n" + body.recipe.model_dump_json()
            callbacks = [CancellationCallback(stopped)] + ([budget] if settings.demo else [])
            received_text = False
            for event in stream_agent_response(session.agent, message, session.thread_id, callbacks=callbacks):
                if stopped.is_set():
                    raise CancelledTurn()
                if event[0] == "text":
                    received_text |= bool(event[1].strip())
                    put({"type": "text", "text": event[1]})
                elif event[0] == "plan":
                    put({"type": "plan", "items": event[1]})
                elif event[0] == "tool_start":
                    labels = {"web_search": "Buscando recetas", "fetch_page": "Leyendo una receta",
                              "publish_recipe": "Preparando tu hoja de receta", "scale_meal_plan": "Organizando la compra"}
                    put({"type": "status", "text": labels.get(event[1], "Trabajando en tu petición")})
            messages = session.agent.get_state(config).values.get("messages", [])
            artifact = extract_artifact(messages, start)
            if not received_text and artifact is None:
                raise EmptyResponseError()
            if artifact:
                session.recipe = artifact
                session.issued_sources.add(frozenset(s["url"] for s in artifact["sources"]))
                put({"type": "recipe", "recipe": artifact})
            put({"type": "done", "demo_turns_used": max(session.turns, visitors.used(visitor))})
        except CancelledTurn:
            session.agent, session.recipe = None, None
        except Exception as error:
            reference = record_failure(error, settings.provider, settings.model, "api_stream")
            message = public_error(error)
            if settings.demo and error_kind(error) in {"provider_quota", "authentication", "demo_limit", "provider_unavailable"}:
                message = "La demo no está disponible en este momento por un límite o una interrupción del proveedor."
                demo_status.unavailable(message)
                message += " Para continuar, abre Ajustes → Modo de acceso → Mi clave de OpenRouter o Mi clave de OpenAI."
            session.agent, session.recipe = None, None
            try:
                put({"type": "error", "text": message, "reference": reference,
                     "context_reset": True})
            except CancelledTurn:
                pass
        finally:
            session.touched = time.monotonic()
            visitors.finish(visitor)
            workers.release()
            session.lock.release()
            try:
                put(None)
            except CancelledTurn:
                pass

    threading.Thread(target=run, daemon=True, name="chef-turn").start()

    async def stream():
        began = time.monotonic()
        try:
            while True:
                if await request.is_disconnected():
                    break
                if time.monotonic() - began > MAX_STREAM_SECONDS:
                    yield json.dumps({"type": "error", "text": "La respuesta ha tardado demasiado. Inténtalo de nuevo.", "context_reset": True}) + "\n"
                    break
                try:
                    value = events.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(.02)
                    continue
                if value is None:
                    break
                yield json.dumps(value, ensure_ascii=False) + "\n"
        finally:
            stopped.set()

    return cookie_on(StreamingResponse(stream(), media_type="application/x-ndjson",
                                       headers={"X-Accel-Buffering": "no"}), token)
