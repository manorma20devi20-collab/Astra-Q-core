import os
import re
import json
import hmac
import uuid
import time
import ast
import hashlib
import logging
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import aiosqlite
import httpx

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    Request,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel, Field


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

APP_NAME = "ASTRA Q-CORE"

DATABASE_PATH = os.getenv("DATABASE_PATH", "/app/astra.db")

SECRET_KEY = os.getenv("SECRET_KEY", "")

if not SECRET_KEY:
    SECRET_KEY = "CHANGE_THIS_SECRET_BEFORE_DEPLOYMENT_" + str(uuid.uuid4())

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")

CASHFREE_MERCHANT_ID = os.getenv("CASHFREE_MERCHANT_ID", "")
CASHFREE_MERCHANT_SECRET = os.getenv("CASHFREE_MERCHANT_SECRET", "")

CASHFREE_ENV = os.getenv("CASHFREE_ENV", "sandbox").lower()

if CASHFREE_ENV == "production":
    CASHFREE_BASE = "https://api.cashfree.com/pg"
else:
    CASHFREE_BASE = "https://sandbox.cashfree.com/pg"

CASHFREE_API_VERSION = "2023-08-01"

PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() == "true"

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("astra")

PLANS = {
    "pro": {
        "name": "Pro Core",
        "price": 499,
        "daily_limit": 50,
    },
    "ultra": {
        "name": "Ultra JARVIS",
        "price": 1499,
        "daily_limit": 200,
    },
    "titan": {
        "name": "Titan Business",
        "price": 3999,
        "daily_limit": 1000,
    },
}


# ============================================================
# DATABASE
# ============================================================

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    tier TEXT NOT NULL DEFAULT 'free',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    usage_date TEXT NOT NULL,
    amount INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS payments (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    plan TEXT NOT NULL,
    amount INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'CREATED',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    task TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    result TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_user_date
ON usage(user_id, usage_date);

CREATE INDEX IF NOT EXISTS idx_jobs_status
ON jobs(status);
"""


async def get_db():
    db = await aiosqlite.connect(DATABASE_PATH)
    db.row_factory = aiosqlite.Row
    return db


async def init_database():
    folder = os.path.dirname(DATABASE_PATH)

    if folder:
        os.makedirs(folder, exist_ok=True)

    db = await get_db()

    try:
        await db.executescript(DB_SCHEMA)
        await db.commit()
    finally:
        await db.close()


async def ensure_user(user_id: str):
    db = await get_db()

    try:
        await db.execute(
            """
            INSERT OR IGNORE INTO users(id, tier, created_at)
            VALUES (?, 'free', ?)
            """,
            (user_id, datetime.now(timezone.utc).isoformat()),
        )
        await db.commit()
    finally:
        await db.close()


async def get_user(user_id: str):
    db = await get_db()

    try:
        cursor = await db.execute(
            "SELECT * FROM users WHERE id = ?",
            (user_id,),
        )
        return await cursor.fetchone()
    finally:
        await db.close()


async def get_user_tier(user_id: str):
    user = await get_user(user_id)

    if not user:
        await ensure_user(user_id)
        return "free"

    return user["tier"]


async def set_user_tier(user_id: str, tier: str):
    if tier not in ("free", "pro", "ultra", "titan"):
        raise ValueError("Invalid tier")

    db = await get_db()

    try:
        await db.execute(
            "UPDATE users SET tier = ? WHERE id = ?",
            (tier, user_id),
        )
        await db.commit()
    finally:
        await db.close()


async def check_heavy_usage(user_id: str, tier: str):
    if tier == "free":
        return False

    plan = PLANS.get(tier)

    if not plan:
        return False

    today = datetime.now(timezone.utc).date().isoformat()

    db = await get_db()

    try:
        cursor = await db.execute(
            """
            SELECT COALESCE(SUM(amount), 0) AS total
            FROM usage
            WHERE user_id = ?
            AND usage_date = ?
            """,
            (user_id, today),
        )

        row = await cursor.fetchone()
        total = row["total"] if row else 0

        if total >= plan["daily_limit"]:
            return False

        await db.execute(
            """
            INSERT INTO usage(user_id, category, usage_date, amount)
            VALUES (?, 'heavy', ?, 1)
            """,
            (user_id, today),
        )

        await db.commit()
        return True

    finally:
        await db.close()


# ============================================================
# API CLIENTS
# ============================================================

async def groq_chat(messages, model="llama-3.3-70b-versatile"):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured")

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.6,
            },
        )

        response.raise_for_status()
        data = response.json()

        return data["choices"][0]["message"]["content"]


async def gemini_text(prompt):
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-2.0-flash:generateContent"
    )

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            url,
            params={"key": GOOGLE_API_KEY},
            json={
                "contents": [
                    {
                        "parts": [
                            {"text": prompt}
                        ]
                    }
                ]
            },
        )

        response.raise_for_status()
        data = response.json()

        return (
            data["candidates"][0]["content"]["parts"][0]["text"]
        )


async def nvidia_chat(prompt):
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is not configured")

    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "meta/llama-3.1-70b-instruct",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.4,
                "max_tokens": 2048,
            },
        )

        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


async def elevenlabs_audio(text):
    if not ELEVENLABS_API_KEY:
        raise RuntimeError("ELEVENLABS_API_KEY is not configured")

    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "")

    if not voice_id:
        raise RuntimeError("ELEVENLABS_VOICE_ID is not configured")

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            json={
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                },
            },
        )

        response.raise_for_status()
        return response.content


# ============================================================
# AI AGENTS
# ============================================================

AGENT_PROMPTS = {
    "researcher": (
        "You are ASTRA Researcher. Analyze the user's task carefully. "
        "Separate confirmed facts from assumptions. Do not invent sources."
    ),
    "coder": (
        "You are ASTRA Coder. Write readable, maintainable code. "
        "Explain important limitations and security considerations."
    ),
    "marketer": (
        "You are ASTRA Strategy Agent. Help with ethical marketing, "
        "clear communication, and practical business planning."
    ),
}


async def run_agent(agent_name: str, task: str):
    prompt = AGENT_PROMPTS.get(agent_name)

    if not prompt:
        raise ValueError("Unknown agent")

    return await groq_chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": task},
        ]
    )


async def run_multi_agent(task: str):
    names = ["researcher", "coder", "marketer"]

    results = await asyncio.gather(
        *(run_agent(name, task) for name in names),
        return_exceptions=True,
    )

    output = {}

    for name, result in zip(names, results):
        if isinstance(result, Exception):
            output[name] = f"Agent unavailable: {str(result)}"
        else:
            output[name] = result

    return output


# ============================================================
# CODE VALIDATION
# ============================================================

def validate_python_syntax(source: str):
    """
    Syntax validation only.

    This does NOT execute untrusted code and is NOT a secure
    runtime sandbox. Running arbitrary user-generated code inside
    the web application process is unsafe.
    """

    if len(source) > 100_000:
        return {
            "valid": False,
            "message": "Code is too large to validate.",
        }

    try:
        ast.parse(source)

        return {
            "valid": True,
            "message": "Python syntax validation successful.",
        }

    except SyntaxError as exc:
        return {
            "valid": False,
            "message": (
                f"Syntax error at line {exc.lineno}: {exc.msg}"
            ),
        }


# ============================================================
# BACKGROUND JOB QUEUE
# ============================================================

async def create_job(user_id: str, task: str):
    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    db = await get_db()

    try:
        await db.execute(
            """
            INSERT INTO jobs(
                id, user_id, task, status, created_at, updated_at
            )
            VALUES (?, ?, ?, 'queued', ?, ?)
            """,
            (job_id, user_id, task, now, now),
        )

        await db.commit()
    finally:
        await db.close()

    return job_id


async def process_one_job():
    db = await get_db()

    try:
        await db.execute("BEGIN IMMEDIATE")

        cursor = await db.execute(
            """
            SELECT *
            FROM jobs
            WHERE status = 'queued'
            ORDER BY created_at ASC
            LIMIT 1
            """
        )

        job = await cursor.fetchone()

        if not job:
            await db.commit()
            return False

        await db.execute(
            """
            UPDATE jobs
            SET status = 'running', updated_at = ?
            WHERE id = ?
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                job["id"],
            ),
        )

        await db.commit()

    except Exception:
        await db.rollback()
        raise

    finally:
        await db.close()

    try:
        result = await groq_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are ASTRA Cloud Worker. "
                        "Complete the requested task and return "
                        "a clear result."
                    ),
                },
                {
                    "role": "user",
                    "content": job["task"],
                },
            ]
        )

        status = "completed"

    except Exception as exc:
        result = str(exc)
        status = "failed"

    db = await get_db()

    try:
        await db.execute(
            """
            UPDATE jobs
            SET status = ?, result = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                status,
                result,
                datetime.now(timezone.utc).isoformat(),
                job["id"],
            ),
        )

        await db.commit()

    finally:
        await db.close()

    return True


async def background_worker():
    while True:
        try:
            worked = await process_one_job()

            if not worked:
                await asyncio.sleep(3)

        except asyncio.CancelledError:
            raise

        except Exception:
            logger.exception("Background worker error")
            await asyncio.sleep(5)


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

worker_task = None


@asynccontextmanager
async def lifespan(application: FastAPI):
    global worker_task

    await init_database()

    worker_task = asyncio.create_task(background_worker())

    logger.info("ASTRA Q-CORE started")

    try:
        yield

    finally:
        if worker_task:
            worker_task.cancel()

            try:
                await worker_task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title=APP_NAME,
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    session_cookie="astra_session",
    same_site="lax",
    https_only=COOKIE_SECURE,
    max_age=60 * 60 * 24 * 30,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)


class JobRequest(BaseModel):
    task: str = Field(min_length=1, max_length=10000)


class CodeCheckRequest(BaseModel):
    code: str = Field(min_length=1, max_length=100000)


class PaymentRequest(BaseModel):
    plan: str
    phone: str = Field(min_length=10, max_length=15)


# ============================================================
# SESSION HELPERS
# ============================================================

async def current_user(request: Request):
    user_id = request.session.get("user_id")

    if not user_id:
        user_id = str(uuid.uuid4())
        request.session["user_id"] = user_id

    await ensure_user(user_id)

    return user_id


def valid_indian_phone(phone: str):
    return bool(re.fullmatch(r"[6-9][0-9]{9}", phone))


# ============================================================
# SECURITY / HEALTH
# ============================================================

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "application": APP_NAME,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/status")
async def api_status(request: Request):
    user_id = await current_user(request)
    tier = await get_user_tier(user_id)

    return {
        "status": "online",
        "tier": tier,
        "services": {
            "groq": bool(GROQ_API_KEY),
            "gemini": bool(GOOGLE_API_KEY),
            "nvidia": bool(NVIDIA_API_KEY),
            "elevenlabs": bool(ELEVENLABS_API_KEY),
            "cashfree": bool(
                CASHFREE_MERCHANT_ID and CASHFREE_MERCHANT_SECRET
            ),
        },
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled application exception")

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": "The server encountered an unexpected error.",
        },
    )


# ============================================================
# CHAT
# ============================================================

@app.post("/api/chat")
async def chat(request: Request, payload: ChatRequest):
    user_id = await current_user(request)
    message = payload.message.strip()

    if not message:
        raise HTTPException(400, "Message cannot be empty")

    try:
        answer = await groq_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are ASTRA Q-CORE, a helpful AI assistant. "
                        "Be accurate, concise, and transparent. "
                        "Never claim to have performed an action "
                        "that you did not perform."
                    ),
                },
                {
                    "role": "user",
                    "content": message,
                },
            ]
        )

        return {
            "success": True,
            "answer": answer,
            "model": "Groq",
        }

    except Exception as exc:
        logger.exception("Chat request failed")

        raise HTTPException(
            status_code=503,
            detail="AI service is temporarily unavailable.",
        ) from exc


# ============================================================
# HEAVY AGENT ROUTER
# ============================================================

@app.post("/api/agents")
async def agents(request: Request, payload: ChatRequest):
    user_id = await current_user(request)
    tier = await get_user_tier(user_id)

    if tier == "free":
        raise HTTPException(
            status_code=403,
            detail="Upgrade required for multi-agent mode.",
        )

    allowed = await check_heavy_usage(user_id, tier)

    if not allowed:
        answer = await groq_chat(
            [{"role": "user", "content": payload.message}]
        )

        return {
            "success": True,
            "fallback": True,
            "answer": answer,
        }

    try:
        result = await run_multi_agent(payload.message)

        return {
            "success": True,
            "agents": result,
        }

    except Exception:
        logger.exception("Multi-agent request failed")

        raise HTTPException(
            status_code=503,
            detail="Agent service is temporarily unavailable.",
        )


# ============================================================
# CODE VALIDATION
# ============================================================

@app.post("/api/code/validate")
async def code_validate(
    request: Request,
    payload: CodeCheckRequest,
):
    user_id = await current_user(request)
    tier = await get_user_tier(user_id)

    if tier == "free":
        raise HTTPException(
            status_code=403,
            detail="Upgrade required for code tools.",
        )

    allowed = await check_heavy_usage(user_id, tier)

    if not allowed:
        return {
            "success": False,
            "fallback": True,
            "message": "Heavy usage allowance reached.",
        }

    return {
        "success": True,
        **validate_python_syntax(payload.code),
    }


# ============================================================
# BACKGROUND JOBS
# ============================================================

@app.post("/api/jobs")
async def submit_job(request: Request, payload: JobRequest):
    user_id = await current_user(request)
    tier = await get_user_tier(user_id)

    if tier not in ("ultra", "titan"):
        raise HTTPException(
            status_code=403,
            detail="Cloud background worker requires Ultra or Titan.",
        )

    job_id = await create_job(user_id, payload.task)

    return {
        "success": True,
        "job_id": job_id,
        "status": "queued",
    }


@app.get("/api/jobs/{job_id}")
async def job_status(request: Request, job_id: str):
    user_id = await current_user(request)

    db = await get_db()

    try:
        cursor = await db.execute(
            """
            SELECT id, status, result, created_at, updated_at
            FROM jobs
            WHERE id = ? AND user_id = ?
            """,
            (job_id, user_id),
        )

        job = await cursor.fetchone()

        if not job:
            raise HTTPException(404, "Job not found")

        return dict(job)

    finally:
        await db.close()


# ============================================================
# VOICE
# ============================================================

@app.post("/api/voice")
async def voice(request: Request, payload: ChatRequest):
    user_id = await current_user(request)
    tier = await get_user_tier(user_id)

    if tier == "free":
        raise HTTPException(
            status_code=403,
            detail="Voice requires Pro Core or higher.",
        )

    allowed = await check_heavy_usage(user_id, tier)

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Voice usage is temporarily unavailable.",
        )

    try:
        audio = await elevenlabs_audio(payload.message)

        from fastapi.responses import Response

        return Response(
            content=audio,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "inline; filename=astra.mp3"
            },
        )

    except Exception as exc:
        logger.exception("Voice generation failed")

        raise HTTPException(
            status_code=503,
            detail="Voice service is temporarily unavailable.",
        ) from exc


# ============================================================
# CASHFREE PAYMENT
# ============================================================

async def cashfree_request(method: str, path: str, body=None):
    if not CASHFREE_MERCHANT_ID or not CASHFREE_MERCHANT_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Payment service is not configured.",
        )

    headers = {
        "x-client-id": CASHFREE_MERCHANT_ID,
        "x-client-secret": CASHFREE_MERCHANT_SECRET,
        "x-api-version": CASHFREE_API_VERSION,
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.request(
            method,
            f"{CASHFREE_BASE}{path}",
            headers=headers,
            json=body,
        )

        response.raise_for_status()

        if response.content:
            return response.json()

        return {}


@app.post("/api/payment/create")
async def create_payment(
    request: Request,
    payload: PaymentRequest,
):
    user_id = await current_user(request)

    if payload.plan not in PLANS:
        raise HTTPException(400, "Invalid plan")

    if not valid_indian_phone(payload.phone):
        raise HTTPException(
            400,
            "Enter a valid 10-digit Indian mobile number.",
        )

    if not PUBLIC_BASE_URL.startswith("https://"):
        raise HTTPException(
            503,
            "PUBLIC_BASE_URL must be configured with HTTPS.",
        )

    plan = PLANS[payload.plan]

    order_id = "ASTRA_" + uuid.uuid4().hex[:24]

    body = {
        "order_id": order_id,
        "order_amount": float(plan["price"]),
        "order_currency": "INR",
        "customer_details": {
            "customer_id": user_id,
            "customer_phone": payload.phone,
        },
        "order_meta": {
            "return_url": (
                f"{PUBLIC_BASE_URL}/?payment_order={order_id}"
            ),
            "notify_url": f"{PUBLIC_BASE_URL}/api/payment/webhook",
        },
        "order_note": f"ASTRA {plan['name']} subscription",
    }

    try:
        result = await cashfree_request(
            "POST",
            "/orders",
            body,
        )

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Cashfree rejected order: %s",
            exc.response.text[:1000],
        )

        raise HTTPException(
            status_code=502,
            detail="Payment provider could not create the order.",
        ) from exc

    except Exception as exc:
        logger.exception("Cashfree order creation failed")

        raise HTTPException(
            status_code=502,
            detail="Payment service is temporarily unavailable.",
        ) from exc

    db = await get_db()

    try:
        await db.execute(
            """
            INSERT INTO payments(
                order_id, user_id, plan, amount, status, created_at
            )
            VALUES (?, ?, ?, ?, 'CREATED', ?)
            """,
            (
                order_id,
                user_id,
                payload.plan,
                plan["price"],
                datetime.now(timezone.utc).isoformat(),
            ),
        )

        await db.commit()

    finally:
        await db.close()

    return {
        "success": True,
        "order_id": order_id,
        "payment_session_id": result.get("payment_session_id"),
        "checkout_url": result.get("payment_link"),
        "environment": CASHFREE_ENV,
    }


def verify_cashfree_signature(timestamp: str, raw_body: bytes, signature: str):
    if not CASHFREE_MERCHANT_SECRET:
        return False

    signed_payload = timestamp.encode("utf-8") + raw_body

    digest = hmac.new(
        CASHFREE_MERCHANT_SECRET.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).digest()

    import base64

    expected = base64.b64encode(digest).decode("utf-8")

    return hmac.compare_digest(expected, signature)


@app.post("/api/payment/webhook")
async def payment_webhook(request: Request):
    raw_body = await request.body()

    timestamp = request.headers.get("x-webhook-timestamp", "")
    signature = request.headers.get("x-webhook-signature", "")

    if not timestamp or not signature:
        raise HTTPException(400, "Missing webhook signature")

    if not verify_cashfree_signature(
        timestamp,
        raw_body,
        signature,
    ):
        raise HTTPException(401, "Invalid webhook signature")

    try:
        event = json.loads(raw_body)
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid webhook JSON")

    order_data = event.get("data", {}).get("order", {})
    payment_data = event.get("data", {}).get("payment", {})

    order_id = order_data.get("order_id")
    payment_status = payment_data.get("payment_status")

    if not order_id:
        raise HTTPException(400, "Missing order ID")

    if payment_status != "SUCCESS":
        return {"received": True, "activated": False}

    db = await get_db()

    try:
        await db.execute("BEGIN IMMEDIATE")

        cursor = await db.execute(
            """
            SELECT user_id, plan, amount, status
            FROM payments
            WHERE order_id = ?
            """,
            (order_id,),
        )

        payment = await cursor.fetchone()

        if not payment:
            await db.rollback()
            raise HTTPException(404, "Payment order not found")

        if payment["status"] == "PAID":
            await db.commit()
            return {
                "received": True,
                "activated": True,
                "duplicate": True,
            }

        paid_amount = order_data.get("order_amount")

        try:
            paid_amount = float(paid_amount)
        except (TypeError, ValueError):
            await db.rollback()
            raise HTTPException(400, "Invalid payment amount")

        if paid_amount != float(payment["amount"]):
            await db.rollback()
            raise HTTPException(400, "Payment amount mismatch")

        await db.execute(
            """
            UPDATE payments
            SET status = 'PAID'
            WHERE order_id = ?
            """,
            (order_id,),
        )

        await db.execute(
            """
            UPDATE users
            SET tier = ?
            WHERE id = ?
            """,
            (payment["plan"], payment["user_id"]),
        )

        await db.commit()

        return {
            "received": True,
            "activated": True,
        }

    finally:
        await db.close()


@app.get("/api/payment/verify/{order_id}")
async def verify_payment(request: Request, order_id: str):
    user_id = await current_user(request)

    db = await get_db()

    try:
        cursor = await db.execute(
            """
            SELECT order_id, plan, amount, status
            FROM payments
            WHERE order_id = ? AND user_id = ?
            """,
            (order_id, user_id),
        )

        payment = await cursor.fetchone()

        if not payment:
            raise HTTPException(404, "Order not found")

        return dict(payment)

    finally:
        await db.close()


# ============================================================
# WEBSOCKET
# ============================================================

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            message = await websocket.receive_text()

            if len(message) > 12000:
                await websocket.send_json({
                    "type": "error",
                    "message": "Message too long.",
                })
                continue

            await websocket.send_json({
                "type": "status",
                "message": "ASTRA connection active.",
            })

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")

    except Exception:
        logger.exception("WebSocket error")

        try:
            await websocket.close(code=1011)
        except Exception:
            pass


# ============================================================
# FRONTEND
# ============================================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#070914">

<title>ASTRA Q-CORE</title>

<script src="https://cdn.tailwindcss.com"></script>

<style>
:root {
    --bg: #070914;
    --panel: rgba(14, 21, 43, .76);
    --cyan: #36eaff;
    --blue: #537bff;
    --purple: #a65cff;
    --muted: #8192b7;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    color: #eaf6ff;
    background:
        radial-gradient(ellipse at 50% 20%, #12234b 0%, transparent 42%),
        radial-gradient(ellipse at 90% 90%, #21113f 0%, transparent 35%),
        var(--bg);
    min-height: 100vh;
    font-family: Inter, system-ui, sans-serif;
    overflow-x: hidden;
}

button, input, textarea {
    font: inherit;
}

.glass {
    background: var(--panel);
    border: 1px solid rgba(80, 183, 255, .18);
    backdrop-filter: blur(20px);
    box-shadow: 0 0 35px rgba(29, 129, 255, .07);
}

.neon {
    color: var(--cyan);
    text-shadow: 0 0 14px rgba(54, 234, 255, .65);
}

.topbar {
    height: 68px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 18px;
    border-bottom: 1px solid rgba(80, 183, 255, .15);
}

.brand {
    font-weight: 900;
    letter-spacing: 3px;
    font-size: 18px;
}

.action {
    border: 1px solid rgba(54,234,255,.3);
    border-radius: 12px;
    padding: 10px 15px;
    background: rgba(30, 80, 130, .2);
    color: #eafaff;
    cursor: pointer;
}

.action:hover {
    border-color: var(--cyan);
    box-shadow: 0 0 18px rgba(54,234,255,.2);
}

.upgrade {
    background: linear-gradient(100deg, #5c36d7, #087eaa);
    border: 0;
}

.layout {
    max-width: 1200px;
    margin: auto;
    padding: 28px 18px 150px;
}

.hero {
    text-align: center;
    padding: 35px 0 20px;
}

.hero h1 {
    font-size: clamp(30px, 6vw, 58px);
    font-weight: 900;
    letter-spacing: 5px;
    margin: 0;
}

.hero p {
    color: var(--muted);
    letter-spacing: 3px;
    font-size: 11px;
}

.core-wrap {
    width: 190px;
    height: 190px;
    margin: 30px auto;
    display: grid;
    place-items: center;
    position: relative;
}

.core {
    width: 100px;
    height: 100px;
    border-radius: 50%;
    background: radial-gradient(circle, #eaffff 0%, #43dfff 15%, #1362d5 50%, #17114b 75%);
    box-shadow:
        0 0 25px #32dfff,
        0 0 60px rgba(32, 114, 255, .75),
        inset 0 0 20px white;
    animation: pulse 2.5s infinite ease-in-out;
}

.ring {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 1px solid rgba(54,234,255,.55);
    animation: rotate 12s linear infinite;
}

.ring:before {
    content: "";
    position: absolute;
    top: 12px;
    left: 28px;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--cyan);
    box-shadow: 0 0 15px var(--cyan);
}

.ring.two {
    inset: 18px;
    border-color: rgba(166,92,255,.65);
    animation-direction: reverse;
    animation-duration: 8s;
}

@keyframes pulse {
    50% { transform: scale(1.12); }
}

@keyframes rotate {
    to { transform: rotate(360deg); }
}

.cards {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 25px 0;
}

.quick {
    text-align: left;
    min-height: 125px;
    padding: 20px;
    border-radius: 16px;
    cursor: pointer;
    color: #eaf6ff;
    transition: .2s;
}

.quick:hover {
    transform: translateY(-3px);
    border-color: var(--cyan);
}

.quick strong {
    display: block;
    margin-bottom: 10px;
    color: var(--cyan);
}

.quick small {
    color: var(--muted);
    line-height: 1.6;
}

.chat {
    margin-top: 25px;
    padding: 20px;
    border-radius: 18px;
    min-height: 180px;
}

.messages {
    display: flex;
    flex-direction: column;
    gap: 12px;
    max-height: 420px;
    overflow-y: auto;
    padding: 5px;
}

.message {
    padding: 13px 15px;
    border-radius: 12px;
    max-width: 90%;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    line-height: 1.6;
}

.user {
    align-self: flex-end;
    background: rgba(40, 104, 220, .28);
    border: 1px solid rgba(80, 150, 255, .25);
}

.bot {
    align-self: flex-start;
    background: rgba(26, 51, 85, .55);
    border: 1px solid rgba(54,234,255,.13);
}

.composer {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    padding: 15px;
    background: rgba(5, 8, 20, .94);
    border-top: 1px solid rgba(54,234,255,.2);
    backdrop-filter: blur(18px);
    z-index: 10;
}

.composer-inner {
    max-width: 1000px;
    margin: auto;
    display: flex;
    gap: 10px;
}

.composer input {
    flex: 1;
    min-width: 0;
    background: #10182b;
    border: 1px solid rgba(54,234,255,.24);
    color: white;
    padding: 15px;
    border-radius: 14px;
    outline: none;
}

.composer input:focus {
    border-color: var(--cyan);
}

.orb {
    border-radius: 50%;
    width: 53px;
    min-width: 53px;
    height: 53px;
    border: 1px solid var(--cyan);
    background: radial-gradient(circle, #36eaff, #1643aa 65%, #080b20);
    color: white;
    box-shadow: 0 0 20px rgba(54,234,255,.45);
    cursor: pointer;
}

.status {
    color: #7e91b8;
    font-size: 11px;
    letter-spacing: 2px;
    text-align: center;
    margin-top: 10px;
}

.modal {
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,.78);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 30;
    padding: 15px;
}

.modal-box {
    max-width: 550px;
    width: 100%;
    padding: 24px;
    border-radius: 18px;
    max-height: 90vh;
    overflow-y: auto;
}

.plan {
    padding: 15px;
    border: 1px solid rgba(54,234,255,.2);
    border-radius: 12px;
    margin: 12px 0;
}

.plan h3 {
    color: var(--cyan);
    margin: 0 0 7px;
}

.plan p {
    color: var(--muted);
    font-size: 13px;
}

.modal input {
    width: 100%;
    padding: 13px;
    margin: 10px 0;
    background: #10182b;
    border: 1px solid rgba(54,234,255,.25);
    border-radius: 10px;
    color: white;
}

.dashboard {
    display: none;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 20px 0;
}

.telemetry {
    padding: 15px;
    border-radius: 13px;
    text-align: center;
}

.telemetry strong {
    display: block;
    font-size: 24px;
    color: var(--cyan);
}

@media(max-width: 700px) {
    .cards {
        grid-template-columns: 1fr;
    }

    .dashboard {
        grid-template-columns: 1fr;
    }

    .topbar {
        padding: 0 10px;
    }

    .brand {
        font-size: 13px;
        letter-spacing: 1px;
    }
}
</style>
</head>

<body>

<header class="topbar">
    <div class="flex gap-2 items-center">
        <button class="action" onclick="toggleHistory()">☰</button>
        <button class="action upgrade" onclick="openUpgrade()">
            ⚡ Upgrade Plan
        </button>
    </div>

    <div class="brand neon">ASTRA Q-CORE</div>

    <button class="action" onclick="toggleDashboard()">
        JARVIS MODE
    </button>
</header>

<main class="layout">

    <section class="hero">
        <h1 class="neon">ASTRA</h1>
        <p>EXA-SCALE AI // PROTOCOL 9.4</p>

        <div class="core-wrap">
            <div class="ring"></div>
            <div class="ring two"></div>
            <div class="core"></div>
        </div>

        <div class="status" id="mainStatus">
            NEURAL CORE ONLINE · WAITING FOR COMMAND
        </div>
    </section>

    <section class="dashboard" id="dashboard">
        <div class="glass telemetry">
            <span>AI LOAD</span>
            <strong id="load">--</strong>
            <small>SERVER STATUS</small>
        </div>

        <div class="glass telemetry">
            <span>NEURAL CORE</span>
            <strong>ONLINE</strong>
            <small>GROQ CONNECTION</small>
        </div>

        <div class="glass telemetry">
            <span>EXECUTION</span>
            <strong id="execution">READY</strong>
            <small>SERVER WORKER</small>
        </div>
    </section>

    <section class="cards">
        <button class="glass quick"
            onclick="quickPrompt('Initialize quantum predictive analysis')">
            <strong>01 / QUANTUM ANALYSIS</strong>
            <small>Initialize quantum predictive analysis.</small>
        </button>

        <button class="glass quick"
            onclick="quickPrompt('Map deep neural architecture blueprint')">
            <strong>02 / NEURAL BLUEPRINT</strong>
            <small>Map deep neural architecture blueprint.</small>
        </button>

        <button class="glass quick"
            onclick="quickPrompt('Run autonomous exascale simulations')">
            <strong>03 / EXASCALE SIMULATION</strong>
            <small>Plan an autonomous simulation workflow.</small>
        </button>
    </section>

    <section class="glass chat">
        <div class="flex justify-between items-center mb-4">
            <strong class="neon">ASTRA CONVERSATION</strong>
            <span id="tierLabel" class="text-xs text-slate-400">
                FREE TIER
            </span>
        </div>

        <div class="messages" id="messages">
            <div class="message bot">
                ASTRA Q-CORE initialized.

                Hello. Send a command to begin.
            </div>
        </div>

        <div class="status" id="chatStatus">SYSTEM READY</div>
    </section>

    <section id="historyPanel" class="glass chat" style="display:none">
        <strong class="neon">SESSION HISTORY</strong>
        <p class="text-sm text-slate-400 mt-3">
            This interface does not store conversation history
            between browser sessions.
        </p>
    </section>

</main>

<footer class="composer">
    <div class="composer-inner">
        <input
            id="prompt"
            type="text"
            maxlength="12000"
            placeholder="Ask ASTRA anything..."
            autocomplete="off"
        >

        <button class="orb" onclick="sendMessage()" title="Send">
            ✦
        </button>
    </div>
    <div class="status">JARVIS COMMAND INTERFACE</div>
</footer>


<div class="modal" id="upgradeModal">
    <div class="glass modal-box">
        <div class="flex justify-between items-center">
            <h2 class="text-xl font-bold neon">UPGRADE ASTRA</h2>
            <button class="action" onclick="closeUpgrade()">✕</button>
        </div>

        <div class="plan">
            <h3>Pro Core · ₹499/month</h3>
            <p>Desktop bridge integration, code tools and voice features.</p>
            <button class="action w-full" onclick="selectPlan('pro')">
                Choose Pro Core
            </button>
        </div>

        <div class="plan">
            <h3>Ultra JARVIS · ₹1,499/month</h3>
            <p>Cloud jobs and multi-agent features.</p>
            <button class="action w-full" onclick="selectPlan('ultra')">
                Choose Ultra JARVIS
            </button>
        </div>

        <div class="plan">
            <h3>Titan Business · ₹3,999/month</h3>
            <p>Business workspace and advanced agent allowance.</p>
            <button class="action w-full" onclick="selectPlan('titan')">
                Choose Titan Business
            </button>
        </div>

        <div id="paymentForm" style="display:none">
            <h3 class="neon mt-5">Payment details</h3>

            <input
                id="phone"
                type="tel"
                inputmode="numeric"
                maxlength="10"
                placeholder="10-digit Indian mobile number"
            >

            <button class="action upgrade w-full" onclick="createPayment()">
                Continue to Cashfree
            </button>
        </div>

        <p id="paymentMessage" class="text-sm text-slate-400 mt-3"></p>
    </div>
</div>


<script>
let selectedPlan = null;
let tier = "free";

const messages = document.getElementById("messages");
const promptInput = document.getElementById("prompt");

function addMessage(text, type) {
    const element = document.createElement("div");

    element.className = "message " + type;
    element.textContent = text;

    messages.appendChild(element);
    messages.scrollTop = messages.scrollHeight;
}

async function api(url, body) {
    const response = await fetch(url, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        credentials: "same-origin",
        body: JSON.stringify(body)
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(data.detail || "Request failed");
    }

    return data;
}

async function refreshStatus() {
    try {
        const response = await fetch("/api/status", {
            credentials: "same-origin"
        });

        if (!response.ok) return;

        const data = await response.json();

        tier = data.tier || "free";

        document.getElementById("tierLabel").textContent =
            tier.toUpperCase() + " TIER";

    } catch (error) {
        console.error(error);
    }
}

async function sendMessage() {
    const message = promptInput.value.trim();

    if (!message) return;

    promptInput.value = "";

    addMessage(message, "user");

    document.getElementById("chatStatus").textContent =
        "ASTRA IS THINKING...";

    try {
        const data = await api("/api/chat", {
            message: message
        });

        addMessage(data.answer, "bot");

        document.getElementById("chatStatus").textContent =
            "RESPONSE RECEIVED";

    } catch (error) {
        addMessage(
            "ASTRA: " + error.message,
            "bot"
        );

        document.getElementById("chatStatus").textContent =
            "SERVICE UNAVAILABLE";
    }
}

function quickPrompt(text) {
    promptInput.value = text;
    sendMessage();
}

promptInput.addEventListener("keydown", function(event) {
    if (event.key === "Enter") {
        sendMessage();
    }
});

function toggleHistory() {
    const panel = document.getElementById("historyPanel");

    panel.style.display =
        panel.style.display === "none" ? "block" : "none";
}

function toggleDashboard() {
    const panel = document.getElementById("dashboard");

    panel.style.display =
        panel.style.display === "none" ? "grid" : "none";

    document.getElementById("mainStatus").textContent =
        panel.style.display === "grid"
            ? "JARVIS DASHBOARD ACTIVE"
            : "NEURAL CORE ONLINE";
}

function openUpgrade() {
    document.getElementById("upgradeModal").style.display = "flex";
}

function closeUpgrade() {
    document.getElementById("upgradeModal").style.display = "none";
}

function selectPlan(plan) {
    selectedPlan = plan;

    document.getElementById("paymentForm").style.display = "block";

    document.getElementById("paymentMessage").textContent =
        "Selected plan: " + plan.toUpperCase();
}

async function createPayment() {
    const phone = document.getElementById("phone").value.trim();

    if (!/^[6-9][0-9]{9}$/.test(phone)) {
        document.getElementById("paymentMessage").textContent =
            "Enter a valid 10-digit Indian mobile number.";
        return;
    }

    if (!selectedPlan) return;

    const button = document.querySelector(
        "#paymentForm button"
    );

    button.disabled = true;
    button.textContent = "Connecting...";

    try {
        const data = await api("/api/payment/create", {
            plan: selectedPlan,
            phone: phone
        });

        if (data.payment_session_id) {
            const script = document.createElement("script");

            script.src =
                "https://sdk.cashfree.com/js/v3/cashfree.js";

            script.onload = async function() {
                try {
                    const cashfree = await Cashfree({
                        mode: data.environment === "production"
                            ? "production"
                            : "sandbox"
                    });

                    await cashfree.checkout({
                        paymentSessionId: data.payment_session_id,
                        redirectTarget: "_self"
                    });

                } catch (error) {
                    document.getElementById("paymentMessage").textContent =
                        "Checkout could not be opened.";
                }
            };

            document.head.appendChild(script);

        } else if (data.checkout_url) {
            window.location.href = data.checkout_url;

        } else {
            throw new Error("Checkout URL was not returned.");
        }

    } catch (error) {
        document.getElementById("paymentMessage").textContent =
            error.message;

        button.disabled = false;
        button.textContent = "Continue to Cashfree";
    }
}

async function verifyReturnedPayment() {
    const params = new URLSearchParams(window.location.search);
    const orderId = params.get("payment_order");

    if (!orderId) return;

    try {
        const response = await fetch(
            "/api/payment/verify/" + encodeURIComponent(orderId),
            {credentials: "same-origin"}
        );

        const data = await response.json();

        if (response.ok && data.status === "PAID") {
            addMessage(
                "Payment confirmed. Your plan is now active.",
                "bot"
            );
        } else {
            addMessage(
                "Payment is being verified. Please refresh shortly.",
                "bot"
            );
        }

        await refreshStatus();

    } catch (error) {
        console.error(error);
    }
}

async function updateTelemetry() {
    const load = document.getElementById("load");

    if (load) {
        load.textContent =
            Math.floor(10 + Math.random() * 30) + "%";
    }
}

refreshStatus();
verifyReturnedPayment();
updateTelemetry();
setInterval(updateTelemetry, 3000);
</script>

</body>
</html>
"""


# ============================================================
# FRONTEND ROUTE
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    await current_user(request)

    return HTMLResponse(
        content=HTML,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "strict-origin-when-cross-origin",
        },
    )


# ============================================================
# SERVER STARTUP
# ============================================================

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        proxy_headers=True,
    )