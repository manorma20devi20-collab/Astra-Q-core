import os
import re
import json
import secrets
import hashlib
import logging

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Request,
    WebSocket,
    WebSocketDisconnect,
    HTTPException,
    Depends
)

from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response
)

from fastapi.templating import Jinja2Templates

from starlette.middleware.sessions import SessionMiddleware

from pydantic import BaseModel, EmailStr, Field

from dotenv import load_dotenv

import database
import payments
import desktop_skydive

from agent_engine import (
    run_agent,
    classify_intent,
    generate_voice,
    multi_agent,
    PLANS
)

load_dotenv()

logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


@asynccontextmanager
async def lifespan(app):
    await database.init_db()
    yield


app = FastAPI(
    title="ASTRA Q-CORE",
    version="9.4",
    lifespan=lifespan
)

app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv(
        "APP_SECRET_KEY",
        secrets.token_urlsafe(64)
    ),
    same_site="lax",
    https_only=os.getenv(
        "SESSION_COOKIE_SECURE",
        "false"
    ).lower() == "true"
)


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    mode: str = "chat"


class JobRequest(BaseModel):
    task_type: str
    payload: dict


class ApprovalRequest(BaseModel):
    approval_id: str
    approved: bool


class PaymentRequest(BaseModel):
    plan: str


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)

    digest = hashlib.scrypt(
        password.encode(),
        salt=salt,
        n=2**14,
        r=8,
        p=1
    )

    return salt.hex() + "$" + digest.hex()


def check_password(password, stored):
    try:
        salt_hex, digest_hex = stored.split("$")

        calculated = hash_password(
            password,
            bytes.fromhex(salt_hex)
        )

        return secrets.compare_digest(
            calculated.split("$")[1],
            digest_hex
        )

    except Exception:
        return False


async def current_user(request: Request):
    token = request.session.get("token")

    if not token:
        raise HTTPException(401, "Authentication required.")

    user = await database.authenticate_session(token)

    if not user:
        request.session.clear()
        raise HTTPException(401, "Session expired.")

    return user


def require_tier(user, minimum):
    levels = {
        "free": 0,
        "pro": 1,
        "ultra": 2,
        "titan": 3
    }

    if levels.get(user["tier"], 0) < levels[minimum]:
        raise HTTPException(
            403,
            {
                "error": "upgrade_required",
                "required_plan": minimum
            }
        )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request
        }
    )


@app.get("/api/device")
async def device(request: Request):
    return desktop_skydive.detect_device(
        request.headers.get("user-agent", "")
    )


@app.post("/api/register")
async def register(data: RegisterRequest, request: Request):
    if not re.search(r"[A-Z]", data.password):
        raise HTTPException(400, "Password needs an uppercase letter.")

    if not re.search(r"[a-z]", data.password):
        raise HTTPException(400, "Password needs a lowercase letter.")

    if not re.search(r"\d", data.password):
        raise HTTPException(400, "Password needs a number.")

    if not re.search(r"[^a-zA-Z0-9]", data.password):
        raise HTTPException(400, "Password needs a special character.")

    if await database.get_user_by_email(data.email):
        raise HTTPException(409, "Account already exists.")

    user_id = await database.create_user(
        data.email,
        hash_password(data.password)
    )

    token = await database.create_session(user_id)
    request.session["token"] = token

    return {"success": True}


@app.post("/api/login")
async def login(data: LoginRequest, request: Request):
    user = await database.get_user_by_email(data.email)

    if not user or not check_password(
        data.password,
        user["password_hash"]
    ):
        raise HTTPException(401, "Invalid credentials.")

    token = await database.create_session(user["id"])

    request.session.clear()
    request.session["token"] = token

    return {"success": True}


@app.post("/api/logout")
async def logout(request: Request):
    token = request.session.get("token")

    if token:
        await database.delete_session(token)

    request.session.clear()

    return {"success": True}


@app.get("/api/me")
async def me(user=Depends(current_user)):
    return {
        "id": user["id"],
        "email": user["email"],
        "tier": user["tier"],
        "plans": PLANS
    }


@app.get("/api/history")
async def history(user=Depends(current_user)):
    return await database.get_history(user["id"])


@app.post("/api/chat")
async def chat(
    data: ChatRequest,
    user=Depends(current_user)
):
    tier = user["tier"]

    heavy_modes = {
        "coding",
        "research",
        "architecture",
        "debugger",
        "analyst"
    }

    mode = data.mode

    if mode in heavy_modes:
        require_tier(user, "pro")

        allowed = await database.fair_usage(
            user["id"],
            tier
        )

        if not allowed:
            mode = "chat"

    await database.save_message(
        user["id"],
        "user",
        data.message
    )

    context = await database.get_history(
        user["id"],
        20
    )

    try:
        response = await run_agent(
            data.message,
            mode=mode,
            tier=tier,
            context=context[:-1]
        )

    except Exception:
        logging.exception("AI request failed")
        raise HTTPException(
            502,
            "AI service temporarily unavailable."
        )

    await database.save_message(
        user["id"],
        "assistant",
        response
    )

    return {
        "response": response,
        "mode": mode
    }


@app.post("/api/agents/team")
async def agents_team(
    data: ChatRequest,
    user=Depends(current_user)
):
    require_tier(user, "ultra")

    allowed = await database.fair_usage(
        user["id"],
        user["tier"]
    )

    if not allowed:
        response = await run_agent(
            data.message,
            "chat",
            user["tier"]
        )

        return {"response": response, "fallback": True}

    result = await multi_agent(
        data.message,
        user["tier"]
    )

    return result


@app.post("/api/voice")
async def voice(
    data: ChatRequest,
    user=Depends(current_user)
):
    require_tier(user, "pro")

    audio = await generate_voice(data.message)

    if not audio:
        raise HTTPException(
            503,
            "Voice service is not configured."
        )

    return Response(
        content=audio,
        media_type="audio/mpeg"
    )


@app.post("/api/jobs")
async def create_background_job(
    data: JobRequest,
    user=Depends(current_user)
):
    require_tier(user, "ultra")

    allowed_types = {
        "browser_read",
        "ai_research",
        "ai_coding"
    }

    if data.task_type not in allowed_types:
        raise HTTPException(400, "Unsupported job.")

    if data.task_type == "browser_read":
        if not data.payload.get("url"):
            raise HTTPException(400, "URL required.")

    if not await database.fair_usage(
        user["id"],
        user["tier"]
    ):
        raise HTTPException(429, "Background task unavailable.")

    job_id = await database.create_job(
        user["id"],
        data.task_type,
        {
            **data.payload,
            "tier": user["tier"]
        }
    )

    return {
        "job_id": job_id,
        "status": "queued"
    }


@app.get("/api/jobs/{job_id}")
async def job_status(
    job_id: str,
    user=Depends(current_user)
):
    job = await database.get_job(
        job_id,
        user["id"]
    )

    if not job:
        raise HTTPException(404, "Job not found.")

    return job


@app.post("/api/approvals")
async def request_approval(
    data: dict,
    user=Depends(current_user)
):
    action = data.get("action")

    protected = {
        "payment",
        "email_send",
        "file_delete",
        "terminal_execute",
        "form_submit",
        "desktop_click"
    }

    if action not in protected:
        raise HTTPException(400, "Invalid approval action.")

    approval_id = await database.create_approval(
        user["id"],
        action,
        data.get("payload", {})
    )

    return {
        "approval_id": approval_id,
        "status": "pending",
        "message": "Explicit user confirmation required."
    }


@app.post("/api/approvals/resolve")
async def resolve_approval(
    data: ApprovalRequest,
    user=Depends(current_user)
):
    approval = await database.resolve_approval(
        data.approval_id,
        user["id"],
        data.approved
    )

    if not approval:
        return {"success": False}

    # Approval records authorization only.
    # Sensitive actions are not automatically executed here.

    return {
        "success": True,
        "status": "approved"
    }


@app.get("/api/plans")
async def plans():
    return PLANS


@app.post("/api/payment/create")
async def payment_create(
    data: PaymentRequest,
    request: Request,
    user=Depends(current_user)
):
    base_url = str(request.base_url).rstrip("/")

    try:
        result = await payments.create_payment(
            user,
            data.plan,
            base_url
        )

        return result

    except Exception:
        logging.exception("Payment creation failed")
        raise HTTPException(502, "Payment initialization failed.")


@app.post("/api/payment/webhook")
async def payment_webhook(request: Request):
    raw = await request.body()

    timestamp = request.headers.get(
        "x-webhook-timestamp",
        ""
    )

    signature = request.headers.get(
        "x-webhook-signature",
        ""
    )

    try:
        success = await payments.process_webhook(
            raw,
            timestamp,
            signature
        )

        return {"success": success}

    except Exception:
        logging.exception("Webhook verification failed")
        raise HTTPException(400, "Invalid webhook.")


@app.get("/payment/return")
async def payment_return(
    order_id: str,
    user=Depends(current_user)
):
    try:
        reference = await payments.verify_payment_with_cashfree(
            order_id
        )

        if reference:
            await database.activate_order(
                order_id,
                reference
            )

    except Exception:
        logging.exception("Payment verification failed")

    return RedirectResponse("/")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    token = websocket.cookies.get("session")

    if not token:
        await websocket.close(code=1008)
        return

    user = await database.authenticate_session(token)

    if not user:
        await websocket.close(code=1008)
        return

    try:
        while True:
            data = await websocket.receive_json()

            if data.get("type") == "ping":
                await websocket.send_json({
                    "type": "pong"
                })

            elif data.get("type") == "telemetry":
                await websocket.send_json({
                    "type": "telemetry",
                    "device": "cloud",
                    "tier": user["tier"],
                    "worker": "connected",
                    "ai": "ready"
                })

            elif data.get("type") == "chat":
                message = str(
                    data.get("message", "")
                )[:20000]

                if not message:
                    continue

                await websocket.send_json({
                    "type": "thinking"
                })

                answer = await run_agent(
                    message,
                    "chat",
                    user["tier"]
                )

                await websocket.send_json({
                    "type": "response",
                    "message": answer
                })

    except WebSocketDisconnect:
        pass

    except Exception:
        logging.exception("WebSocket error")
        await websocket.close(code=1011)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )