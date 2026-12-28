import os
import json
import uuid
import hashlib
import secrets
import aiosqlite

from datetime import datetime, timezone
from contextlib import asynccontextmanager

DB_PATH = os.getenv("DATABASE_PATH", "astra.db")


def now():
    return datetime.now(timezone.utc).isoformat()


def make_id():
    return str(uuid.uuid4())


@asynccontextmanager
async def connection():
    db = await aiosqlite.connect(DB_PATH)
    db.row_factory = aiosqlite.Row

    try:
        yield db
    finally:
        await db.close()


async def init_db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)

    async with connection() as db:

        await db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;

        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT UNIQUE,
            password_hash TEXT,
            tier TEXT DEFAULT 'free',
            active INTEGER DEFAULT 1,
            created_at TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS chat_history (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE INDEX IF NOT EXISTS idx_chat_user
        ON chat_history(user_id, created_at);

        CREATE TABLE IF NOT EXISTS usage (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            day TEXT NOT NULL,
            task_type TEXT NOT NULL,
            count INTEGER DEFAULT 0,
            UNIQUE(user_id, day, task_type)
        );

        CREATE TABLE IF NOT EXISTS background_jobs (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            task_type TEXT NOT NULL,
            payload TEXT NOT NULL,
            status TEXT DEFAULT 'queued',
            result TEXT,
            error TEXT,
            created_at TEXT,
            updated_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE INDEX IF NOT EXISTS idx_jobs_status
        ON background_jobs(status, created_at);

        CREATE TABLE IF NOT EXISTS payment_orders (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            order_id TEXT UNIQUE NOT NULL,
            plan TEXT NOT NULL,
            amount REAL NOT NULL,
            status TEXT DEFAULT 'created',
            payment_reference TEXT,
            created_at TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS approvals (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            action TEXT NOT NULL,
            payload TEXT NOT NULL,
            status TEXT DEFAULT 'pending',
            expires_at TEXT NOT NULL,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS monitor_states (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            target TEXT NOT NULL,
            content_hash TEXT,
            last_checked TEXT,
            active INTEGER DEFAULT 1
        );
        """)

        await db.commit()


async def create_user(email, password_hash):
    async with connection() as db:
        user_id = make_id()

        await db.execute("""
            INSERT INTO users(id,email,password_hash,created_at,updated_at)
            VALUES(?,?,?,?,?)
        """, (user_id, email.lower(), password_hash, now(), now()))

        await db.commit()
        return user_id


async def get_user(user_id):
    async with connection() as db:
        cursor = await db.execute(
            "SELECT * FROM users WHERE id=? AND active=1",
            (user_id,)
        )
        row = await cursor.fetchone()
        return dict(row) if row else None


async def get_user_by_email(email):
    async with connection() as db:
        cursor = await db.execute(
            "SELECT * FROM users WHERE email=?",
            (email.lower(),)
        )
        row = await cursor.fetchone()
        return dict(row) if row else None


async def create_session(user_id, days=30):
    token = secrets.token_urlsafe(48)
    token_hash = hashlib.sha256(token.encode()).hexdigest()

    from datetime import timedelta

    expiry = datetime.now(timezone.utc) + timedelta(days=days)

    async with connection() as db:
        await db.execute("""
            INSERT INTO sessions(token_hash,user_id,expires_at)
            VALUES(?,?,?)
        """, (token_hash, user_id, expiry.isoformat()))

        await db.commit()

    return token


async def authenticate_session(token):
    token_hash = hashlib.sha256(token.encode()).hexdigest()

    async with connection() as db:
        cursor = await db.execute("""
            SELECT users.*
            FROM sessions
            JOIN users ON sessions.user_id=users.id
            WHERE sessions.token_hash=?
            AND sessions.expires_at>?
            AND users.active=1
        """, (token_hash, now()))

        row = await cursor.fetchone()
        return dict(row) if row else None


async def delete_session(token):
    token_hash = hashlib.sha256(token.encode()).hexdigest()

    async with connection() as db:
        await db.execute(
            "DELETE FROM sessions WHERE token_hash=?",
            (token_hash,)
        )
        await db.commit()


async def save_message(user_id, role, content):
    async with connection() as db:
        await db.execute("""
            INSERT INTO chat_history
            (id,user_id,role,content,created_at)
            VALUES(?,?,?,?,?)
        """, (make_id(), user_id, role, content, now()))

        await db.commit()


async def get_history(user_id, limit=100):
    async with connection() as db:
        cursor = await db.execute("""
            SELECT role,content,created_at
            FROM chat_history
            WHERE user_id=?
            ORDER BY created_at DESC
            LIMIT ?
        """, (user_id, limit))

        rows = await cursor.fetchall()
        return [dict(row) for row in reversed(rows)]


async def fair_usage(user_id, tier):
    limits = {
        "free": 0,
        "pro": int(os.getenv("PRO_DAILY_TASKS", 50)),
        "ultra": int(os.getenv("ULTRA_DAILY_TASKS", 200)),
        "titan": int(os.getenv("TITAN_DAILY_TASKS", 1000))
    }

    if tier == "free":
        return False

    limit = limits.get(tier, 0)
    today = datetime.now(timezone.utc).date().isoformat()

    async with connection() as db:
        cursor = await db.execute("""
            SELECT count FROM usage
            WHERE user_id=? AND day=? AND task_type='heavy'
        """, (user_id, today))

        row = await cursor.fetchone()
        count = row["count"] if row else 0

        if count >= limit:
            return False

        await db.execute("""
            INSERT INTO usage(id,user_id,day,task_type,count)
            VALUES(?,?,?,'heavy',1)
            ON CONFLICT(user_id,day,task_type)
            DO UPDATE SET count=count+1
        """, (make_id(), user_id, today))

        await db.commit()
        return True


async def create_job(user_id, task_type, payload):
    job_id = make_id()

    async with connection() as db:
        await db.execute("""
            INSERT INTO background_jobs
            (id,user_id,task_type,payload,created_at,updated_at)
            VALUES(?,?,?,?,?,?)
        """, (
            job_id,
            user_id,
            task_type,
            json.dumps(payload),
            now(),
            now()
        ))

        await db.commit()

    return job_id


async def next_job():
    async with connection() as db:
        await db.execute("BEGIN IMMEDIATE")

        cursor = await db.execute("""
            SELECT * FROM background_jobs
            WHERE status='queued'
            ORDER BY created_at
            LIMIT 1
        """)

        row = await cursor.fetchone()

        if not row:
            await db.commit()
            return None

        await db.execute("""
            UPDATE background_jobs
            SET status='running',updated_at=?
            WHERE id=? AND status='queued'
        """, (now(), row["id"]))

        await db.commit()
        return dict(row)


async def complete_job(job_id, result):
    async with connection() as db:
        await db.execute("""
            UPDATE background_jobs
            SET status='completed',result=?,updated_at=?
            WHERE id=?
        """, (json.dumps(result), now(), job_id))

        await db.commit()


async def fail_job(job_id, error):
    async with connection() as db:
        await db.execute("""
            UPDATE background_jobs
            SET status='failed',error=?,updated_at=?
            WHERE id=?
        """, (str(error)[:2000], now(), job_id))

        await db.commit()


async def get_job(job_id, user_id):
    async with connection() as db:
        cursor = await db.execute("""
            SELECT * FROM background_jobs
            WHERE id=? AND user_id=?
        """, (job_id, user_id))

        row = await cursor.fetchone()
        return dict(row) if row else None


async def create_order(user_id, order_id, plan, amount):
    async with connection() as db:
        await db.execute("""
            INSERT INTO payment_orders
            (id,user_id,order_id,plan,amount,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?)
        """, (
            make_id(), user_id, order_id, plan, amount, now(), now()
        ))

        await db.commit()


async def activate_order(order_id, payment_reference):
    async with connection() as db:
        await db.execute("BEGIN IMMEDIATE")

        cursor = await db.execute("""
            SELECT * FROM payment_orders
            WHERE order_id=?
        """, (order_id,))

        order = await cursor.fetchone()

        if not order:
            await db.rollback()
            return False

        if order["status"] == "paid":
            await db.commit()
            return True

        await db.execute("""
            UPDATE payment_orders
            SET status='paid',payment_reference=?,updated_at=?
            WHERE order_id=?
        """, (payment_reference, now(), order_id))

        await db.execute("""
            UPDATE users
            SET tier=?,updated_at=?
            WHERE id=?
        """, (order["plan"], now(), order["user_id"]))

        await db.commit()
        return True


async def create_approval(user_id, action, payload):
    from datetime import timedelta

    approval_id = make_id()
    expiry = datetime.now(timezone.utc) + timedelta(minutes=5)

    async with connection() as db:
        await db.execute("""
            INSERT INTO approvals
            (id,user_id,action,payload,status,expires_at,created_at)
            VALUES(?,?,?,?,'pending',?,?)
        """, (
            approval_id,
            user_id,
            action,
            json.dumps(payload),
            expiry.isoformat(),
            now()
        ))

        await db.commit()

    return approval_id


async def resolve_approval(approval_id, user_id, approved):
    async with connection() as db:
        cursor = await db.execute("""
            SELECT * FROM approvals
            WHERE id=? AND user_id=? AND status='pending'
            AND expires_at>?
        """, (approval_id, user_id, now()))

        row = await cursor.fetchone()

        if not row:
            return None

        status = "approved" if approved else "rejected"

        await db.execute("""
            UPDATE approvals SET status=?
            WHERE id=?
        """, (status, approval_id))

        await db.commit()

        return dict(row) if approved else None