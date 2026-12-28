import os
import hmac
import json
import hashlib
import httpx

from dotenv import load_dotenv

import database

load_dotenv()

MERCHANT_ID = os.getenv("CASHFREE_MERCHANT_ID", "")
MERCHANT_SECRET = os.getenv("CASHFREE_MERCHANT_SECRET", "")

API_VERSION = "2023-08-01"

BASE = (
    "https://sandbox.cashfree.com/pg"
    if os.getenv("CASHFREE_ENV", "sandbox") == "sandbox"
    else "https://api.cashfree.com/pg"
)

PLANS = {
    "pro": 499,
    "ultra": 1499,
    "titan": 3999
}


def headers():
    if not MERCHANT_ID or not MERCHANT_SECRET:
        raise RuntimeError("Cashfree credentials not configured.")

    return {
        "x-client-id": MERCHANT_ID,
        "x-client-secret": MERCHANT_SECRET,
        "x-api-version": API_VERSION,
        "Content-Type": "application/json"
    }


async def create_payment(user, plan, base_url):
    if plan not in PLANS:
        raise ValueError("Invalid subscription plan.")

    import uuid

    order_id = "ASTRA-" + uuid.uuid4().hex[:20].upper()

    amount = PLANS[plan]

    payload = {
        "order_id": order_id,
        "order_amount": amount,
        "order_currency": "INR",
        "customer_details": {
            "customer_id": user["id"],
            "customer_email": user["email"],
            "customer_phone": "9999999999"
        },
        "order_meta": {
            "return_url": (
                base_url.rstrip("/")
                + "/payment/return?order_id={order_id}"
            ),
            "notify_url": (
                base_url.rstrip("/")
                + "/api/payment/webhook"
            )
        }
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            BASE + "/orders",
            headers=headers(),
            json=payload
        )

        response.raise_for_status()
        data = response.json()

    await database.create_order(
        user["id"],
        order_id,
        plan,
        amount
    )

    return {
        "order_id": order_id,
        "payment_session_id": data["payment_session_id"],
        "payment_url": data.get("payment_link"),
        "amount": amount
    }


def verify_webhook(raw_body, timestamp, signature):
    if not MERCHANT_SECRET:
        return False

    message = timestamp.encode() + raw_body

    expected = hmac.new(
        MERCHANT_SECRET.encode(),
        message,
        hashlib.sha256
    ).digest()

    import base64

    expected_signature = base64.b64encode(expected).decode()

    return hmac.compare_digest(
        expected_signature,
        signature
    )


async def process_webhook(raw_body, timestamp, signature):
    if not verify_webhook(raw_body, timestamp, signature):
        raise ValueError("Invalid payment signature.")

    data = json.loads(raw_body)

    order = data.get("data", {}).get("order", {})
    payment = data.get("data", {}).get("payment", {})

    order_id = order.get("order_id")
    status = payment.get("payment_status")

    if not order_id:
        return False

    if status != "SUCCESS":
        return False

    payment_reference = payment.get("cf_payment_id")

    if not payment_reference:
        return False

    return await database.activate_order(
        order_id,
        str(payment_reference)
    )


async def verify_payment_with_cashfree(order_id):
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"{BASE}/orders/{order_id}/payments",
            headers=headers()
        )

        response.raise_for_status()
        payments = response.json()

    for payment in payments:
        if payment.get("payment_status") == "SUCCESS":
            return str(payment.get("cf_payment_id"))

    return None