import asyncio
import os
import json
import logging

from dotenv import load_dotenv
from playwright.async_api import async_playwright

import database
from agent_engine import run_agent

load_dotenv()

logging.basicConfig(level=logging.INFO)

POLL = int(os.getenv("WORKER_POLL_SECONDS", "5"))
MAX_SECONDS = int(os.getenv("MAX_BROWSER_TASK_SECONDS", "300"))

ALLOWED_SCHEMES = ("https://",)


def validate_url(url):
    from urllib.parse import urlparse

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Unsupported URL scheme.")

    if not parsed.hostname:
        raise ValueError("Invalid URL.")

    host = parsed.hostname.lower()

    blocked = (
        host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".local")
        or host in ("127.0.0.1", "0.0.0.0", "::1")
        or host.startswith("10.")
        or host.startswith("192.168.")
        or host.startswith("169.254.")
    )

    if blocked:
        raise ValueError("Private network destinations are blocked.")

    return url


async def browser_task(payload):
    url = validate_url(payload["url"])

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=True
        )

        context = await browser.new_context(
            viewport={
                "width": 1440,
                "height": 900
            },
            accept_downloads=False
        )

        page = await context.new_page()

        try:
            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=30000
            )

            await page.wait_for_timeout(1000)

            title = await page.title()

            content = await page.locator("body").inner_text(
                timeout=10000
            )

            return {
                "title": title,
                "url": page.url,
                "content": content[:12000]
            }

        finally:
            await context.close()
            await browser.close()


async def process_job(job):
    payload = json.loads(job["payload"])

    if job["task_type"] == "browser_read":
        return await browser_task(payload)

    if job["task_type"] == "ai_research":
        return await run_agent(
            payload["prompt"],
            mode="research",
            tier=payload.get("tier", "free")
        )

    if job["task_type"] == "ai_coding":
        return await run_agent(
            payload["prompt"],
            mode="coding",
            tier=payload.get("tier", "free")
        )

    raise ValueError("Unknown background job type.")


async def worker_loop():
    logging.info("ASTRA cloud worker started.")

    semaphore = asyncio.Semaphore(
        int(os.getenv("WORKER_CONCURRENCY", "3"))
    )

    async def execute(job):
        async with semaphore:
            try:
                result = await asyncio.wait_for(
                    process_job(job),
                    timeout=MAX_SECONDS
                )

                await database.complete_job(
                    job["id"],
                    result
                )

            except Exception as exc:
                logging.exception("Job failed")

                await database.fail_job(
                    job["id"],
                    str(exc)
                )

    active = set()

    while True:
        try:
            active = {
                task for task in active
                if not task.done()
            }

            if len(active) < int(
                os.getenv("WORKER_CONCURRENCY", "3")
            ):
                job = await database.next_job()

                if job:
                    task = asyncio.create_task(execute(job))
                    active.add(task)

            await asyncio.sleep(POLL)

        except Exception:
            logging.exception("Worker loop error")
            await asyncio.sleep(POLL)


async def main():
    await database.init_db()
    await worker_loop()


if __name__ == "__main__":
    asyncio.run(main())