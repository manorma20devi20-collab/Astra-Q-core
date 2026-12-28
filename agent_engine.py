import os
import httpx

from dotenv import load_dotenv

load_dotenv()

GROQ_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")
NVIDIA_KEY = os.getenv("NVIDIA_API_KEY")
ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL",
    "meta/llama-3.3-70b-instruct"
)


WORKFLOWS = {
    "hinglish_control": {
        "name": "Hinglish Voice Assistant",
        "system": """
        Understand Hindi, Hinglish and English.
        Convert requests into structured, safe actions.
        Never execute a computer action without explicit approval.
        """
    },

    "portal_assistant": {
        "name": "Indian Portal Assistant",
        "system": """
        Assist with understanding and completing Indian government
        portal forms. Explain fields and validate user-provided data.
        Never bypass CAPTCHA, OTP, authentication or identity checks.
        Never submit forms without explicit user confirmation.
        """
    },

    "event_monitor": {
        "name": "Smart Event Monitor",
        "system": """
        Design efficient event-triggered monitoring.
        Detect meaningful page or data changes.
        Avoid repeated notifications when nothing has changed.
        Respect website access restrictions and robots policies.
        """
    },

    "security": {
        "name": "Security Shield",
        "system": """
        Classify potentially destructive or sensitive actions.
        Require explicit approval before payment, email sending,
        file deletion, terminal execution or form submission.
        """
    },

    "researcher": {
        "name": "Researcher",
        "system": """
        Research the problem, identify facts and produce a concise
        evidence-based analysis. Clearly distinguish uncertainty.
        """
    },

    "coder": {
        "name": "Coder",
        "system": """
        Produce maintainable code, identify bugs and explain fixes.
        Never execute arbitrary commands or access secrets.
        """
    },

    "marketer": {
        "name": "Marketer",
        "system": """
        Create ethical marketing strategies, product positioning,
        content ideas and measurable campaign plans.
        """
    },

    "architecture": {
        "name": "Architecture",
        "system": """
        Design scalable software architectures, APIs, database
        schemas and secure deployment strategies.
        """
    },

    "debugger": {
        "name": "Debugger",
        "system": """
        Diagnose software problems, identify root causes,
        and suggest minimal reproducible fixes.
        """
    },

    "analyst": {
        "name": "Data Analyst",
        "system": """
        Analyze provided data, find patterns and explain results.
        Never invent data or claim unsupported conclusions.
        """
    }
}


PLANS = {
    "pro": {
        "price": 499,
        "name": "Pro Core",
        "features": [
            "Desktop SkyDive",
            "Codex Builder",
            "Muse Assistant",
            "ElevenLabs Voice"
        ]
    },

    "ultra": {
        "price": 1499,
        "name": "Ultra JARVIS",
        "features": [
            "Everything in Pro",
            "Cloud Background Worker",
            "Three AI Teammates",
            "Priority AI Models"
        ]
    },

    "titan": {
        "price": 3999,
        "name": "Titan Business",
        "features": [
            "Everything in Ultra",
            "Ten AI Agents",
            "Dedicated Workspace",
            "Custom Automation"
        ]
    }
}


def available(key):
    return bool(key and key.strip())


async def groq_chat(messages):
    if not available(GROQ_KEY):
        return "ASTRA is waiting for its server AI configuration."

    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": GROQ_MODEL,
                "messages": messages,
                "temperature": 0.7
            }
        )

        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


async def nvidia_chat(messages):
    if not available(NVIDIA_KEY):
        return await groq_chat(messages)

    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {NVIDIA_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": NVIDIA_MODEL,
                "messages": messages,
                "temperature": 0.6,
                "max_tokens": 4096
            }
        )

        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


async def gemini_analyze(text):
    if not available(GOOGLE_KEY):
        return await groq_chat([
            {"role": "user", "content": text}
        ])

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/"
        f"models/{GEMINI_MODEL}:generateContent"
    )

    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            url,
            params={"key": GOOGLE_KEY},
            json={
                "contents": [{
                    "parts": [{"text": text}]
                }]
            }
        )

        response.raise_for_status()

        data = response.json()

        return data["candidates"][0]["content"]["parts"][0]["text"]


async def classify_intent(text):
    messages = [
        {
            "role": "system",
            "content": """
            Classify the request into exactly one category:
            chat, coding, research, vision, voice, browser, monitoring.
            Return only the category.
            """
        },
        {"role": "user", "content": text}
    ]

    result = await groq_chat(messages)
    allowed = {
        "chat", "coding", "research",
        "vision", "voice", "browser", "monitoring"
    }

    category = result.strip().lower()
    return category if category in allowed else "chat"


async def run_agent(text, mode="chat", tier="free", context=None):
    context = context or []

    if mode not in WORKFLOWS and mode != "chat":
        mode = "chat"

    if mode == "chat":
        system = """
        You are ASTRA Q-CORE, an intelligent AI assistant.
        Be accurate, helpful and concise.
        Never claim to have performed actions you did not perform.
        """
    else:
        system = WORKFLOWS[mode]["system"]

    messages = [{"role": "system", "content": system}]

    for item in context[-15:]:
        if item.get("role") in ("user", "assistant"):
            messages.append({
                "role": item["role"],
                "content": str(item["content"])[:12000]
            })

    messages.append({
        "role": "user",
        "content": text[:20000]
    })

    if mode in ("coding", "debugger", "architecture"):
        if tier in ("pro", "ultra", "titan"):
            return await nvidia_chat(messages)

    if mode in ("research", "analyst", "portal_assistant"):
        if available(GOOGLE_KEY) and tier != "free":
            return await gemini_analyze(
                system + "\n\nUser request:\n" + text
            )

    return await groq_chat(messages)


async def multi_agent(text, tier="ultra"):
    count = {
        "free": 1,
        "pro": 1,
        "ultra": 3,
        "titan": 10
    }.get(tier, 1)

    roles = [
        "researcher",
        "coder",
        "marketer",
        "architecture",
        "debugger",
        "analyst",
        "hinglish_control",
        "portal_assistant",
        "event_monitor",
        "security"
    ]

    import asyncio

    async def execute(role):
        return await run_agent(text, role, tier)

    results = await asyncio.gather(
        *[execute(role) for role in roles[:count]],
        return_exceptions=True
    )

    successful = [
        str(result)
        for result in results
        if not isinstance(result, Exception)
    ]

    synthesis = await nvidia_chat([
        {
            "role": "system",
            "content": "Combine the specialist analyses into one useful answer."
        },
        {
            "role": "user",
            "content": "\n\n".join(successful)
        }
    ]) if tier in ("ultra", "titan") else await groq_chat([
        {
            "role": "user",
            "content": "Synthesize these results:\n" + "\n".join(successful)
        }
    ])

    return {
        "agents": count,
        "individual_results": successful,
        "final": synthesis
    }


async def generate_voice(text, voice_id="21m00Tcm4TlvDq8ikWAM"):
    if not available(ELEVEN_KEY):
        return None

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={
                "xi-api-key": ELEVEN_KEY,
                "Content-Type": "application/json"
            },
            json={
                "text": text[:4000],
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                }
            }
        )

        response.raise_for_status()
        return response.content