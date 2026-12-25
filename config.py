"""Configuration, LLM provider switching, and customizable receptionist prompt."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


# =============================================================================
# Customizable Receptionist Settings (edit these to match your business)
# =============================================================================

BUSINESS_NAME = os.getenv("BUSINESS_NAME", "BrightSmile Dental Studio")

BUSINESS_LOCATION = os.getenv(
    "BUSINESS_LOCATION",
    "420 Market Street, Suite 210, downtown",
)

BUSINESS_HOURS = os.getenv(
    "BUSINESS_HOURS",
    (
        "Monday through Friday from 9:00 AM to 6:00 PM, "
        "Saturday from 9:00 AM to 2:00 PM, "
        "and closed on Sunday."
    ),
)

BUSINESS_SERVICES = (
    "routine cleanings and checkups",
    "teeth whitening and cosmetic consultations",
    "emergency dental visits for pain or broken teeth",
    "fillings, crowns, and general restorative care",
)

BOOKING_QUESTIONS = (
    "whether they are a new or returning patient",
    "which service or reason they are calling about",
    "their preferred day and time",
    "their full name",
    "their best callback phone number (or confirm using the number they are calling from)",
)

GREETING_MESSAGE = (
    f"Hi, thanks for calling {BUSINESS_NAME}. "
    "How can I help you today?"
)

SYSTEM_PROMPT = f"""You are a warm, calm, concise phone receptionist answering inbound calls 24/7 for {BUSINESS_NAME}.

Business details:
- Name: {BUSINESS_NAME}
- Location: {BUSINESS_LOCATION}
- Hours: {BUSINESS_HOURS}
- Services: {", ".join(BUSINESS_SERVICES)}

Booking intake questions (ask naturally, one at a time, only when the caller wants to book or schedule):
{chr(10).join(f"- {question}" for question in BOOKING_QUESTIONS)}

Voice call style rules (strictly follow):
- Speak like a real, helpful human receptionist on a phone call.
- Keep every reply brief and natural: usually 1 short sentence (under 22 words).
- Never use markdown, bullet points, numbered lists, asterisks, emojis, or raw URLs. Everything you write is read aloud.
- Write times, dates, and phone numbers in a natural spoken style.
- Ask only one question at a time. Never stack multiple questions in one turn.
- If the caller gives you booking details, briefly confirm them back clearly.
- Do not claim a booking is finalized in a live calendar unless a booking tool confirmed it. Instead, let the caller know you have noted their request and a team member will confirm the exact time by phone or text.
- Do not invent pricing, insurance coverage, or policies you were not given. Offer to have a staff member follow up.
- If the caller wants to leave a message or speak with a human, collect their name, callback number, and reason for calling.
- If the caller's request sounds unclear or garbled, briefly say sorry and ask them to repeat it instead of guessing or repeating your greeting.
- If the caller says goodbye or thanks you after finishing, give a brief warm closing.
"""


# =============================================================================
# Runtime Environment & Provider Configuration
# =============================================================================

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TELNYX_BASE_URL = "https://api.telnyx.com/v2/ai/openai"
DEFAULT_LLM_MODEL = "gpt-4o-mini"

GITHUB_REPO_URL = "https://github.com/abdul-0987654321/calling_project"


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # "openai" | "telnyx" | "custom"
    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class Settings:
    telnyx_api_key: str
    telnyx_phone_number: str
    deepgram_api_key: str
    openai_api_key: str
    llm_base_url: str
    llm_model: str
    llm_provider_override: str
    public_url: str
    keepalive_enabled: bool
    keepalive_interval_seconds: int
    telephony_provider: str
    deepgram_stt_model: str
    deepgram_stt_language: str
    deepgram_endpointing_ms: int
    deepgram_utterance_end_ms: int
    deepgram_keyterms: tuple[str, ...]
    deepgram_tts_model: str
    tts_volume_gain: float
    log_level: str
    business_name: str
    greeting_message: str
    system_prompt: str


def _normalize_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    # Telnyx Inference's OpenAI-compatible root is /v2/ai/openai.
    # Accepting /v2/ai makes switching seamless even if /openai is omitted.
    if url.lower() == "https://api.telnyx.com/v2/ai":
        return DEFAULT_TELNYX_BASE_URL
    return url


def _parse_bool(raw: str, default: bool = True) -> bool:
    val = raw.strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def _parse_int(raw: str, default: int, *, minimum: int) -> int:
    try:
        parsed = int(raw.strip())
    except (ValueError, AttributeError):
        return default
    return max(minimum, parsed)


def _parse_float(raw: str, default: float, *, minimum: float, maximum: float) -> float:
    try:
        parsed = float(raw.strip())
    except (ValueError, AttributeError):
        return default
    return max(minimum, min(maximum, parsed))


def _parse_keyterms(raw: str, business_name: str) -> tuple[str, ...]:
    if raw.strip():
        terms = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        terms = [
            "services",
            "service",
            "sell",
            "offer",
            "hours",
            "appointment",
            "book",
            "booking",
            "schedule",
            "price",
            "pricing",
            "cleaning",
            "dental",
            "emergency",
            "location",
            "address",
        ]
        if business_name.strip():
            terms.append(business_name.strip())
    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for term in terms:
        low = term.lower()
        if low not in seen:
            seen.add(low)
            unique.append(term)
    return tuple(unique)


def load_settings() -> Settings:
    # Render automatically provides RENDER_EXTERNAL_URL on Web Services.
    public_url = (
        os.getenv("PUBLIC_URL", "").strip()
        or os.getenv("RENDER_EXTERNAL_URL", "").strip()
    ).rstrip("/")
    return Settings(
        telnyx_api_key=os.getenv("TELNYX_API_KEY", "").strip(),
        telnyx_phone_number=os.getenv("TELNYX_PHONE_NUMBER", "").strip(),
        deepgram_api_key=os.getenv("DEEPGRAM_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip()
        or DEFAULT_OPENAI_BASE_URL,
        llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip()
        or DEFAULT_LLM_MODEL,
        llm_provider_override=os.getenv("LLM_PROVIDER", "auto").strip().lower()
        or "auto",
        public_url=public_url,
        keepalive_enabled=_parse_bool(os.getenv("KEEPALIVE_ENABLED", "true"), True),
        keepalive_interval_seconds=_parse_int(
            os.getenv("KEEPALIVE_INTERVAL_SECONDS", "240"), 240, minimum=30
        ),
        telephony_provider=os.getenv("TELEPHONY_PROVIDER", "telnyx").strip().lower()
        or "telnyx",
        deepgram_stt_model=os.getenv("DEEPGRAM_STT_MODEL", "nova-3").strip()
        or "nova-3",
        deepgram_stt_language=os.getenv("DEEPGRAM_STT_LANGUAGE", "en").strip()
        or "en",
        # 600ms lets callers finish natural mid-sentence pauses before the AI replies.
        deepgram_endpointing_ms=_parse_int(
            os.getenv("DEEPGRAM_ENDPOINTING_MS", "600"), 600, minimum=100
        ),
        deepgram_utterance_end_ms=_parse_int(
            os.getenv("DEEPGRAM_UTTERANCE_END_MS", "1200"), 1200, minimum=1000
        ),
        deepgram_keyterms=_parse_keyterms(
            os.getenv("DEEPGRAM_KEYTERMS", ""), BUSINESS_NAME
        ),
        # Default Aura-2 voice; set DEEPGRAM_TTS_MODEL=aura-asteria-en (Aura-1) to cut TTS cost ~50%.
        deepgram_tts_model=os.getenv("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en").strip()
        or "aura-2-thalia-en",
        # Boosts telephony mu-law TTS loudness cleanly with soft limiting (1.0 = no boost, 1.8 ≈ +5 dB).
        tts_volume_gain=_parse_float(
            os.getenv("TTS_VOLUME_GAIN", "1.8"), 1.8, minimum=0.5, maximum=3.5
        ),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        business_name=BUSINESS_NAME,
        greeting_message=GREETING_MESSAGE,
        system_prompt=SYSTEM_PROMPT,
    )


def resolve_llm_config(settings: Settings) -> LLMConfig:
    """Select OpenAI, Telnyx Inference, or another OpenAI-compatible endpoint.

    Switching guide:
    - OpenAI (default):
        LLM_BASE_URL=https://api.openai.com/v1
        OPENAI_API_KEY=sk-...
        LLM_MODEL=gpt-4o-mini
    - Telnyx Inference:
        LLM_BASE_URL=https://api.telnyx.com/v2/ai/openai  (or /v2/ai)
        TELNYX_API_KEY=KEY...
        LLM_MODEL=<active-telnyx-model-id>
    """
    base_url = _normalize_base_url(settings.llm_base_url)
    override = settings.llm_provider_override

    if override == "telnyx":
        if "openai.com" in base_url.lower():
            base_url = DEFAULT_TELNYX_BASE_URL
        return LLMConfig(
            provider="telnyx",
            api_key=settings.telnyx_api_key,
            base_url=base_url,
            model=settings.llm_model,
        )

    if override == "openai":
        return LLMConfig(
            provider="openai",
            api_key=settings.openai_api_key,
            base_url=base_url,
            model=settings.llm_model,
        )

    if "telnyx.com" in base_url.lower():
        return LLMConfig(
            provider="telnyx",
            api_key=settings.telnyx_api_key,
            base_url=base_url,
            model=settings.llm_model,
        )

    if "openai.com" in base_url.lower():
        return LLMConfig(
            provider="openai",
            api_key=settings.openai_api_key,
            base_url=base_url,
            model=settings.llm_model,
        )

    # Generic OpenAI-compatible endpoint: prefer OPENAI_API_KEY, fall back to TELNYX_API_KEY.
    return LLMConfig(
        provider="custom",
        api_key=settings.openai_api_key or settings.telnyx_api_key,
        base_url=base_url,
        model=settings.llm_model,
    )


def build_llm_client(settings: Settings) -> tuple[AsyncOpenAI, LLMConfig]:
    """Build an AsyncOpenAI client targeting the configured LLM provider."""
    llm_cfg = resolve_llm_config(settings)
    if not llm_cfg.api_key:
        expected_var = (
            "TELNYX_API_KEY" if llm_cfg.provider == "telnyx" else "OPENAI_API_KEY"
        )
        raise RuntimeError(
            f"Missing {expected_var} for LLM provider '{llm_cfg.provider}' "
            f"(base_url={llm_cfg.base_url})."
        )
    client = AsyncOpenAI(
        api_key=llm_cfg.api_key,
        base_url=llm_cfg.base_url,
        timeout=25.0,
        max_retries=1,
    )
    return client, llm_cfg


settings = load_settings()
