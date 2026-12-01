"""Paths and environment settings shared by every module."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"            # Part 1: one markdown file per crawled page
WIKI_DIR = DATA / "wiki"          # Part 4: compiled knowledge packages
OUT = ROOT / "out"                # graphs, benchmark results, caches
CACHE_DIR = OUT / "cache"

SITE_ROOT = "https://dark-kazansky.github.io/graph-nexus-docs/"
SITE_START = SITE_ROOT + "site/index.html"


def _load_dotenv() -> None:
    """Minimal .env loader so the lab needs no python-dotenv dependency."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw = line.partition("=")
        value = raw.lstrip()
        if value[:1] in ("'", '"') and value[0] in value[1:]:
            value = value[1:value.index(value[0], 1)]          # quoted: keep everything inside, '#' included
        elif value.startswith("#") and raw[:1].isspace():
            value = ""                                         # "KEY= # comment" means empty; "KEY=#x" is "#x"
        else:
            value = re.split(r"\s#", value, maxsplit=1)[0].strip()   # unquoted: drop " # comment", keep x#y
        os.environ.setdefault(key.strip(), value)


_load_dotenv()

# LLM_PROVIDER: anthropic | bedrock | openai (any OpenAI-compatible endpoint) | claude-cli | codex-cli | stub
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
MODEL_STRONG = os.getenv("MODEL_STRONG", "claude-sonnet-5-5")   # answer, extraction, compile
MODEL_FAST = os.getenv("MODEL_FAST", "claude-haiku-5-5")        # judge, tagging, seeding
# Optional embeddings (OpenAI-compatible). Empty = BM25 only.
EMBED_MODEL = os.getenv("EMBED_MODEL", "")

# Parallel LLM calls during indexing and benchmarking (lower it if you hit rate limits).
WORKERS = int(os.getenv("WORKERS", "4"))

# Bound each network phase so one stalled provider request cannot block an indexing run forever.
# LLM_TIMEOUT_SECONDS remains the general timeout for providers that expose only one timeout knob.
# OpenAI uses the more precise phase settings below; HTTPX has no independent overall deadline.
# Retries are opt-in: provider SDK retries are disabled in kb.llm to avoid nested retries.
LLM_TIMEOUT_SECONDS = max(1.0, float(os.getenv("LLM_TIMEOUT_SECONDS", "60")))
LLM_CONNECT_TIMEOUT_SECONDS = max(1.0, float(os.getenv("LLM_CONNECT_TIMEOUT_SECONDS", "15")))
LLM_READ_TIMEOUT_SECONDS = max(1.0, float(os.getenv("LLM_READ_TIMEOUT_SECONDS", "180")))
LLM_WRITE_TIMEOUT_SECONDS = max(1.0, float(os.getenv("LLM_WRITE_TIMEOUT_SECONDS", "60")))
LLM_POOL_TIMEOUT_SECONDS = max(1.0, float(os.getenv("LLM_POOL_TIMEOUT_SECONDS", "15")))
LLM_RETRIES = max(0, int(os.getenv("LLM_RETRIES", "0")))

# Extraction is a small, structured task. Keep its budget independent from answer
# generation so a reasoning model cannot spend an unbounded completion on one page.
GRAPH_EXTRACT_MAX_TOKENS = max(256, int(os.getenv("GRAPH_EXTRACT_MAX_TOKENS", "2048")))
GRAPH_EXTRACT_MAX_TRIPLES = max(1, int(os.getenv("GRAPH_EXTRACT_MAX_TRIPLES", "6")))
WIKI_NOTES_MAX_TOKENS = max(256, int(os.getenv("WIKI_NOTES_MAX_TOKENS", "800")))
WIKI_NOTES_MAX_FACTS = max(1, int(os.getenv("WIKI_NOTES_MAX_FACTS", "10")))

# USD per 1M tokens (input, output) used only for the cost estimate in the report.
# Defaults are placeholders: set the real prices of your provider in .env.
PRICE = {
    "strong": (float(os.getenv("PRICE_STRONG_IN", "2")), float(os.getenv("PRICE_STRONG_OUT", "10"))),
    "fast": (float(os.getenv("PRICE_FAST_IN", "0.10")), float(os.getenv("PRICE_FAST_OUT", "0.50"))),
}

for _d in (RAW_DIR, WIKI_DIR, OUT, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
