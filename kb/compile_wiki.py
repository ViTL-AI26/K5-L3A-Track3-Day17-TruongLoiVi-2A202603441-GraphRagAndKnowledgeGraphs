"""Part 4 — Enrichment + compiled wiki ("LLM wiki", Karpathy 2026).

RAG re-discovers knowledge at every question. A compiled wiki does the reading ONCE:

  1. enrich   - per page: summary, topic tags (closed vocabulary), atomic facts      (fast model)
  2. dedup    - detect near-duplicate pages (Timeline JS vs Timeline React) by shingles (no LLM)
  3. compile  - per topic: one article from the member pages' facts PLUS related facts from
                other pages, with a "Conflicts" section when sources disagree        (strong model)
  4. lint     - collect every conflict into data/wiki/_lint.md; write data/wiki/index.md

    python -m kb.compile_wiki              # build data/wiki/ (~110 fast + ~25 strong calls)
    python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from functools import lru_cache

from . import config, llm
from .chunking import heading_chunks
from .crawl import load_pages
from .flat_rag import generate
from .retriever import BM25, Retriever, tokenize

# Closed topic vocabulary: a fixed list keeps tagging consistent across 110 pages.
TOPICS = {
    "getting-started": "installing and importing Nexus, chart basics, architecture, first chart",
    "frameworks": "using Nexus with React, Angular, Vue, plain JavaScript; component references",
    "build-typescript": "Webpack, Rollup, TypeScript declarations, UMD and ESM bundles",
    "versions-upgrading": "upgrading, release cadence, deprecation process, alpha and beta features",
    "dependencies-security": "third-party libraries, runtime dependencies, security, obfuscation",
    "data-loading": "loading and merging data, serialize, data format, Neo4j",
    "layouts": "chart.layout, organic/sequential/radial layouts, arrangements",
    "combos": "combos, opening and closing combos, arrangements inside combos",
    "styling-fonts": "node, link and combo styling, fonts, font icons, right-to-left text",
    "events-interaction": "events, handlers, user interaction",
    "rendering-performance": "WebGL and canvas rendering, performance, resizing",
    "map-mode": "map mode, Leaflet, geographic positions",
    "3d-view": "3D view, camera, perspective",
    "export": "chart.export, PDF, PNG, JPEG and SVG export, image formats, CORS",
    "graph-analysis": "graph engine, centrality measures, neighbours, self links",
    "aggregate-links": "link aggregation, aggregate links API",
    "time": "time bar, time zones, handling time",
    "timeline-component": "Nexus Timeline essentials, entities, markers, heatmap, scales, time series, data, events",
    "timeline-migration": "migrating to Timeline 2.0, removed and replaced APIs",
    "accessibility": "accessibility, keyboard, screen readers",
    "troubleshooting": "troubleshooting, coding and testing tips, asynchronous JavaScript",
    "examples": "example applications and demos",
}

NOTES_SYSTEM = """You index one documentation page of the Graph Nexus JavaScript SDK.
Reply with one JSON object and nothing else:
{"summary": "<one sentence, at most 30 words>",
 "topics": ["<1 to 3 topic ids from the list>"],
 "facts": ["<atomic fact>", ...]}
Facts: at most 10, each one self-contained sentence that names its subject (write "PDF export needs no
dependency", not "It needs none"). Keep exact API names, option names, defaults, version numbers,
limitations and requirements. Copy claims faithfully even if they look wrong."""

COMPILE_SYSTEM = """You maintain a compiled wiki about the Graph Nexus JavaScript SDK.
Write one markdown article for the given topic, using ONLY the facts provided. Every bullet ends with
its source slug(s) in square brackets, e.g. [graph-nexus-features-pdf-export].
Structure:
# <Topic title>
<2-3 sentence overview>
## Key facts
- ...
## How to
- <short procedural notes, if the facts support any>
## Conflicts and caveats
- Compare facts from DIFFERENT pages. If two sources disagree (e.g. one says "no dependency", another
  says a library is required), write "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]".
- Write "None found." if nothing disagrees.
## Related topics
- <topic ids>"""

NOTES_FILE = config.OUT / "page_notes.json"
NOTES_STATUS_FILE = config.OUT / "page_notes_status.json"
NOTES_MAX_TOKENS = config.WIKI_NOTES_MAX_TOKENS
NOTES_MAX_FACTS = config.WIKI_NOTES_MAX_FACTS


# ------------------------------------------------------------------- 1. enrich
class MalformedNotesResponse(RuntimeError):
    """The fast model did not return the required notes JSON object."""


def _write_json_atomic(path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def _write_text_atomic(path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def page_notes(page: dict) -> dict:
    """Summary, topics (filtered to TOPICS, default ['examples'] for example pages else
    ['getting-started']) and facts (list of str) for one page. Use the fast tier.
    Send the page as 'Title / slug / section / markdown (first ~6000 chars)' plus the topic list."""
    topic_lines = "\n".join(f"- {topic_id}: {description}" for topic_id, description in TOPICS.items())
    prompt = (
        f"Title: {page['title']}\nSlug: {page['slug']}\nSection: {page.get('section', '')}\n\n"
        f"Allowed topic ids (choose 1 to 3 ONLY from this list):\n{topic_lines}\n\n"
        f"Markdown:\n{page['markdown'][:6000]}"
    )
    # Preserve durable per-page checkpoints, but follow the reference's tolerant
    # note normalization: incomplete optional fields mean less evidence, not a
    # fabricated fact or a failed page. Truncated provider completions still fail.
    response = llm.chat(prompt, system=NOTES_SYSTEM, tier="fast", max_tokens=NOTES_MAX_TOKENS,
                        use_cache=False, require_complete=True, reasoning_effort="minimal", verbosity="low")
    raw = llm.parse_json(response, default={})
    if not isinstance(raw, dict):
        raw = {}
    raw_topics = raw.get("topics") or []
    if not isinstance(raw_topics, list):
        raw_topics = [raw_topics]
    topics = list(dict.fromkeys(str(topic).strip() for topic in raw_topics
                                if str(topic).strip() in TOPICS))[:3]
    if not topics:
        is_example = page.get("section") == "examples" or page.get("slug", "").startswith("examples-")
        topics = ["examples"] if is_example else ["getting-started"]
    facts = raw.get("facts") or []
    if not isinstance(facts, list):
        facts = [facts]
    facts = [str(fact).strip() for fact in facts if str(fact).strip()][:NOTES_MAX_FACTS]
    summary = str(raw.get("summary") or page["title"]).strip()
    return {"summary": summary, "topics": topics, "facts": facts}


def _note_page(page: dict) -> tuple[dict, dict | None, str | None]:
    try:
        print(f"  starting notes for {page['slug']} ...", flush=True)
        return page, page_notes(page), None
    except Exception as exc:
        # Validation messages below are fixed, content-free labels defined in this
        # module. Keep them so a future retry explains *which rule* rejected a note;
        # never persist provider exception text or the raw model response.
        if isinstance(exc, MalformedNotesResponse):
            return page, None, f"MalformedNotesResponse: {exc}"
        if isinstance(exc, llm.LLMTruncatedResponse):
            return page, None, f"LLMTruncatedResponse: {exc.finish_reason}"
        return page, None, llm.error_label(exc)


def enrich(pages: list[dict]) -> dict[str, dict]:
    cached = json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else {}
    if not isinstance(cached, dict):
        raise RuntimeError(f"{NOTES_FILE} is not a JSON object")
    status = json.loads(NOTES_STATUS_FILE.read_text()) if NOTES_STATUS_FILE.exists() else {}
    status = status if isinstance(status, dict) else {}
    todo = [p for p in pages if p["slug"] not in cached]
    if todo:
        print(f"  enriching {len(todo)} pages with {config.WORKERS} workers ...")
        failures = []
        for index, (page, notes, error) in enumerate(llm.imap(_note_page, todo), start=1):
            if error:
                failures.append(page["slug"])
                status[page["slug"]] = {"status": "failed", "error": error}
                _write_json_atomic(NOTES_STATUS_FILE, status)
                print(f"  [{index}/{len(todo)}] {page['slug']}: FAILED ({error}); will retry on the next run")
                continue
            cached[page["slug"]] = notes
            status[page["slug"]] = {"status": "success", "topics": notes["topics"],
                                     "facts": len(notes["facts"])}
            _write_json_atomic(NOTES_FILE, cached)
            _write_json_atomic(NOTES_STATUS_FILE, status)
            print(f"  [{index}/{len(todo)}] {page['slug']}: {len(notes['facts'])} facts")
        if failures:
            raise RuntimeError(f"Wiki enrichment failed for {len(failures)} page(s); rerun to resume")
    return {p["slug"]: cached[p["slug"]] for p in pages}


# -------------------------------------------------------------------- 2. dedup
def shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def find_near_duplicates(pages: list[dict], threshold: float = 0.5) -> dict[str, str]:
    """Map each duplicate slug -> its canonical slug.

    Two pages are near-duplicates when the Jaccard similarity of their 5-word shingles is
    >= threshold. The canonical page of a pair is the one whose slug sorts first
    (so timeline-js-* wins over timeline-react-*). Compare only pages from different sections
    to keep it fast. Never map a canonical page to something else.
    """
    shingles_by_slug = {page["slug"]: shingles(page["markdown"]) for page in pages}
    by_slug = {page["slug"]: page for page in pages}
    duplicates: dict[str, str] = {}
    slugs = sorted(by_slug)
    for i, left_slug in enumerate(slugs):
        left = by_slug[left_slug]
        left_shingles = shingles_by_slug[left_slug]
        if not left_shingles:
            continue
        for right_slug in slugs[i + 1:]:
            right = by_slug[right_slug]
            if left.get("section") == right.get("section"):
                continue
            right_shingles = shingles_by_slug[right_slug]
            union = left_shingles | right_shingles
            if union and len(left_shingles & right_shingles) / len(union) >= threshold:
                # Iteration is sorted, so the first slug remains canonical and is
                # never remapped by a later comparison. A later duplicate pair
                # must not replace the lexicographically first canonical slug.
                duplicates.setdefault(right_slug, left_slug)
    return duplicates


# ------------------------------------------------------------------ 3. compile
def compile_topic(topic: str, member_facts: list[tuple[str, str]], related_facts: list[tuple[str, str]],
                  duplicates: list[tuple[str, str]], refresh: bool = False,
                  max_tokens: int = 1600, require_complete: bool = False) -> str:
    """Return the markdown article for one topic (strong tier, COMPILE_SYSTEM).

    member_facts / related_facts: [(slug, fact)]. Related facts come from pages NOT tagged with this
    topic; they are what lets the compiler notice cross-page conflicts. duplicates: [(dup, canonical)].
    """
    member_lines = "\n".join(f"- [{slug}] {fact}" for slug, fact in member_facts) or "(none)"
    related_lines = "\n".join(f"- [{slug}] {fact}" for slug, fact in related_facts) or "(none)"
    dup_lines = "\n".join(f"- {duplicate} (near-duplicate of {canonical})"
                          for duplicate, canonical in duplicates) or "(none)"
    prompt = (
        f"Topic: {topic} ({TOPICS.get(topic, topic)})\n\n"
        f"Facts from pages assigned to this topic:\n{member_lines}\n\n"
        f"Related facts from other pages (check carefully for contradictions/conflicts or shared constraints):\n"
        f"{related_lines}\n\n"
        f"Near-duplicate pages omitted (mention if relevant):\n{dup_lines}\n\n"
        f"Available topic ids for 'Related topics': {', '.join(TOPICS)}"
    )
    # gpt-5 models may otherwise spend the whole 1,600-token article budget on
    # hidden reasoning and return no message content.  This is a provider-call
    # setting only: the reference prompt, facts, pmap workflow, and fixed budget
    # remain unchanged.
    article = llm.chat(prompt, system=COMPILE_SYSTEM, tier="strong", max_tokens=max_tokens,
                       use_cache=not refresh, require_complete=require_complete,
                       reasoning_effort="minimal", verbosity="low").strip()
    if not article:
        raise RuntimeError(f"empty article response for topic {topic}")
    return article


def build(limit: int | None = None, slugs: list[str] | None = None,
          topics: list[str] | None = None, refresh: bool = False,
          max_tokens: int = 1600, require_complete: bool = False) -> dict:
    all_pages = load_pages()
    if slugs:
        by_slug = {page["slug"]: page for page in all_pages}
        missing = [slug for slug in slugs if slug not in by_slug]
        if missing:
            raise SystemExit(f"unknown page slug(s): {', '.join(missing)}")
        pages = [by_slug[slug] for slug in slugs]
    else:
        pages = all_pages[:limit] if limit else all_pages
    llm.reset_usage()
    notes = enrich(pages)
    dup = find_near_duplicates(pages)
    print(f"  {len(dup)} near-duplicate pages (e.g. {next(iter(dup.items()), None)})")

    # all facts, searchable, for cross-topic lookups
    all_facts = [(slug, f) for slug, n in notes.items() if slug not in dup for f in n["facts"]]
    fact_index = BM25([tokenize(f) for _, f in all_facts])

    by_topic: dict[str, list[str]] = defaultdict(list)
    for slug, n in notes.items():
        for t in n["topics"]:
            by_topic[t].append(slug)

    jobs = []
    for topic, topic_slugs in sorted(by_topic.items()):
        members = [(s, f) for s in topic_slugs if s not in dup for f in notes[s]["facts"]]
        query = tokenize(TOPICS[topic] + " " + " ".join(f for _, f in members)[:1500])
        related = [all_facts[i] for i, _ in fact_index.top(query, 40) if all_facts[i][0] not in topic_slugs][:15]
        dups = [(d, c) for d, c in dup.items() if d in topic_slugs or c in topic_slugs]
        jobs.append((topic, members, related, dups))
    if topics:
        unknown_topics = sorted(set(topics) - TOPICS.keys())
        if unknown_topics:
            raise SystemExit(f"unknown topic(s): {', '.join(unknown_topics)}")
        wanted = set(topics)
        jobs = [job for job in jobs if job[0] in wanted]
    print(f"  compiling {len(jobs)} topic articles ...")
    articles = llm.pmap(lambda job: compile_topic(*job, refresh=refresh,
                                                   max_tokens=max_tokens,
                                                   require_complete=require_complete), jobs)
    lint = []
    for (topic, *_), text in zip(jobs, articles):
        _write_text_atomic(config.WIKI_DIR / f"{topic}.md", text + "\n")
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name in {"index.md", "_lint.md"}:
            continue
        lint += [f"- **{path.stem}**: {line.lstrip('- ').strip()}" for line in path.read_text(encoding="utf-8").splitlines()
                 if "CONFLICT" in line.upper() and line.lstrip().startswith("-")]
    index = ["# Graph Nexus wiki — index", "", "## Topics", ""]
    index += [f"- [{t}]({t}.md) — {TOPICS[t]} ({len(by_topic[t])} pages)" for t in sorted(by_topic)]
    index += ["", "## Pages", ""]
    index += [f"- {s}: {n['summary']} (topics: {', '.join(n['topics'])})"
              + (f" — duplicate of {dup[s]}" if s in dup else "") for s, n in sorted(notes.items())]
    (config.WIKI_DIR / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    (config.WIKI_DIR / "_lint.md").write_text("# Lint: conflicts found while compiling\n\n"
                                               + ("\n".join(lint) or "None found.") + "\n", encoding="utf-8")
    u = llm.reset_usage()
    stats = {"pages": len(pages), "topics": len(jobs), "duplicates": len(dup), "conflict_lines": len(lint),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if limit or slugs:
        print(f"  WARNING: data/wiki now covers only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.compile_wiki` without --limit before the benchmark.")
    else:
        previous = _load_index_costs().get("wiki", {})
        if previous:
            for key in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd"):
                stats[key] = round(previous.get(key, 0) + stats[key], 4 if key == "cost_usd" else 1)
        _save_index_cost("wiki", stats)
    return stats


def _save_index_cost(name: str, stats: dict) -> None:
    path = config.OUT / "index_costs.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = stats
    _write_json_atomic(path, data)


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


# --------------------------------------------------------------------- 4. ask
@lru_cache(maxsize=1)
def _wiki_retriever() -> Retriever:
    pages = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        title = (re.search(r"^# (.+)$", text, re.M) or [None, path.stem])[1]
        pages.append({"slug": f"wiki:{path.stem}", "title": title, "section": "wiki", "markdown": text})
    if not pages:
        raise SystemExit("data/wiki is empty: run `python -m kb.compile_wiki` first")
    return Retriever([c for p in pages for c in heading_chunks(p)], use_embeddings=False)


def answer(question: str, k: int = 6) -> dict:
    chunks = _wiki_retriever().search(question, k)
    context = "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "wiki_pages": list(dict.fromkeys(c["slug"] for c in chunks)), "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    ap.add_argument("--slug", action="append", help="one exact page slug; repeat for a bounded smoke set")
    ap.add_argument("--topic", action="append", help="compile only one existing topic article; repeat as needed")
    ap.add_argument("--refresh", action="store_true", help="bypass LLM cache for selected topic articles")
    ap.add_argument("--max-tokens", type=int, default=1600,
                    help="completion budget for selected topic compilation (default: 1600)")
    ap.add_argument("--require-complete", action="store_true",
                    help="reject a selected topic response whose finish_reason is length")
    ap.add_argument("--ask", help="answer a question from the compiled wiki")
    args = ap.parse_args()
    if args.ask:
        out = answer(args.ask)
        print(out["answer"], "\n\nwiki:", ", ".join(out["wiki_pages"]))
        sys.exit()
    print(json.dumps(build(args.limit, args.slug, args.topic, args.refresh,
                           args.max_tokens, args.require_complete), indent=2))
    print(f"Wrote {config.WIKI_DIR}/index.md, _lint.md and topic articles")
