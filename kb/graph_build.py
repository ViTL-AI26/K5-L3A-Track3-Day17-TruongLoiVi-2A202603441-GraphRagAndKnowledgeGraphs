"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"
DONE_FILE = config.OUT / "triples_done.json"
STATUS_FILE = config.OUT / "triple_status.json"
EXTRACT_MAX_TOKENS = config.GRAPH_EXTRACT_MAX_TOKENS
EXTRACT_MAX_TRIPLES = config.GRAPH_EXTRACT_MAX_TRIPLES

EXTRACT_SYSTEM = f"""Extract only high-value, explicitly stated relations from one Graph Nexus SDK page.
Return exactly one compact JSON array; no Markdown, prose, explanation, or reasoning.
Each item is {{"head":"...","head_type":"...","relation":"...","tail":"...","tail_type":"...","evidence":"..."}}.
Allowed types: {", ".join(ENTITY_TYPES)}.
Allowed relations: {", ".join(RELATIONS)}.
Rules: return at most {EXTRACT_MAX_TRIPLES} triples, most important first. Evidence is an exact quote of at most
12 words from the supplied page. Use only facts directly stated in that page. Use API names as written
without parentheses. If no allowed relation is stated, return []."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    known_slugs = {page["slug"] for page in pages}
    for page in pages:
        page_id = f"page:{page['slug']}"
        section_id = f"section:{page.get('section', '')}"
        g.add_node(page_id, type="Page", label=page["title"], title=page["title"],
                   section=page.get("section", ""))
        g.add_node(section_id, type="Section", label=page.get("section", ""))
        g.add_edge(page_id, section_id, relation="IN_SECTION", layer="deterministic", source=page["slug"])

    for page in pages:
        page_id = f"page:{page['slug']}"
        next_slug = page.get("next")
        if next_slug in known_slugs:
            g.add_edge(page_id, f"page:{next_slug}", relation="NEXT", layer="deterministic", source=page["slug"])
        for linked_slug in page.get("links", []):
            if linked_slug in known_slugs:
                g.add_edge(page_id, f"page:{linked_slug}", relation="LINKS_TO", layer="deterministic", source=page["slug"])
        for symbol in page.get("symbols", []):
            symbol = str(symbol).strip()
            if not symbol:
                continue
            symbol_id = f"sym:{symbol}"
            g.add_node(symbol_id, type="Symbol", label=symbol)
            g.add_edge(page_id, symbol_id, relation="MENTIONS", layer="deterministic", source=page["slug"])
            if "." in symbol:
                object_name = symbol.split(".", 1)[0]
                object_id = f"obj:{object_name}"
                g.add_node(object_id, type="Object", label=object_name)
                g.add_edge(symbol_id, object_id, relation="MEMBER_OF", layer="deterministic", source="api")


# ------------------------------------------------------------------ (b) layer
class MalformedTripleResponse(RuntimeError):
    """The model did not return the required JSON array."""


class TripleValidationFailure(RuntimeError):
    """The model returned triples, but none passed ontology/evidence validation."""


def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation/types in the closed ontology, non-empty head/tail, evidence_ok(...) True.
    Add "source": page slug to every triple."""
    prompt = (f"Title: {page['title']}\nSlug: {page['slug']}\nSection: {page.get('section', '')}\n\n"
              f"Page text:\n{page['markdown'][:12000]}")
    # gpt-5-family reasoning tokens count against max_completion_tokens. This compact
    # task has six short triples at most and opts into minimal reasoning / low verbosity
    # instead of masking truncation with an unbounded completion allowance.
    response = llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=EXTRACT_MAX_TOKENS,
                        use_cache=False, require_complete=True, reasoning_effort="minimal", verbosity="low")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.I)
    try:
        raw = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MalformedTripleResponse("expected exactly one JSON array") from exc
    if not isinstance(raw, list):
        raise MalformedTripleResponse("expected a JSON array")
    if not raw:
        return []                         # Explicit [] is a legitimate zero-triple page.
    triples = []
    for item in raw[:EXTRACT_MAX_TRIPLES]:
        if not isinstance(item, dict):
            continue
        raw_head, raw_tail = item.get("head"), item.get("tail")
        if not isinstance(raw_head, str) or not isinstance(raw_tail, str):
            continue
        head, tail = raw_head.strip(), raw_tail.strip()
        relation = str(item.get("relation", "")).strip()
        evidence = str(item.get("evidence", "")).strip()
        head_type = str(item.get("head_type", "")).strip()
        tail_type = str(item.get("tail_type", "")).strip()
        if (not head or not tail or relation not in RELATIONS or head_type not in ENTITY_TYPES
                or tail_type not in ENTITY_TYPES or not evidence_ok(evidence, page["markdown"])):
            continue
        triples.append({"head": head, "head_type": head_type,
                        "relation": relation, "tail": tail,
                        "tail_type": tail_type,
                        "evidence": evidence, "source": page["slug"]})
    if not triples:
        raise TripleValidationFailure("no returned triple passed ontology/evidence validation")
    return triples


def _save_done(done: set[str]) -> None:
    """Atomically checkpoint successful pages, including pages with zero valid triples."""
    tmp = DONE_FILE.with_suffix(DONE_FILE.suffix + ".tmp")
    tmp.write_text(json.dumps(sorted(done)))
    os.replace(tmp, DONE_FILE)


def _load_status() -> dict[str, dict]:
    if not STATUS_FILE.exists():
        return {}
    try:
        raw = json.loads(STATUS_FILE.read_text())
        return raw if isinstance(raw, dict) else {}
    except json.JSONDecodeError:
        return {}


def _save_status(status: dict[str, dict]) -> None:
    """Atomically persist content-free extraction diagnostics by page."""
    tmp = STATUS_FILE.with_suffix(STATUS_FILE.suffix + ".tmp")
    tmp.write_text(json.dumps(status, indent=1, sort_keys=True))
    os.replace(tmp, STATUS_FILE)


def _load_cached_triples() -> tuple[dict[str, list], set[str]]:
    """Load an append-only cache, tolerating a torn final line after an interruption."""
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            try:
                row = json.loads(line)
                cached.setdefault(row["source"], []).append(row)
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    if DONE_FILE.exists():
        try:
            done = set(json.loads(DONE_FILE.read_text()))
        except (json.JSONDecodeError, TypeError):
            done = set(cached)
    else:
        done = set()
    # A process can be interrupted after fsync(triples) and before the atomic done
    # update. Valid durable triples are sufficient to recover that completed page
    # and avoid an unnecessary paid call on resume.
    done.update(cached)
    return cached, done


def _extract_page(page: dict) -> tuple[dict, list[dict], str | None]:
    """Turn an API failure into a per-page result so the rest of the index can continue."""
    try:
        print(f"  starting {page['slug']} ...", flush=True)
        return page, extract_triples(page), None
    except Exception as exc:
        # Avoid logging provider messages because they can include request details.
        return page, [], llm.error_label(exc)


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached, done = _load_cached_triples()
    status = _load_status()
    # A legacy/corrupt checkpoint must not skip a supposed successful page with
    # neither durable triples nor an explicit legitimate-empty status.
    inconsistent = {slug for slug in done if slug not in cached and status.get(slug, {}).get("status") != "empty"}
    for slug in inconsistent:
        done.remove(slug)
        status[slug] = {"status": "failed", "error": "checkpoint_inconsistent"}
    if inconsistent:
        _save_done(done)
        _save_status(status)
    # Recover rows that were flushed before an interruption but whose status/done
    # write did not finish. This preserves exactly-once extraction on resume.
    recovered = {slug for slug in done if slug in cached and status.get(slug, {}).get("status") != "success"}
    for slug in recovered:
        status[slug] = {"status": "success", "triples": len(cached[slug]), "recovered": True}
    if recovered:
        _save_done(done)
        _save_status(status)
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers "
              f"(connect/read/write/pool {config.LLM_CONNECT_TIMEOUT_SECONDS:g}/"
              f"{config.LLM_READ_TIMEOUT_SECONDS:g}/{config.LLM_WRITE_TIMEOUT_SECONDS:g}/"
              f"{config.LLM_POOL_TIMEOUT_SECONDS:g}s, retries {config.LLM_RETRIES}) ...")
        failures = []
        with TRIPLE_FILE.open("a") as f:
            for index, (page, triples, error) in enumerate(llm.imap(_extract_page, todo), start=1):
                if error:
                    failures.append(page["slug"])
                    status[page["slug"]] = {"status": "failed", "error": error}
                    _save_status(status)
                    print(f"  [{index}/{len(todo)}] {page['slug']}: FAILED ({error}); will retry on the next run")
                    continue
                cached[page["slug"]] = triples
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                done.add(page["slug"])
                _save_done(done)
                outcome = "empty" if not triples else "success"
                status[page["slug"]] = {"status": outcome, "triples": len(triples)}
                _save_status(status)
                print(f"  [{index}/{len(todo)}] {page['slug']}: {len(triples)} valid triples ({outcome})")
        if failures:
            print(f"  {len(failures)} page(s) failed and were not checkpointed: {', '.join(failures)}")
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    mentioned_in: set[tuple[str, str]] = set()
    for u, v, data in list(g.edges(data=True)):
        if data.get("layer") != "llm":
            continue
        page_id = f"page:{data.get('source', '')}"
        if page_id not in g:
            continue
        for entity in (u, v):
            pair = (entity, page_id)
            if pair not in mentioned_in:
                g.add_edge(entity, page_id, relation="MENTIONED_IN", layer="derived", source=data["source"])
                mentioned_in.add(pair)

    concepts: dict[str, set[str]] = {node: set() for node, data in g.nodes(data=True) if data.get("type") == "Page"}
    for page_id in concepts:
        concepts[page_id].update(v for _, v, data in g.out_edges(page_id, data=True)
                                 if data.get("relation") == "MENTIONS")
        concepts[page_id].update(u for u, _, data in g.in_edges(page_id, data=True)
                                 if data.get("relation") == "MENTIONED_IN")
    pages = sorted(concepts)
    for i, left in enumerate(pages):
        for right in pages[i + 1:]:
            weight = len(concepts[left] & concepts[right])
            if weight >= min_shared:
                for source, target in ((left, right), (right, left)):
                    g.add_edge(source, target, relation="RELATED", layer="derived", weight=weight, source="derived")


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    pages_by_node: dict[str, set[str]] = defaultdict(set)
    for page_id, node, data in g.edges(data=True):
        if data.get("relation") == "MENTIONS" and g.nodes[page_id].get("type") == "Page":
            pages_by_node[node].add(page_id)
    for node, page_id, data in g.edges(data=True):
        if data.get("relation") == "MENTIONED_IN" and g.nodes[page_id].get("type") == "Page":
            pages_by_node[node].add(page_id)

    by_type: dict[str, list[str]] = defaultdict(list)
    for node, page_set in pages_by_node.items():
        if len(page_set) >= min_pages:
            by_type[g.nodes[node].get("type", "")].append(node)
    pairs = 0
    for nodes in by_type.values():
        for i, left in enumerate(sorted(nodes)):
            for right in sorted(nodes)[i + 1:]:
                union = pages_by_node[left] | pages_by_node[right]
                score = len(pages_by_node[left] & pages_by_node[right]) / len(union)
                if score >= min_jaccard:
                    for source, target in ((left, right), (right, left)):
                        g.add_edge(source, target, relation="SIMILAR_TO", layer="similar",
                                   weight=round(score, 2), source="similar")
                    pairs += 1
    return pairs


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    # Keep the one-off indexing cost cumulative when a full build resumes after
    # one or more failed pages.  ``llm_layer`` only charges the pages it still
    # needs, so replacing the saved cost with this run's Usage would erase the
    # cost of the already-completed checkpoint.
    done_before: set[str] = set()
    if use_llm and not limit and DONE_FILE.exists():
        try:
            done_before = set(json.loads(DONE_FILE.read_text()))
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        prev = _load_index_costs().get("graph", {})
        if done_before and prev:
            # A checkpoint was present before this run, so its recorded index
            # work belongs to the same full build.  Add only the new Usage.
            for key in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd"):
                stats[key] = round(prev.get(key, 0) + stats[key], 4 if key == "cost_usd" else 1)
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    json_path = config.OUT / "graph.json"
    json_tmp = json_path.with_suffix(".json.tmp")
    json_tmp.write_text(json.dumps(data, ensure_ascii=False))
    os.replace(json_tmp, json_path)
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    graphml_path = config.OUT / "graph.graphml"
    graphml_tmp = graphml_path.with_suffix(".graphml.tmp")
    nx.write_graphml(flat, graphml_tmp)
    os.replace(graphml_tmp, graphml_path)


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
