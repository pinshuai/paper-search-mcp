"""
citation_map.py — build and render an interactive literature citation map.

Public API:
  build_citation_map(searcher, paper_id, max_references, max_citations) -> dict
  render_citation_map_html(graph, output_path) -> str

Graph structure returned by build_citation_map:
  {
    "seed":       node,          # the selected paper (dark filled circle)
    "references": [node, ...],   # papers the seed cites  (blue outline)
    "citations":  [node, ...],   # papers that cite the seed (coral outline)
  }

Node structure:
  {
    "id":             str,                   # platform paper ID
    "title":          str,
    "authors":        list[str],
    "year":           int | None,
    "citation_count": int,                   # total citations this paper received
    "doi":            str,
    "url":            str,
    "role":           "seed" | "reference" | "citation",
    "journal":        str,
    "abstract":       str,
    "categories":     list[str],             # OpenAlex concepts / S2 fieldsOfStudy
    "relevance":      float,                 # similarity to seed in [0, 1]
  }

Relevance scoring:
  When the optional ``semantic`` extra (sentence-transformers) is installed,
  each neighbor's ``relevance`` is the cosine similarity between its
  ``title + abstract`` embedding and the seed's.  When the extra is absent (or
  the model cannot be loaded), it falls back to Jaccard similarity over the
  shared ``categories`` tags.  The seed always has ``relevance == 1.0``.

The searcher passed to build_citation_map must implement:
  get_paper_details(paper_id) -> Optional[Paper]
  get_references(paper_id, max_results) -> List[Paper]
  get_citations(paper_id, max_results) -> List[Paper]

Both SemanticSearcher and OpenAlexSearcher satisfy this interface after their
respective additions in semantic.py and openalex.py.
"""

import json
import math
import os
import logging
from typing import Any, Dict, List, Optional

from .paper import Paper

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Relevance-scoring configuration
# ──────────────────────────────────────────────────────────────────────────────

# Amber-ring threshold for each scoring method.  Cosine similarity from MiniLM
# lives in a higher range than Jaccard-over-categories, so they need separate
# calibrated cutoffs.
_RELEVANCE_THRESHOLD: Dict[str, float] = {
    "jaccard":  0.25,
    "semantic": 0.70,
}

# sentence-transformers model used for semantic relevance.
_SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_semantic_model: Any = None  # module-level singleton; loaded lazily


def _get_semantic_model() -> Any:
    """Lazy-load and cache the sentence-transformer model.

    Returns the model on success.  Raises ``ImportError`` when the
    ``sentence-transformers`` package is not installed, or propagates any other
    exception that occurs during model initialisation (e.g. download failure).
    """
    global _semantic_model
    if _semantic_model is None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        _semantic_model = SentenceTransformer(_SEMANTIC_MODEL_NAME)
    return _semantic_model


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def build_citation_map(
    searcher: Any,
    paper_id: str,
    max_references: int = 50,
    max_citations: int = 50,
) -> Dict:
    """
    Fetch a seed paper and its immediate citation neighbourhood.

    Parameters
    ----------
    searcher:
        An instance of SemanticSearcher or OpenAlexSearcher (duck-typed).
    paper_id:
        Platform-appropriate identifier for the seed paper.
    max_references:
        Maximum number of papers the seed cites to fetch.
    max_citations:
        Maximum number of papers that cite the seed to fetch.

    Returns
    -------
    dict
        Graph with keys "seed", "references", "citations".

    Raises
    ------
    ValueError
        If the seed paper cannot be retrieved.
    """
    seed_paper = searcher.get_paper_details(paper_id)
    if seed_paper is None:
        raise ValueError(f"Could not fetch paper: {paper_id!r}")

    seed_node = _paper_to_node(seed_paper, "seed")
    seen_ids: set = {seed_node["id"]}

    ref_papers = searcher.get_references(paper_id, max_results=max_references)
    ref_nodes: List[Dict] = []
    for p in ref_papers:
        node = _paper_to_node(p, "reference")
        if node["id"] not in seen_ids and node["year"] is not None and not _is_data_paper(node):
            seen_ids.add(node["id"])
            ref_nodes.append(node)

    cit_papers = searcher.get_citations(paper_id, max_results=max_citations)
    cit_nodes: List[Dict] = []
    for p in cit_papers:
        node = _paper_to_node(p, "citation")
        if node["id"] not in seen_ids and node["year"] is not None and not _is_data_paper(node):
            seen_ids.add(node["id"])
            cit_nodes.append(node)

    # Drop near-duplicate entries (same paper published as preprint + journal version)
    all_neighbors = _deduplicate_by_title(ref_nodes + cit_nodes)
    kept_ids = {n["id"] for n in all_neighbors}
    ref_nodes = [n for n in ref_nodes if n["id"] in kept_ids]
    cit_nodes = [n for n in cit_nodes if n["id"] in kept_ids]

    # Drop neighbors that appear to be another version of the seed paper itself
    seed_tok = _title_tokens(seed_node)
    seed_year = seed_node.get("year") or 0
    if seed_tok:
        def _is_seed_duplicate(node: Dict) -> bool:
            tok = _title_tokens(node)
            union_len = len(seed_tok | tok)
            sim = len(seed_tok & tok) / union_len if union_len > 0 else 0.0
            return sim >= 0.75 and abs((node.get("year") or 0) - seed_year) <= 3
        ref_nodes = [n for n in ref_nodes if not _is_seed_duplicate(n)]
        cit_nodes = [n for n in cit_nodes if not _is_seed_duplicate(n)]

    # Compute relevance scores for each neighbor relative to the seed.
    # Try semantic (sentence-transformer cosine) first; fall back to Jaccard
    # over category tags when the optional ``[semantic]`` extra is absent or
    # the model cannot be loaded.
    neighbors = ref_nodes + cit_nodes
    try:
        model = _get_semantic_model()
        _relevance_semantic(model, seed_node, neighbors)
        relevance_method = "semantic"
    except Exception as exc:
        logger.info(
            "Semantic relevance unavailable (%s); using category-Jaccard fallback", exc
        )
        _relevance_jaccard(seed_node, neighbors)
        relevance_method = "jaccard"

    seed_node["relevance"] = 1.0  # always override after helper runs

    return {
        "seed": seed_node,
        "references": ref_nodes,
        "citations": cit_nodes,
        "relevance_method": relevance_method,
        "relevance_threshold": _RELEVANCE_THRESHOLD[relevance_method],
    }


def render_citation_map_html(graph: Dict, output_path: str) -> str:
    """
    Write a self-contained HTML citation map to *output_path*.

    The file contains no external network requests — all CSS, JavaScript, and
    SVG are inlined so it works fully offline.

    Returns the absolute path to the written file.
    """
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    html = _build_html(graph)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return os.path.abspath(output_path)


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────


def _relevance_jaccard(seed_node: Dict, neighbors: List[Dict]) -> None:
    """Assign relevance scores using Jaccard similarity over category tags.

    ``relevance`` is |intersection| / |union| of the seed's and each
    neighbor's lowercased ``categories`` set.  When either side has no
    categories the score is ``0.0``.  Mutates each node dict in place.
    """
    seed_concepts = frozenset(c.lower() for c in (seed_node.get("categories") or []))
    for node in neighbors:
        node_concepts = frozenset(c.lower() for c in (node.get("categories") or []))
        if seed_concepts and node_concepts:
            union_len = len(seed_concepts | node_concepts)
            sim = len(seed_concepts & node_concepts) / union_len
        else:
            sim = 0.0
        node["relevance"] = round(sim, 3)


def _relevance_semantic(model: Any, seed_node: Dict, neighbors: List[Dict]) -> None:
    """Assign relevance scores using sentence-transformer cosine similarity.

    Encodes ``title + ". " + abstract`` for the seed and all neighbors in a
    single batch call, then computes cosine similarity of each neighbor against
    the seed.  Scores are clamped to [0, 1] and rounded to 3 decimal places.
    Mutates each node dict in place.
    """
    from sentence_transformers import util as st_util  # noqa: PLC0415

    def _text(node: Dict) -> str:
        title = (node.get("title") or "").strip()
        abstract = (node.get("abstract") or "").strip()
        return f"{title}. {abstract}" if abstract else title

    texts = [_text(seed_node)] + [_text(n) for n in neighbors]
    embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    seed_emb = embeddings[0:1]
    neighbor_embs = embeddings[1:]
    scores = st_util.cos_sim(seed_emb, neighbor_embs)[0]  # shape (len(neighbors),)
    for node, score in zip(neighbors, scores):
        node["relevance"] = round(max(0.0, float(score)), 3)



def _paper_to_node(paper: Paper, role: str) -> Dict:
    """Convert a Paper dataclass instance into a plain dict node."""
    year: Optional[int] = None
    if paper.extra and paper.extra.get("year") is not None:
        try:
            year = int(paper.extra["year"])
        except (ValueError, TypeError):
            pass
    if year is None and paper.published_date is not None:
        year = paper.published_date.year
    return {
        "id": str(paper.paper_id),
        "title": paper.title or "(no title)",
        "authors": list(paper.authors or []),
        "year": year,
        "citation_count": max(0, paper.citations or 0),
        "doi": paper.doi or "",
        "url": paper.url or "",
        "role": role,
        "journal": (paper.extra or {}).get("journal", "") or "",
        "abstract": paper.abstract or "",
        "categories": list(paper.categories or []),
    }


def _make_label(node: Dict) -> str:
    """Return 'Lastname, Year' label for a node."""
    authors = node.get("authors", [])
    year = node.get("year", "")
    if authors:
        name = str(authors[0]).strip()
        lastname = name.split()[-1] if name else name
    else:
        lastname = "Unknown"
    return f"{lastname}, {year}"


def _js_safe_json(obj: Any) -> str:
    """Serialize obj to JSON safe for direct embedding inside a <script> block.

    Raw `<`, `>`, `&` in string values would let a malicious/accidental
    `</script>` in API-sourced text (titles, abstracts) break out of the
    script context.  Unicode escapes are valid JSON and parsed transparently
    by JavaScript, so behaviour is identical.
    """
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _html_esc(s: Any) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _node_url(node: Dict) -> str:
    url = node.get("url", "")
    if url and url.startswith("http"):
        return url
    doi = node.get("doi", "")
    if doi:
        return f"https://doi.org/{doi}"
    return ""


def _error_html(msg: str) -> str:
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"UTF-8\">"
        "<title>Citation Map Error</title></head>"
        f"<body style=\"font-family:Arial;padding:40px;color:#e53e3e\">"
        f"<h2>Citation Map Error</h2><p>{_html_esc(msg)}</p></body></html>"
    )


# Title substrings that strongly indicate a data repository or data-descriptor paper.
# These pass OpenAlex's type:article filter because some data journals are peer-reviewed,
# but the user wants only analysis/methods papers on the citation map.
_DATA_TITLE_SIGNALS: tuple = (
    "gridded dataset",   # "...gridded datasets of daily precipitation..."
    "data descriptor",   # Scientific Data journal format
    " dataset of ",      # "A dataset of monthly streamflow..."
    "data repository",
    "a new dataset",
    "(dataset)",         # parenthetical tag common in data papers
)


def _is_data_paper(node: Dict) -> bool:
    """Return True when the paper title suggests a data repository / descriptor."""
    title_lower = (node.get("title") or "").lower()
    return any(sig in title_lower for sig in _DATA_TITLE_SIGNALS)


def _title_tokens(node: Dict) -> frozenset:
    """Return a frozenset of significant lowercase words from the paper title."""
    _STOP = frozenset(
        ["a", "an", "the", "of", "in", "on", "for", "and", "to", "with",
         "by", "at", "from", "is", "are", "was", "its", "using", "based"]
    )
    words = (node.get("title") or "").lower().split()
    return frozenset(w for w in words if w not in _STOP and len(w) > 1)


def _deduplicate_by_title(nodes: List[Dict]) -> List[Dict]:
    """
    Remove near-duplicate nodes that represent the same paper at different
    stages (e.g. preprint → published version with a one- or two-year gap).

    Two nodes are considered duplicates when they share the same first-author
    lastname, have publication years within 3 years of each other, and their
    title Jaccard similarity exceeds 0.75.  The node with the higher citation
    count survives; ties go to the later year.
    """
    removed: set = set()
    for i in range(len(nodes)):
        if i in removed:
            continue
        ni = nodes[i]
        ni_tok = _title_tokens(ni)
        ni_year = ni.get("year") or 0
        ni_authors = ni.get("authors") or []
        ni_last = ni_authors[0].split()[-1].lower() if ni_authors else ""

        for j in range(i + 1, len(nodes)):
            if j in removed:
                continue
            nj = nodes[j]

            # First-author lastname must match
            nj_authors = nj.get("authors") or []
            nj_last = nj_authors[0].split()[-1].lower() if nj_authors else ""
            if ni_last and nj_last and ni_last != nj_last:
                continue

            # Publication years must be close
            nj_year = nj.get("year") or 0
            if abs(ni_year - nj_year) > 3:
                continue

            # Jaccard title similarity
            nj_tok = _title_tokens(nj)
            union_len = len(ni_tok | nj_tok)
            sim = len(ni_tok & nj_tok) / union_len if union_len > 0 else 0.0
            if sim < 0.75:
                continue

            # Duplicate detected — drop the lower-cited one (later year wins ties)
            ni_cit = ni.get("citation_count", 0)
            nj_cit = nj.get("citation_count", 0)
            if nj_cit > ni_cit or (nj_cit == ni_cit and nj_year > ni_year):
                removed.add(i)
                break   # ni is gone; no point comparing it further
            else:
                removed.add(j)

    return [n for idx, n in enumerate(nodes) if idx not in removed]


def _build_html(graph: Dict) -> str:  # noqa: C901 — long but linear
    """
    Render the citation graph as a self-contained HTML page with a Canvas-based
    semantic-zoom visualization.

    Semantic zoom keeps node radii and label fonts constant in screen pixels while
    spreading node positions on zoom, so zooming in reveals detail rather than just
    enlarging existing clutter.

    Layout choices (per user preferences):
    - X axis: ordinal/rank year scale — each unique year gets an equal-width slot,
      collapsing empty year-gaps so old outliers don't squash the recent cluster.
    - Y axis: log10 citation scale — separates low-citation recent papers vertically.
    - Radius: sqrt(citations), clamped to [6, 34] px, constant in screen space.
    - Labels: greedy declutter — seed always shown, then most-cited first; reveal more
      labels as zoom spreads nodes apart. Hovered node's label always on top.
    """
    seed = graph.get("seed") or {}
    ref_nodes: List[Dict] = graph.get("references", [])
    cit_nodes: List[Dict] = graph.get("citations", [])
    relevance_method: str = graph.get("relevance_method", "jaccard")
    relevance_threshold: float = graph.get(
        "relevance_threshold", _RELEVANCE_THRESHOLD.get(relevance_method, 0.25)
    )
    all_nodes = [seed] + ref_nodes + cit_nodes

    # Only nodes with a valid publication year can be plotted
    plottable = [
        n for n in all_nodes
        if n.get("year") and isinstance(n.get("year"), int) and n["year"] > 1000
    ]

    if not plottable:
        return _error_html(
            "No papers with valid publication years could be plotted. "
            "The seed paper or its neighbours may lack year metadata."
        )

    # Ensure the seed appears even if its year was absent (place at median year)
    if seed and seed.get("id") and seed not in plottable:
        neighbor_years = [n["year"] for n in plottable if n.get("year")]
        if neighbor_years:
            seed = dict(seed)
            seed["year"] = int(sorted(neighbor_years)[len(neighbor_years) // 2])
            plottable.insert(0, seed)

    # ── Ordinal year scale ────────────────────────────────────────────────────
    unique_years = sorted(set(n["year"] for n in plottable))
    n_years = len(unique_years)
    year_rank = {y: i for i, y in enumerate(unique_years)}

    # Group nodes by year for within-slot horizontal spread
    nodes_by_year: Dict[int, List[Dict]] = {}
    for n in plottable:
        nodes_by_year.setdefault(n["year"], []).append(n)

    # ── Citation stats ────────────────────────────────────────────────────────
    max_cit = max(n["citation_count"] for n in plottable)
    max_sqrt_cit = math.sqrt(max(max_cit, 1))
    log_max = math.log10(1 + max(max_cit, 1))

    # ── Compute base positions in 800×800 virtual space ───────────────────────
    # JS maps these to screen coords via: screen_x = bx * k + tx
    BASE = 800.0

    for year, nodes_in_yr in nodes_by_year.items():
        nodes_in_yr.sort(key=lambda n: -n["citation_count"])
        slot = year_rank[year]
        slot_w = BASE / n_years
        cx = (slot + 0.5) * slot_w
        n_in_slot = len(nodes_in_yr)
        for i, n in enumerate(nodes_in_yr):
            # Spread nodes within slot (most-cited centered)
            jitter = (
                0.0
                if n_in_slot == 1
                else (i - (n_in_slot - 1) / 2.0) * (slot_w * 0.55) / n_in_slot
            )
            n["_bx"] = cx + jitter
            # Y: log scale, flipped so high-citation → top (small y)
            log_val = math.log10(1 + n["citation_count"]) / log_max if log_max > 0 else 0.0
            n["_by"] = BASE * (0.85 - log_val * 0.70)
            # Radius constant in screen px (not scaled by zoom)
            r_val = math.sqrt(max(n["citation_count"], 0)) / max_sqrt_cit
            n["_r"] = round(6.0 + 28.0 * r_val, 1)

    # ── Build JS data ─────────────────────────────────────────────────────────
    seed_id = seed.get("id", "")
    js_nodes: List[Dict] = []
    seed_idx = 0
    for i, n in enumerate(plottable):
        role = n.get("role", "reference")
        if role == "seed":
            fill, stroke, lc = "#4a5568", "#2d3748", "#2d3748"
            seed_idx = i
        elif role == "reference":
            fill, stroke, lc = "rgba(255,255,255,0.92)", "#2f6fed", "#2b4acb"
        else:
            fill, stroke, lc = "rgba(255,255,255,0.92)", "#e8735a", "#c05621"
        js_nodes.append({
            "id": n["id"],
            "title": n["title"],
            "authors": n.get("authors", []),
            "year": n["year"],
            "citation_count": n["citation_count"],
            "role": role,
            "bx": round(n["_bx"], 2),
            "by": round(n["_by"], 2),
            "r": n["_r"],
            "fill": fill,
            "stroke": stroke,
            "lc": lc,
            "label": _make_label(n),
            "url": _node_url(n),
            "journal": n.get("journal", ""),
            "abstract": n.get("abstract", ""),
            "relevance": n.get("relevance", 0.0),
            "highlighted": bool(n.get("highlighted", False)),
        })

    js_edges: List[Dict] = []
    for i, nd in enumerate(js_nodes):
        if i != seed_idx:
            edge_color = "#90cdf4" if nd["role"] == "reference" else "#fbb6ce"
            js_edges.append({"s": seed_idx, "d": i, "c": edge_color})

    # Year axis ticks: at most 10, evenly spaced, always include last year
    step = max(1, n_years // 10)
    tick_indices = list(range(0, n_years, step))
    if (n_years - 1) not in tick_indices:
        tick_indices.append(n_years - 1)
    js_ticks = [
        {"bx": round((idx + 0.5) * BASE / n_years, 2), "y": unique_years[idx]}
        for idx in tick_indices
    ]

    nodes_json = _js_safe_json(js_nodes)
    edges_json = _js_safe_json(js_edges)
    ticks_json = _js_safe_json(js_ticks)

    # ── Header / legend ───────────────────────────────────────────────────────
    source_label = "OpenAlex" if seed_id.startswith("W") else "Semantic Scholar"
    header_title = _html_esc((seed.get("title") or "Unknown")[:100])
    seed_title_short = _html_esc(
        (seed.get("title") or "")[:50]
        + ("..." if len(seed.get("title", "")) > 50 else "")
    )
    legend_html = f"""    <div id="legend">
      <div class="item">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="9" fill="#4a5568"/>
        </svg>
        <span>Seed: {seed_title_short}</span>
      </div>
      <div class="item">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="9" fill="white" stroke="#2f6fed" stroke-width="2.5"/>
        </svg>
        <span>References ({len(ref_nodes)} shown)</span>
      </div>
      <div class="item">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="9" fill="white" stroke="#e8735a" stroke-width="2.5"/>
        </svg>
        <span>Citing papers ({len(cit_nodes)} shown)</span>
      </div>
      <div class="item">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="8" fill="white" stroke="#e2e8f0" stroke-width="1.5"/>
          <circle cx="12" cy="12" r="11" fill="none" stroke="#f6ad55" stroke-width="2"/>
        </svg>
        <span>Highly relevant ({relevance_method}, &ge;{relevance_threshold})</span>
      </div>
      <div class="item" id="legend-highlighted" style="display:none">
        <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="7" fill="white" stroke="#e2e8f0" stroke-width="1.5"/>
          <circle cx="12" cy="12" r="11.5" fill="none" stroke="#38b2ac" stroke-width="2.5"/>
        </svg>
        <span>Modeling approach</span>
      </div>
    </div>"""

    # ── Assemble HTML ({{ }} = literal { } in f-string) ──────────────────────
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Citation Map</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: #f0f2f5; font-family: Arial, sans-serif; height: 100vh; display: flex; flex-direction: column; }}
#header {{ padding: 10px 18px; background: white; border-bottom: 1px solid #e2e8f0; flex-shrink: 0; }}
#header h2 {{ font-size: 14px; color: #2d3748; font-weight: 600; }}
#header p  {{ font-size: 11px; color: #718096; margin-top: 3px; }}
#map-container {{ flex: 1; position: relative; overflow: hidden; }}
#citation-canvas {{ display: block; cursor: default; }}
#tooltip {{
  position: fixed; display: none;
  background: rgba(26,32,44,0.93); color: #e2e8f0;
  padding: 8px 12px; border-radius: 6px;
  font-size: 12px; max-width: 420px; max-height: 70vh;
  overflow-y: auto; line-height: 1.5;
  pointer-events: none; z-index: 9999;
}}
#tooltip strong {{ color: white; font-size: 13px; display: block; margin-bottom: 2px; }}
#legend {{
  position: absolute; top: 14px; right: 14px;
  background: rgba(255,255,255,0.96); border: 1px solid #e2e8f0;
  border-radius: 8px; padding: 10px 14px; font-size: 12px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}}
#legend .item {{ display: flex; align-items: center; margin-bottom: 5px; color: #4a5568; }}
#legend .item:last-child {{ margin-bottom: 0; }}
#legend .item svg {{ width: 20px; height: 20px; margin-right: 7px; flex-shrink: 0; }}
#controls {{
  position: absolute; bottom: 14px; right: 14px;
  display: flex; flex-direction: column; gap: 4px;
}}
#controls button {{
  width: 28px; height: 28px; border: 1px solid #e2e8f0;
  background: white; border-radius: 5px; cursor: pointer;
  font-size: 15px; color: #4a5568;
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}}
#controls button:hover {{ background: #edf2f7; }}
#info-panel {{
  display: none; position: fixed; bottom: 20px; left: 20px;
  background: white; border: 1px solid #e2e8f0; border-radius: 10px;
  padding: 14px 16px; max-width: 380px; max-height: 60vh; overflow-y: auto;
  box-shadow: 0 4px 16px rgba(0,0,0,0.13); z-index: 9998; font-size: 13px;
  line-height: 1.5; color: #2d3748;
}}
#info-panel .ip-title {{ font-weight: 700; font-size: 14px; margin-bottom: 4px; color: #1a202c; }}
#info-panel .ip-meta  {{ font-size: 12px; color: #718096; margin-bottom: 8px; }}
#info-panel .ip-abstract {{ font-size: 12px; color: #4a5568; margin-bottom: 10px; line-height: 1.45; }}
#info-panel .ip-link {{
  display: inline-block; padding: 5px 12px;
  background: #2f6fed; color: white; border-radius: 5px;
  text-decoration: none; font-size: 12px; font-weight: 600;
}}
#info-panel .ip-link:hover {{ background: #2458c8; }}
#info-panel .ip-close {{
  position: absolute; top: 8px; right: 10px;
  background: none; border: none; font-size: 16px; cursor: pointer;
  color: #a0aec0; line-height: 1;
}}
#info-panel .ip-close:hover {{ color: #4a5568; }}
</style>
</head>
<body>
<div id="header">
  <h2>{header_title}</h2>
  <p>{len(ref_nodes)} references &bull; {len(cit_nodes)} citing papers &bull; {len(plottable)} nodes total &bull; {source_label}</p>
</div>
<div id="map-container">
  <canvas id="citation-canvas"></canvas>
{legend_html}
  <div id="controls">
    <button id="btn-zi" title="Zoom in">+</button>
    <button id="btn-zo" title="Zoom out">&#x2212;</button>
    <button id="btn-rs" title="Reset view">&#8635;</button>
  </div>
  <div id="tooltip"></div>
  <div id="info-panel">
    <button class="ip-close" id="ip-close-btn" title="Close">&#10005;</button>
    <div class="ip-title" id="ip-title"></div>
    <div class="ip-meta" id="ip-meta"></div>
    <div class="ip-abstract" id="ip-abstract"></div>
    <a class="ip-link" id="ip-link" href="#" target="_blank" rel="noopener noreferrer">Open paper &#8599;</a>
  </div>
</div>
<script>
(function () {{
  var NODES = {nodes_json};
  var EDGES = {edges_json};
  var TICKS = {ticks_json};
  var BASE = {BASE};
  var SEED_IDX = {seed_idx};
  var RELEVANCE_THRESHOLD = {relevance_threshold};

  if (NODES.some(function(n) {{ return n.highlighted; }})) {{
    document.getElementById('legend-highlighted').style.display = 'flex';
  }}

  var canvas = document.getElementById('citation-canvas');
  var ctx = canvas.getContext('2d');
  var tooltip = document.getElementById('tooltip');
  var W = 0, H = 0;
  // Semantic-zoom transform: screen_pos = base_pos * k + t
  var k = 1, tx = 0, ty = 0;
  var hoveredIdx = -1;
  var isPanning = false;
  var panStart = {{cx: 0, cy: 0, tx0: 0, ty0: 0}};

  function scx(bx) {{ return bx * k + tx; }}
  function scy(by) {{ return by * k + ty; }}

  // Fit all nodes into the canvas with padding
  function fitAll() {{
    var PAD = 60;
    var kx = (W - 2 * PAD) / BASE;
    var ky = (H - 2 * PAD) / BASE;
    k = Math.min(kx, ky);
    tx = (W - BASE * k) / 2;
    ty = (H - BASE * k) / 2;
    render();
  }}

  function escHtml(s) {{
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }}

  // ── Main render (called on every zoom/pan/hover change) ──────────────────
  function render() {{
    ctx.clearRect(0, 0, W, H);
    drawEdges();
    // Non-seed nodes first, seed on top
    for (var i = 0; i < NODES.length; i++) {{
      if (i !== SEED_IDX) drawNode(i);
    }}
    drawNode(SEED_IDX);
    drawLabels();
    drawAxis();
  }}

  function drawEdges() {{
    for (var i = 0; i < EDGES.length; i++) {{
      var e = EDGES[i];
      var src = NODES[e.s], dst = NODES[e.d];
      var x0 = scx(src.bx), y0 = scy(src.by);
      var x1 = scx(dst.bx), y1 = scy(dst.by);
      var isHov = hoveredIdx !== -1 && (e.s === hoveredIdx || e.d === hoveredIdx);
      var dim   = hoveredIdx !== -1 && !isHov;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.bezierCurveTo(x0, (y0 + y1) / 2, x1, (y0 + y1) / 2, x1, y1);
      ctx.strokeStyle = e.c;
      ctx.globalAlpha = dim ? 0.07 : (isHov ? 0.90 : 0.45);
      ctx.lineWidth   = isHov ? 2.5 : 1.5;
      ctx.stroke();
    }}
    ctx.globalAlpha = 1.0;
  }}

  function drawNode(i) {{
    var n = NODES[i];
    var cx = scx(n.bx), cy = scy(n.by);
    // Teal ring for user-highlighted papers (outermost, so it stacks over amber)
    if (n.highlighted) {{
      ctx.beginPath();
      ctx.arc(cx, cy, n.r + 9, 0, Math.PI * 2);
      ctx.strokeStyle = '#38b2ac';
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }}
    // Amber ring for highly-relevant papers (threshold injected from Python)
    if (n.relevance >= RELEVANCE_THRESHOLD && n.role !== 'seed') {{
      ctx.beginPath();
      ctx.arc(cx, cy, n.r + 4, 0, Math.PI * 2);
      ctx.strokeStyle = '#f6ad55';
      ctx.lineWidth = 2;
      ctx.stroke();
    }}
    ctx.beginPath();
    ctx.arc(cx, cy, n.r, 0, Math.PI * 2);
    ctx.fillStyle = n.fill;
    ctx.fill();
    ctx.strokeStyle = n.stroke;
    ctx.lineWidth = (i === hoveredIdx) ? 3.5 : (n.role === 'seed' ? 2.5 : 2.0);
    ctx.stroke();
  }}

  // Greedy label placement: seed always shown, then most-cited first.
  // Each frame: as zoom spreads nodes apart, fewer boxes collide → more labels appear.
  function drawLabels() {{
    var order = NODES.map(function (_, i) {{ return i; }});
    order.sort(function (a, b) {{
      if (a === SEED_IDX) return -1;
      if (b === SEED_IDX) return 1;
      return NODES[b].citation_count - NODES[a].citation_count;
    }});

    var placed = [];
    ctx.textAlign = 'center';

    for (var si = 0; si < order.length; si++) {{
      var i = order[si];
      if (i === hoveredIdx) continue;   // drawn last, always on top
      var n = NODES[i];
      if (!n.label) continue;
      var cx = scx(n.bx), cy = scy(n.by);
      var lx = cx, ly = cy + n.r + 13;
      var lw = n.label.length * 6.3 + 4, lh = 14;
      var box = [lx - lw / 2, ly - lh, lx + lw / 2, ly + 2];

      var ok = (i === SEED_IDX) || !placed.some(function (b) {{
        return !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]);
      }});
      if (ok) {{
        placed.push(box);
        ctx.font = (i === SEED_IDX) ? 'bold 12px Arial,sans-serif' : '11px Arial,sans-serif';
        ctx.fillStyle = n.lc;
        ctx.fillText(n.label, lx, ly);
      }}
    }}

    // Hovered label always drawn on top regardless of collisions
    if (hoveredIdx >= 0 && hoveredIdx < NODES.length) {{
      var hn = NODES[hoveredIdx];
      ctx.font = 'bold 12px Arial,sans-serif';
      ctx.fillStyle = '#1a202c';
      ctx.textAlign = 'center';
      ctx.fillText(hn.label, scx(hn.bx), scy(hn.by) + hn.r + 13);
    }}
  }}

  function drawAxis() {{
    ctx.save();
    ctx.font = '11px Arial,sans-serif';
    ctx.fillStyle = '#aaa';
    ctx.textAlign = 'center';
    ctx.fillText('MORE RECENTLY PUBLISHED', W / 2, H - 10);
    ctx.save();
    ctx.translate(15, H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('MORE CITATIONS', 0, 0);
    ctx.restore();
    // Year tick labels below nodes
    ctx.font = '10px Arial,sans-serif';
    ctx.fillStyle = '#bbb';
    var tickY = H - 26;
    for (var i = 0; i < TICKS.length; i++) {{
      var tickX = scx(TICKS[i].bx);
      if (tickX >= 30 && tickX <= W - 30) {{
        ctx.textAlign = 'center';
        ctx.fillText(TICKS[i].y, tickX, tickY);
      }}
    }}
    ctx.restore();
  }}

  function hitTest(mx, my) {{
    // Check seed first (rendered on top), then remaining in reverse order
    var n0 = NODES[SEED_IDX];
    var dx0 = mx - scx(n0.bx), dy0 = my - scy(n0.by);
    if (dx0 * dx0 + dy0 * dy0 <= n0.r * n0.r) return SEED_IDX;
    for (var i = NODES.length - 1; i >= 0; i--) {{
      if (i === SEED_IDX) continue;
      var n = NODES[i];
      var dx = mx - scx(n.bx), dy = my - scy(n.by);
      if (dx * dx + dy * dy <= n.r * n.r) return i;
    }}
    return -1;
  }}

  // ── Wheel: semantic zoom centred on cursor ───────────────────────────────
  canvas.addEventListener('wheel', function (e) {{
    e.preventDefault();
    var f = e.deltaY > 0 ? 0.89 : 1.12;
    var rect = canvas.getBoundingClientRect();
    var mx = e.clientX - rect.left, my = e.clientY - rect.top;
    tx = mx - (mx - tx) * f;
    ty = my - (my - ty) * f;
    k *= f;
    render();
  }}, {{passive: false}});

  // ── Pan (only when not clicking a node) ─────────────────────────────────
  canvas.addEventListener('mousedown', function (e) {{
    var rect = canvas.getBoundingClientRect();
    if (hitTest(e.clientX - rect.left, e.clientY - rect.top) >= 0) return;
    e.preventDefault();
    isPanning = true;
    panStart = {{cx: e.clientX, cy: e.clientY, tx0: tx, ty0: ty}};
    canvas.style.cursor = 'grabbing';
  }});

  window.addEventListener('mousemove', function (e) {{
    if (isPanning) {{
      tx = panStart.tx0 + (e.clientX - panStart.cx);
      ty = panStart.ty0 + (e.clientY - panStart.cy);
      render();
      return;
    }}
    var rect = canvas.getBoundingClientRect();
    var idx = hitTest(e.clientX - rect.left, e.clientY - rect.top);
    if (idx !== hoveredIdx) {{
      hoveredIdx = idx;
      canvas.style.cursor = idx >= 0 ? 'pointer' : 'default';
      render();
    }}
    if (idx >= 0) {{
      var n = NODES[idx];
      var au = n.authors.slice(0, 3).join(', ');
      if (n.authors.length > 3) au += ' et al.';
      var meta = n.year + (n.journal ? ' &bull; <em>' + escHtml(n.journal) + '</em>' : '') +
        ' &bull; ' + n.citation_count + ' citation' + (n.citation_count !== 1 ? 's' : '');
      var abstr = '';
      if (n.abstract) {{
        abstr = '<div style="margin-top:5px;font-size:11px;color:#a0aec0;line-height:1.4">' +
          escHtml(n.abstract) + '</div>';
      }}
      tooltip.innerHTML =
        '<strong>' + escHtml(n.title) + '</strong>' +
        escHtml(au) + '<br>' + meta + abstr;
      tooltip.style.display = 'block';
      tooltip.style.left = (e.pageX + 14) + 'px';
      tooltip.style.top  = (e.pageY - 38) + 'px';
    }} else {{
      tooltip.style.display = 'none';
    }}
  }});

  window.addEventListener('mouseup', function () {{
    isPanning = false;
    canvas.style.cursor = hoveredIdx >= 0 ? 'pointer' : 'default';
  }});

  var infoPanel  = document.getElementById('info-panel');
  var ipTitle    = document.getElementById('ip-title');
  var ipMeta     = document.getElementById('ip-meta');
  var ipAbstract = document.getElementById('ip-abstract');
  var ipLink     = document.getElementById('ip-link');
  document.getElementById('ip-close-btn').addEventListener('click', function () {{
    infoPanel.style.display = 'none';
  }});

  canvas.addEventListener('click', function (e) {{
    var rect = canvas.getBoundingClientRect();
    var idx = hitTest(e.clientX - rect.left, e.clientY - rect.top);
    if (idx < 0) {{ infoPanel.style.display = 'none'; return; }}
    var n = NODES[idx];
    var au = n.authors.slice(0, 5).join(', ');
    if (n.authors.length > 5) au += ' et al.';
    var metaParts = [];
    if (n.year) metaParts.push(n.year);
    if (n.journal) metaParts.push('• ' + n.journal);
    metaParts.push('• ' + n.citation_count + ' citation' + (n.citation_count !== 1 ? 's' : ''));
    ipTitle.textContent = n.title;
    ipMeta.innerHTML = escHtml(au) + '<br>' + escHtml(metaParts.join(' '));
    ipAbstract.textContent = n.abstract ? n.abstract.slice(0, 300) + (n.abstract.length > 300 ? '…' : '') : '';
    ipAbstract.style.display = n.abstract ? 'block' : 'none';
    if (n.url) {{
      ipLink.href = n.url;
      ipLink.style.display = 'inline-block';
      window.open(n.url, '_blank', 'noopener,noreferrer');
    }} else {{
      ipLink.style.display = 'none';
    }}
    infoPanel.style.display = 'block';
  }});

  // ── Button controls ──────────────────────────────────────────────────────
  document.getElementById('btn-zi').addEventListener('click', function () {{
    var f = 1.25, cx = W / 2, cy = H / 2;
    tx = cx - (cx - tx) * f; ty = cy - (cy - ty) * f; k *= f; render();
  }});
  document.getElementById('btn-zo').addEventListener('click', function () {{
    var f = 0.8, cx = W / 2, cy = H / 2;
    tx = cx - (cx - tx) * f; ty = cy - (cy - ty) * f; k *= f; render();
  }});
  document.getElementById('btn-rs').addEventListener('click', fitAll);

  // ── Initialise ───────────────────────────────────────────────────────────
  function init() {{
    var c = canvas.parentElement;
    W = canvas.width  = Math.max(c.clientWidth,  400);
    H = canvas.height = Math.max(c.clientHeight, 300);
    fitAll();
  }}

  if (typeof ResizeObserver !== 'undefined') {{
    new ResizeObserver(function () {{
      var c = canvas.parentElement;
      var nw = Math.max(c.clientWidth, 400), nh = Math.max(c.clientHeight, 300);
      if (nw !== W || nh !== H) {{ W = canvas.width = nw; H = canvas.height = nh; render(); }}
    }}).observe(canvas.parentElement);
  }}

  init();
}})();
</script>
</body>
</html>"""
    return html
