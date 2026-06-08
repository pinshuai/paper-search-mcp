"""
tests/test_citation_map.py — offline unit tests for the citation map renderer.

These tests do NOT make network requests.  They feed hand-built graph dicts
directly to render_citation_map_html and check the resulting HTML structure.
"""

import os
import tempfile
import unittest

from paper_search_mcp.citation_map import (
    _make_label,
    _node_url,
    _paper_to_node,
    build_citation_map,
    render_citation_map_html,
)
from paper_search_mcp.paper import Paper


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

def _make_paper(
    paper_id="test-001",
    title="Test Paper",
    authors=None,
    year=2020,
    citation_count=100,
    doi="10.1234/test",
    url="https://example.org/test",
    source="semantic",
):
    from datetime import datetime
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=authors or ["Alice Smith", "Bob Jones"],
        abstract="An abstract.",
        doi=doi,
        published_date=datetime(year, 1, 1) if year else None,
        pdf_url="",
        url=url,
        source=source,
        citations=citation_count,
        extra={"year": year},
    )


def _minimal_graph():
    """A small graph with a seed + two references + one citation."""
    return {
        "seed": {
            "id": "seed-001",
            "title": "Influence of Climate on River Flow",
            "authors": ["Mao", "Wang"],
            "year": 2024,
            "citation_count": 50,
            "doi": "10.1234/seed",
            "url": "https://doi.org/10.1234/seed",
            "role": "seed",
        },
        "references": [
            {
                "id": "ref-001",
                "title": "Long-term Streamflow Trends",
                "authors": ["Nathan"],
                "year": 1990,
                "citation_count": 800,
                "doi": "10.5678/ref1",
                "url": "https://doi.org/10.5678/ref1",
                "role": "reference",
            },
            {
                "id": "ref-002",
                "title": "Global Hydrological Regimes",
                "authors": ["Smakhtin", "Davis"],
                "year": 2001,
                "citation_count": 1200,
                "doi": "10.5678/ref2",
                "url": "https://doi.org/10.5678/ref2",
                "role": "reference",
            },
        ],
        "citations": [
            {
                "id": "cit-001",
                "title": "Recent Advances in Streamflow Prediction",
                "authors": ["Song", "Li"],
                "year": 2025,
                "citation_count": 5,
                "doi": "10.5678/cit1",
                "url": "https://doi.org/10.5678/cit1",
                "role": "citation",
            },
        ],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Tests: _paper_to_node
# ──────────────────────────────────────────────────────────────────────────────

class TestPaperToNode(unittest.TestCase):

    def test_year_from_extra(self):
        paper = _make_paper(year=2019)
        paper.published_date = None  # wipe date; year should come from extra
        node = _paper_to_node(paper, "reference")
        self.assertEqual(node["year"], 2019)

    def test_year_fallback_to_published_date(self):
        from datetime import datetime
        paper = _make_paper(year=None)
        paper.extra = {}  # no year in extra
        paper.published_date = datetime(2018, 6, 15)
        node = _paper_to_node(paper, "reference")
        self.assertEqual(node["year"], 2018)

    def test_year_none_when_absent(self):
        paper = _make_paper(year=None)
        paper.extra = {}
        paper.published_date = None
        node = _paper_to_node(paper, "reference")
        self.assertIsNone(node["year"])

    def test_role_preserved(self):
        paper = _make_paper()
        self.assertEqual(_paper_to_node(paper, "seed")["role"], "seed")
        self.assertEqual(_paper_to_node(paper, "citation")["role"], "citation")

    def test_citation_count_non_negative(self):
        paper = _make_paper(citation_count=-5)
        node = _paper_to_node(paper, "reference")
        self.assertEqual(node["citation_count"], 0)


# ──────────────────────────────────────────────────────────────────────────────
# Tests: _make_label
# ──────────────────────────────────────────────────────────────────────────────

class TestMakeLabel(unittest.TestCase):

    def test_lastname_year(self):
        node = {"authors": ["Alice Smith"], "year": 2022}
        self.assertEqual(_make_label(node), "Smith, 2022")

    def test_single_name_author(self):
        node = {"authors": ["Smakhtin"], "year": 2001}
        self.assertEqual(_make_label(node), "Smakhtin, 2001")

    def test_no_authors(self):
        node = {"authors": [], "year": 2005}
        self.assertIn("Unknown", _make_label(node))

    def test_no_year(self):
        node = {"authors": ["Jones"], "year": None}
        label = _make_label(node)
        self.assertIn("Jones", label)


# ──────────────────────────────────────────────────────────────────────────────
# Tests: _node_url
# ──────────────────────────────────────────────────────────────────────────────

class TestNodeUrl(unittest.TestCase):

    def test_prefers_http_url(self):
        node = {"url": "https://example.org/paper", "doi": "10.0/x"}
        self.assertEqual(_node_url(node), "https://example.org/paper")

    def test_falls_back_to_doi(self):
        node = {"url": "", "doi": "10.1234/test"}
        self.assertEqual(_node_url(node), "https://doi.org/10.1234/test")

    def test_empty_when_none(self):
        node = {"url": "", "doi": ""}
        self.assertEqual(_node_url(node), "")


# ──────────────────────────────────────────────────────────────────────────────
# Tests: render_citation_map_html
# ──────────────────────────────────────────────────────────────────────────────

class TestRenderCitationMapHtml(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._out = os.path.join(self._tmpdir, "map.html")

    def test_file_created(self):
        render_citation_map_html(_minimal_graph(), self._out)
        self.assertTrue(os.path.isfile(self._out))

    def test_returns_absolute_path(self):
        result = render_citation_map_html(_minimal_graph(), self._out)
        self.assertTrue(os.path.isabs(result))
        self.assertEqual(result, os.path.abspath(self._out))

    def test_self_contained_no_external_scripts(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        # Must not load scripts from a CDN or any external URL
        self.assertNotIn('<script src="http', content)
        self.assertNotIn('<script src="https://', content)
        self.assertNotIn('<link rel="stylesheet" href="http', content)

    def test_svg_present(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("<svg", content)
        self.assertIn("</svg>", content)

    def test_seed_title_in_output(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("Influence of Climate", content)

    def test_node_labels_present(self):
        # Labels are built by JS from the embedded NODES JSON — the label strings
        # ("Lastname, Year") appear verbatim inside the JSON blob in the <script>.
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("Nathan, 1990", content)
        self.assertIn("Smakhtin, 2001", content)
        self.assertIn("Song, 2025", content)

    def test_circle_radii_scale_with_citations(self):
        """Higher-citation papers should have a larger pre-computed radius in the node data."""
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        # Radii are now pre-computed in Python and stored in the embedded NODES JSON array;
        # canvas rendering uses them directly (not SVG r= attributes).
        import re
        import json
        m = re.search(r'var NODES\s*=\s*(\[.*?\]);', content, re.DOTALL)
        self.assertIsNotNone(m, "NODES JSON array not found in <script>")
        nodes = json.loads(m.group(1))
        radii = [float(n['r']) for n in nodes]
        self.assertGreater(len(radii), 2, "Expected at least 3 node entries")
        self.assertGreater(max(radii), min(radii), "Radii should vary with citation count")

    def test_axes_labels_present(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("MORE RECENTLY PUBLISHED", content)
        self.assertIn("MORE CITATIONS", content)

    def test_legend_sections_present(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("References", content)
        self.assertIn("Citing papers", content)

    def test_dois_as_links(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("doi.org/10.5678/ref1", content)

    def test_javascript_present(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("<script>", content)
        # Tooltip logic
        self.assertIn("tooltip", content)
        # Pan/zoom
        self.assertIn("mousedown", content)
        self.assertIn("wheel", content)

    def test_valid_html_structure(self):
        render_citation_map_html(_minimal_graph(), self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertTrue(content.startswith("<!DOCTYPE html>"))
        self.assertIn("<html", content)
        self.assertIn("</html>", content)

    def test_error_html_no_valid_years(self):
        """A graph with no year data should produce an error page."""
        graph = {
            "seed": {
                "id": "s", "title": "T", "authors": [], "year": None,
                "citation_count": 0, "doi": "", "url": "", "role": "seed",
            },
            "references": [],
            "citations": [],
        }
        render_citation_map_html(graph, self._out)
        content = open(self._out, encoding="utf-8").read()
        self.assertIn("Error", content)

    def test_creates_parent_directory(self):
        nested = os.path.join(self._tmpdir, "sub", "deep", "map.html")
        render_citation_map_html(_minimal_graph(), nested)
        self.assertTrue(os.path.isfile(nested))


# ──────────────────────────────────────────────────────────────────────────────
# Tests: build_citation_map (with a mock searcher)
# ──────────────────────────────────────────────────────────────────────────────

class MockSearcher:
    """Minimal searcher stub — no network calls."""

    def get_paper_details(self, paper_id):
        if paper_id == "missing":
            return None
        return _make_paper(paper_id=paper_id, title="Seed Paper", year=2020, citation_count=200)

    def get_references(self, paper_id, max_results=100):
        return [
            _make_paper(paper_id="ref-A", title="Old Reference", year=1995, citation_count=500),
            _make_paper(paper_id="ref-B", title="Recent Reference", year=2018, citation_count=30),
        ]

    def get_citations(self, paper_id, max_results=100):
        return [
            _make_paper(paper_id="cit-A", title="New Citer", year=2023, citation_count=2),
        ]


class TestBuildCitationMap(unittest.TestCase):

    def setUp(self):
        self.searcher = MockSearcher()

    def test_returns_expected_keys(self):
        graph = build_citation_map(self.searcher, "p123")
        self.assertIn("seed", graph)
        self.assertIn("references", graph)
        self.assertIn("citations", graph)

    def test_seed_role(self):
        graph = build_citation_map(self.searcher, "p123")
        self.assertEqual(graph["seed"]["role"], "seed")

    def test_reference_roles(self):
        graph = build_citation_map(self.searcher, "p123")
        for n in graph["references"]:
            self.assertEqual(n["role"], "reference")

    def test_citation_roles(self):
        graph = build_citation_map(self.searcher, "p123")
        for n in graph["citations"]:
            self.assertEqual(n["role"], "citation")

    def test_no_duplicate_ids(self):
        graph = build_citation_map(self.searcher, "p123")
        all_ids = (
            [graph["seed"]["id"]]
            + [n["id"] for n in graph["references"]]
            + [n["id"] for n in graph["citations"]]
        )
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_raises_on_missing_paper(self):
        with self.assertRaises(ValueError):
            build_citation_map(self.searcher, "missing")

    def test_nodes_without_year_excluded(self):
        """References/citations with year=None should be dropped."""
        class NoYearSearcher(MockSearcher):
            def get_references(self, paper_id, max_results=100):
                p = _make_paper(paper_id="no-year", year=None)
                p.extra = {}
                p.published_date = None
                return [p]

        graph = build_citation_map(NoYearSearcher(), "p123")
        self.assertEqual(len(graph["references"]), 0)


if __name__ == "__main__":
    unittest.main()
