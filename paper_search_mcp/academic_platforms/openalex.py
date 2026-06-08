from typing import List, Optional
from datetime import datetime
import requests
import logging
from ..paper import Paper
from .base import PaperSource
from ..utils import extract_doi

logger = logging.getLogger(__name__)


class OpenAlexSearcher(PaperSource):
    """OpenAlex paper search implementation"""

    BASE_URL = "https://api.openalex.org/works"

    def __init__(self):
        self.session = requests.Session()
        # OpenAlex encourages providing an email in User-Agent for the "polite pool"
        self.session.headers.update(
            {"User-Agent": "paper-search-mcp/1.0 (mailto:openags@example.com)"}
        )

    def _reconstruct_abstract(self, inverted_index: dict) -> str:
        """
        OpenAlex provides abstracts as an inverted index to save space.
        This function reconstructs the original abstract text.
        """
        if not inverted_index:
            return ""
        try:
            word_positions = []
            for word, positions in inverted_index.items():
                for pos in positions:
                    word_positions.append((pos, word))
            # Sort by position
            word_positions.sort(key=lambda x: x[0])
            return " ".join([word for _, word in word_positions])
        except Exception as e:
            logger.warning(f"Error reconstructing OpenAlex abstract: {e}")
            return ""

    def _parse_work(self, item: dict) -> Optional[Paper]:
        """
        Parse a single OpenAlex work object into a Paper.

        Stores the integer publication year in Paper.extra["year"] so callers
        can reliably obtain a year even when the full publication_date is absent.
        """
        try:
            paper_id = item.get("id", "").replace("https://openalex.org/", "")
            title = item.get("title")
            if not title:
                return None

            authors = [
                author.get("author", {}).get("display_name", "")
                for author in item.get("authorships", [])
                if author.get("author", {}).get("display_name")
            ]

            abstract = self._reconstruct_abstract(item.get("abstract_inverted_index"))

            doi = item.get("doi", "")
            if doi:
                doi = doi.replace("https://doi.org/", "")
            if not doi and abstract:
                doi = extract_doi(abstract)

            url = ""
            pdf_url = ""
            primary_location = item.get("primary_location")
            if primary_location:
                url = primary_location.get("landing_page_url", "") or ""
                pdf_url = primary_location.get("pdf_url", "") or ""
            if not url:
                url = item.get("id", "")
            open_access = item.get("open_access") or {}
            if not pdf_url and open_access.get("is_oa"):
                pdf_url = open_access.get("oa_url", "") or ""

            pub_date_str = item.get("publication_date")
            published_date = None
            if pub_date_str:
                try:
                    published_date = datetime.strptime(pub_date_str, "%Y-%m-%d")
                except ValueError:
                    pass

            concepts = [
                concept.get("display_name")
                for concept in item.get("concepts", [])
                if concept.get("display_name")
            ]

            return Paper(
                paper_id=paper_id,
                title=title,
                authors=authors,
                abstract=abstract,
                url=url,
                pdf_url=pdf_url or "",
                published_date=published_date,
                source="openalex",
                categories=concepts[:5],
                doi=doi,
                citations=item.get("cited_by_count", 0),
                extra={
                    "year": item.get("publication_year"),
                    "journal": (
                        ((item.get("primary_location") or {}).get("source") or {})
                        .get("display_name", "") or ""
                    ),
                },
            )
        except Exception as e:
            logger.warning(f"Failed to parse OpenAlex work: {e}")
            return None

    def _normalize_id(self, paper_id: str) -> str:
        """
        Normalize a paper identifier to an OpenAlex API path segment.

        Accepts:
        - OpenAlex ID:   "W2741809807"  → "W2741809807"
        - Full OA URL:   "https://openalex.org/W..."  → stripped W-id
        - DOI (bare):    "10.1234/foo"  → "https://doi.org/10.1234/foo"
        - DOI (full URL): "https://doi.org/..." → returned as-is
        """
        if paper_id.startswith("https://openalex.org/"):
            return paper_id.replace("https://openalex.org/", "")
        if paper_id.startswith("https://doi.org/"):
            return paper_id
        if paper_id.startswith("10."):
            return f"https://doi.org/{paper_id}"
        return paper_id

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        """
        Search OpenAlex works. Uses the 'search' filter.

        Args:
            query: Search query string
            max_results: Maximum results to return (natively max 200 per page)

        Returns:
            List[Paper]: List of found papers with metadata.
        """
        papers = []

        try:
            params = {
                "search": query,
                "per_page": min(max_results, 200),
            }

            response = self.session.get(self.BASE_URL, params=params, timeout=30)

            if response.status_code != 200:
                logger.error(f"OpenAlex search failed with status {response.status_code}")
                return papers

            data = response.json()
            results = data.get("results", [])

            for item in results:
                if len(papers) >= max_results:
                    break
                paper = self._parse_work(item)
                if paper:
                    papers.append(paper)

        except Exception as e:
            logger.error(f"OpenAlex search error: {e}")

        return papers

    def get_paper_details(self, paper_id: str) -> Optional[Paper]:
        """
        Fetch metadata for a single OpenAlex work.

        Args:
            paper_id: OpenAlex ID ("W2741809807"), bare DOI ("10.1234/foo"),
                      full DOI URL, or full OpenAlex URL.

        Returns:
            Paper or None if not found.
        """
        try:
            work_path = self._normalize_id(paper_id)
            response = self.session.get(
                f"{self.BASE_URL}/{work_path}", timeout=30
            )
            if response.status_code != 200:
                logger.error(f"OpenAlex paper fetch failed with status {response.status_code}")
                return None
            return self._parse_work(response.json())
        except Exception as e:
            logger.error(f"OpenAlex get_paper_details error for {paper_id}: {e}")
            return None

    def get_references(
        self,
        paper_id: str,
        max_results: int = 100,
        work_type: Optional[str] = "article",
        language: Optional[str] = "en",
    ) -> List[Paper]:
        """
        Fetch papers referenced by the given work (what this paper cites).

        OpenAlex stores referenced works as a flat list of IDs on the work object.
        They are batch-fetched in chunks of up to 50 using the pipe-OR filter syntax.

        Args:
            paper_id: OpenAlex ID, bare DOI, or full URL.
            max_results: Maximum number of referenced papers to return.
            work_type: OpenAlex work type to filter by (default "article" = journal
                papers only; set to None to include all types).
            language: ISO 639-1 language code to filter by (default "en" = English
                only; set to None to include all languages).

        Returns:
            List[Paper]: Referenced papers matching the type/language filters.
        """
        papers: List[Paper] = []
        try:
            work_path = self._normalize_id(paper_id)
            resp = self.session.get(
                f"{self.BASE_URL}/{work_path}",
                params={"select": "referenced_works"},
                timeout=30,
            )
            if resp.status_code != 200:
                logger.error(f"OpenAlex references fetch failed: {resp.status_code}")
                return papers

            ref_urls = resp.json().get("referenced_works", []) or []
            # Fetch more IDs than needed so filtering still yields max_results items
            fetch_limit = min(len(ref_urls), max(max_results * 3, 150))
            wids = [
                u.replace("https://openalex.org/", "")
                for u in ref_urls
                if u
            ][:fetch_limit]

            _BATCH = 50
            _SELECT = (
                "id,title,publication_year,publication_date,doi,"
                "authorships,cited_by_count,primary_location,open_access,concepts,"
                "abstract_inverted_index"
            )
            for i in range(0, len(wids), _BATCH):
                if len(papers) >= max_results:
                    break
                chunk = wids[i : i + _BATCH]
                filter_parts = [f"ids.openalex:{'|'.join(chunk)}"]
                if work_type:
                    filter_parts.append(f"type:{work_type}")
                if language:
                    filter_parts.append(f"language:{language}")
                batch_resp = self.session.get(
                    self.BASE_URL,
                    params={
                        "filter": ",".join(filter_parts),
                        "per_page": len(chunk),
                        "select": _SELECT,
                    },
                    timeout=30,
                )
                if batch_resp.status_code != 200:
                    logger.warning(f"OpenAlex batch fetch failed: {batch_resp.status_code}")
                    continue
                for item in batch_resp.json().get("results", []):
                    if len(papers) >= max_results:
                        break
                    paper = self._parse_work(item)
                    if paper:
                        papers.append(paper)

        except Exception as e:
            logger.error(f"OpenAlex get_references error for {paper_id}: {e}")
        return papers

    def get_citations(
        self,
        paper_id: str,
        max_results: int = 100,
        work_type: Optional[str] = "article",
        language: Optional[str] = "en",
    ) -> List[Paper]:
        """
        Fetch papers that cite the given work.

        Uses the OpenAlex ``cites:{id}`` filter, sorted by citation count descending
        so the most influential citing papers appear first.

        Args:
            paper_id: OpenAlex ID, bare DOI, or full URL.
            max_results: Maximum number of citing papers to return.
            work_type: OpenAlex work type to filter by (default "article" = journal
                papers only; set to None to include all types).
            language: ISO 639-1 language code to filter by (default "en" = English
                only; set to None to include all languages).

        Returns:
            List[Paper]: Citing journal papers in English, sorted by citation count.
        """
        papers: List[Paper] = []
        try:
            work_path = self._normalize_id(paper_id)

            # The cites filter requires a bare W-id; resolve DOIs first.
            if work_path.startswith("https://doi.org/"):
                resolve_resp = self.session.get(
                    f"{self.BASE_URL}/{work_path}",
                    params={"select": "id"},
                    timeout=30,
                )
                if resolve_resp.status_code != 200:
                    logger.error(f"OpenAlex ID resolution failed: {resolve_resp.status_code}")
                    return papers
                openalex_id = resolve_resp.json().get("id", "").replace("https://openalex.org/", "")
            else:
                openalex_id = work_path

            filter_parts = [f"cites:{openalex_id}"]
            if work_type:
                filter_parts.append(f"type:{work_type}")
            if language:
                filter_parts.append(f"language:{language}")

            _SELECT = (
                "id,title,publication_year,publication_date,doi,"
                "authorships,cited_by_count,primary_location,open_access,concepts,"
                "abstract_inverted_index"
            )
            resp = self.session.get(
                self.BASE_URL,
                params={
                    "filter": ",".join(filter_parts),
                    "sort": "cited_by_count:desc",
                    "per_page": min(max_results, 200),
                    "select": _SELECT,
                },
                timeout=30,
            )
            if resp.status_code != 200:
                logger.error(f"OpenAlex citations fetch failed: {resp.status_code}")
                return papers
            for item in resp.json().get("results", []):
                paper = self._parse_work(item)
                if paper:
                    papers.append(paper)

        except Exception as e:
            logger.error(f"OpenAlex get_citations error for {paper_id}: {e}")
        return papers

    def download_pdf(self, paper_id: str, save_path: str) -> str:
        """
        OpenAlex does not host PDFs natively, it only links to open access versions.
        """
        raise NotImplementedError(
            "OpenAlex does not provide direct PDF downloads natively. "
            "Please use the extracted 'pdf_url' if available, or DOI for fallback."
        )

    def read_paper(self, paper_id: str, save_path: str = "./downloads") -> str:
        """
        Not implemented for OpenAlex.
        """
        return (
            "OpenAlex papers cannot be read directly through this aggregator. "
            "Please use the paper's DOI or pdf_url to access the full text."
        )


if __name__ == "__main__":
    searcher = OpenAlexSearcher()
    print("Testing OpenAlex search...")
    papers = searcher.search("CRISPR Cas9 Nature", max_results=3)

    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   DOI: {paper.doi}")
        print(f"   URL: {paper.url}")
        print(f"   OA PDF: {paper.pdf_url}")
        print(f"   Citations: {paper.citations}")
        print(f"   Authors: {', '.join(paper.authors[:3])}")
        if paper.abstract:
            print(f"   Abstract: {paper.abstract[:100]}...")
