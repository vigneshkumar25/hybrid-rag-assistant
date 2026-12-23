"""Parser (M3): turn crawled HTML into structured, section-aware documents.

Inputs
    data/page_manifest.json         approved pages, their category and category label
    data/raw/crawl_state.json       which raw file holds which URL; content hash; crawl time
    data/raw/html/...               raw HTML stored by the crawler (M2)

Outputs (git-ignored, regenerable)
    data/processed/documents.jsonl  one JSON document per page
    data/processed/parse_report.json  run summary: per-page statistics, failures, empty
                                    pages, duplicates, content changes since the last run

The page structure is kept, not flattened. A document is an ordered list of sections
(one per heading, with its heading path and anchor URL); a section is an ordered list of
typed blocks: paragraph, code, api, parameters, list, table, note, figure, definitions.
Every block has a Markdown-style ``text`` (what the chunker in M4 splits). API blocks
also carry structured fields (name, signatures, parameters, return value, anchor) for
citations and evaluation. Block order is preserved: on this site code often comes
before the paragraph that explains it, and the chunker must keep them together.

Only the main content (``div[role=main]``) is used. Navigation, sidebar, header,
footer, the in-page table of contents and permalink icons are excluded. Crawled HTML is
untrusted: scripts, styles, embedded objects and hidden elements are removed, and text
is extracted as data only.

Run from the repository root:
    python -m ingestion.parser
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urldefrag, urljoin

from bs4.element import Comment, NavigableString, PageElement, Tag

from ingestion.crawler import (
    DEFAULT_MANIFEST,
    DEFAULT_RAW_DIR,
    DEFAULT_STATE,
    ManifestError,
    PageState,
    load_state,
    manifest_pages,
    raw_relative_path,
)
from ingestion.file_utils import atomic_write, json_bytes, sha256_digest, utc_now
from ingestion.html_utils import (
    api_function_names,
    breadcrumbs,
    page_title,
    parse_html,
    remove_headerlinks,
    select_main_content,
)
from ingestion.logging_setup import configure_cli_logging
from ingestion.urls import is_in_scope, normalize_url

logger = logging.getLogger(__name__)

PARSER_VERSION = 2  # bump when the output for the same HTML changes (2: "Param Type" lists)
DOCUMENT_SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path("data/processed/documents.jsonl")
DEFAULT_REPORT = Path("data/processed/parse_report.json")

# A section whose text repeats an earlier section is dropped, if it is at least this long
# (short repeats such as "Return value: None" are normal and meaningful in context).
MIN_DUPLICATE_SECTION_CHARS = 80

# Never content: removed before extraction (also a safeguard for untrusted HTML).
REMOVED_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "iframe",
    "object",
    "embed",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "svg",
    "canvas",
    "nav",  # e.g. the in-page "Table of Contents" of the labs
)
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_INLINE_TAGS = frozenset(
    {"a", "abbr", "b", "br", "cite", "code", "em", "i", "img", "kbd", "small", "span"}
    | {"strong", "sub", "sup", "tt", "u", "var", "samp", "mark", "q", "s", "time"}
)
_CONTAINER_TAGS = frozenset({"div", "blockquote", "article", "aside", "main", "header", "footer"})
_CODE_LANGUAGE = re.compile(r"^highlight-(.+)$")
_LANGUAGE_ALIASES = {"c++": "cpp", "sh": "bash", "shell": "bash", "default": "", "text": ""}
_RETURN_VALUE = re.compile(r"^Return value:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_PARAMETER_HEADER_NAMES = frozenset({"argument", "arguments", "parameter", "parameters", "name"})
# Header of the second parameter-list layout: kind (Template/Function) | name, no description.
_PARAMETER_KIND_HEADER = ("param type", "name")


class ParseError(Exception):
    """A page cannot be parsed into a document (reported, other pages continue)."""


# -- data model ------------------------------------------------------------------------


@dataclass
class ApiParameter:
    name: str
    description: str


@dataclass
class ApiEntry:
    name: str | None
    kind: str  # "function", "macro", ... (the Sphinx C++ domain object type)
    signatures: list[str]  # several for overloads documented together
    anchor: str | None
    url: str | None  # page URL + "#" + anchor: cites this exact entity
    returns: str | None
    parameters: list[ApiParameter] = field(default_factory=list)
    template_parameters: list[ApiParameter] = field(default_factory=list)


@dataclass
class Block:
    type: str  # paragraph | code | api | parameters | list | table | note | figure | definitions
    text: str  # Markdown-style rendering
    language: str | None = None  # code blocks
    kind: str | None = None  # note: note/warning/...; api: function/macro/...
    api: ApiEntry | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type, "text": self.text}
        if self.language is not None:
            data["language"] = self.language
        if self.kind is not None:
            data["kind"] = self.kind
        if self.api is not None:
            data["api"] = asdict(self.api)
        return data


@dataclass
class Section:
    section_id: str  # "<doc_id>#<anchor>": stable while the page keeps its headings
    anchor: str | None
    url: str
    level: int  # 1 for h1 ... 6 for h6; 0 for content outside any section
    heading: str
    heading_path: list[str]  # from the page title (h1) down to this heading
    blocks: list[Block]
    links: list[dict[str, Any]]

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks if block.text)

    def to_dict(self) -> dict[str, Any]:
        text = self.text
        return {
            "section_id": self.section_id,
            "anchor": self.anchor,
            "url": self.url,
            "level": self.level,
            "heading": self.heading,
            "heading_path": self.heading_path,
            "parent_heading": self.heading_path[-2] if len(self.heading_path) > 1 else None,
            "char_count": len(text),
            "text": text,
            "blocks": [block.to_dict() for block in self.blocks],
            "links": self.links,
        }


@dataclass
class ParsedPage:
    url: str
    title: str | None
    breadcrumbs: list[str]
    api_names: list[str]
    sections: list[Section]
    stats: dict[str, int]
    unhandled_elements: dict[str, int]


# -- text helpers ------------------------------------------------------------------------


def collapse(text: str) -> str:
    """Collapse all whitespace runs to single spaces."""
    return " ".join(text.split())


def inline_text(node: PageElement) -> str:
    """Text of inline content. Inline code becomes `code`; parameter names get a colon."""
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    if node.name == "br":
        return " "
    if node.name == "img":
        alt = collapse(str(node.get("alt") or ""))
        return f"[image: {alt}]" if alt else ""
    if node.name == "code":
        code = collapse(node.get_text(""))
        return f"`{code}`" if code else ""
    text = "".join(inline_text(child) for child in node.children)
    if "tt-api-param-name" in (node.get("class") or []):
        return f"{collapse(text)}: "
    return text


def signature_text(dt: Tag) -> str:
    """A C++ signature as source-like text; line breaks (e.g. after template<...>) kept."""
    working = copy.copy(dt)
    for br in working.find_all("br"):
        br.replace_with("\n")
    # Tokens are separate spans; the spaces between them are real text nodes, so join
    # without a separator (a separator would give "f ( int a , int b )").
    lines = (collapse(line) for line in working.get_text("").split("\n"))
    return "\n".join(line for line in lines if line)


def _parameter_line(parameter: ApiParameter) -> str:
    if parameter.description:
        return f"- {parameter.name}: {parameter.description}"
    return f"- {parameter.name}"


def _fenced(code: str, language: str) -> str:
    fence = "~~~~" if "```" in code else "```"
    return f"{fence}{language}\n{code}\n{fence}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# -- rendering ---------------------------------------------------------------------------


class _Renderer:
    """Renders the cleaned main content of one page into sections and blocks."""

    def __init__(self, page_url: str, scope_prefix: str) -> None:
        self.page_url = page_url
        self.scope_prefix = scope_prefix
        self.unhandled: Counter[str] = Counter()
        self.toc_sections_removed = 0

    @staticmethod
    def is_in_page_toc(section: Tag, heading: Tag | None) -> bool:
        """True if the section's own content is only lists of links to the same page.

        Some pages have an authored "Table of Contents" section (not the <nav> the theme
        generates). It is navigation: every item is a link to a heading on the same page.
        Any other text, or any link elsewhere, keeps the section.
        """
        own = [c for c in section.children if c is not heading]
        tags = [c for c in own if isinstance(c, Tag) and c.name != "section"]
        stray_text = any(
            isinstance(c, NavigableString) and not isinstance(c, Comment) and c.strip() for c in own
        )
        if stray_text or not tags or any(t.name not in ("ul", "ol") for t in tags):
            return False
        links = [a for t in tags for a in t.find_all("a")]
        if not links or any(not str(a.get("href") or "").startswith("#") for a in links):
            return False
        list_text = collapse(" ".join(t.get_text(" ") for t in tags))
        return list_text == collapse(" ".join(a.get_text(" ") for a in links))

    # sections

    def sections(self, main: Tag, doc_id: str, title: str | None) -> list[Section]:
        result: list[Section] = []
        used_anchors: set[str] = set()

        root_blocks = self.blocks(main)  # content outside any <section>, if any
        if root_blocks:
            result.append(
                Section(
                    section_id=f"{doc_id}#",
                    anchor=None,
                    url=self.page_url,
                    level=0,
                    heading=title or "",
                    heading_path=[title] if title else [],
                    blocks=root_blocks,
                    links=self._links(main, owner=None),
                )
            )

        headings: dict[int, str] = {}
        levels: dict[int, int] = {}
        for position, section in enumerate(main.find_all("section"), start=1):
            heading_el = section.find(_HEADINGS, recursive=False)
            parent = section.find_parent("section")
            parent_level = levels.get(id(parent), 0) if parent is not None else 0
            heading = collapse(inline_text(heading_el)) if isinstance(heading_el, Tag) else ""
            level = int(heading_el.name[1]) if isinstance(heading_el, Tag) else parent_level + 1
            headings[id(section)] = heading
            levels[id(section)] = level

            path = [headings.get(id(s), "") for s in reversed(section.find_parents("section"))]
            heading_path = [h for h in [*path, heading] if h]

            heading_tag = heading_el if isinstance(heading_el, Tag) else None
            if self.is_in_page_toc(section, heading_tag):
                self.toc_sections_removed += 1
                continue
            blocks = self.blocks(section, skip=heading_tag)
            if not blocks:
                continue  # headings-only sections: their hierarchy lives on in heading_path
            anchor = str(section.get("id") or "") or _slug(heading) or f"section-{position}"
            while anchor in used_anchors:
                anchor += "-dup"
            used_anchors.add(anchor)
            result.append(
                Section(
                    section_id=f"{doc_id}#{anchor}",
                    anchor=anchor,
                    url=f"{self.page_url}#{anchor}",
                    level=level,
                    heading=heading,
                    heading_path=heading_path,
                    blocks=blocks,
                    links=self._links(section, owner=section),
                )
            )
        return result

    def _links(self, root: Tag, owner: Tag | None) -> list[dict[str, Any]]:
        """Links in the section's own content (not nested sections), excluding same-page ones."""
        links: list[dict[str, Any]] = []
        seen: set[str] = set()
        for anchor in root.find_all("a", href=True):
            if anchor.find_parent("section") is not owner:
                continue
            absolute = urljoin(self.page_url, str(anchor["href"]))
            if not absolute.startswith(("http://", "https://")):
                continue
            target, _fragment = urldefrag(absolute)
            if target == self.page_url or absolute in seen:
                continue
            seen.add(absolute)
            canonical = normalize_url(target) or target
            links.append(
                {
                    "text": collapse(anchor.get_text(" ")),
                    "url": absolute,
                    "internal": is_in_scope(canonical, self.scope_prefix),
                }
            )
        return links

    # blocks

    def blocks(self, container: Tag, skip: Tag | None = None) -> list[Block]:
        """Blocks for the content of ``container`` in document order (nested sections excluded)."""
        result: list[Block] = []
        pending_inline: list[str] = []

        def flush() -> None:
            text = collapse("".join(pending_inline))
            pending_inline.clear()
            if text:
                result.append(Block("paragraph", text))

        for child in container.children:
            if child is skip or isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                pending_inline.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            if child.name in _INLINE_TAGS:
                pending_inline.append(inline_text(child))
                continue
            flush()
            result.extend(self.block(child))
        flush()
        return result

    def block(self, element: Tag) -> list[Block]:
        name = element.name
        classes: list[str] = list(element.get("class") or [])
        if name == "section":
            return []  # rendered as its own Section
        if name == "p":
            text = collapse(inline_text(element))
            return [Block("paragraph", text)] if text else []
        if name == "pre":
            return [self.code(element, "")]
        if name == "div":
            language = next((m.group(1) for c in classes if (m := _CODE_LANGUAGE.match(c))), None)
            if language is not None:
                pre = element.find("pre")
                return [self.code(pre, language)] if isinstance(pre, Tag) else []
            if "tt-api-param-list" in classes:
                return [self.parameters_block(element)]
            if "admonition" in classes:
                return [self.note(element, classes)]
        if name == "dl":
            return [self.api(element, classes) if "cpp" in classes else self.definitions(element)]
        if name in ("ul", "ol"):
            text = self.list_text(element)
            return [Block("list", text)] if text else []
        if name == "table":
            text = self.table(element)
            return [Block("table", text)] if text else []
        if name == "figure":
            return self.figure(element)
        if name in _CONTAINER_TAGS:
            return self.blocks(element)
        if name in _HEADINGS:  # a heading that does not title a section
            text = collapse(inline_text(element))
            return [Block("paragraph", text)] if text else []
        if name == "hr":
            return []
        self.unhandled[name] += 1
        text = collapse(inline_text(element))
        return [Block("paragraph", text)] if text else []

    def code(self, pre: Tag, language: str) -> Block:
        code = pre.get_text().strip("\n").rstrip()  # indentation kept exactly
        normalized = _LANGUAGE_ALIASES.get(language, language)
        return Block("code", _fenced(code, normalized), language=normalized)

    def parameter_table(self, container: Tag) -> tuple[list[ApiParameter], list[ApiParameter]]:
        """(function parameters, template parameters) of a parameter list.

        Two layouts exist: "Argument | Description" (name + description per row) and
        "Param Type | Name" (Template or Function + the name; no descriptions).
        """
        rows = self.parameter_rows(container)
        if rows and (rows[0].name.lower(), rows[0].description.lower()) == _PARAMETER_KIND_HEADER:
            function: list[ApiParameter] = []
            template: list[ApiParameter] = []
            for row in rows[1:]:
                kind = template if row.name.lower().startswith("template") else function
                kind.append(ApiParameter(row.description, ""))
            return function, template
        if rows and rows[0].name.lower() in _PARAMETER_HEADER_NAMES:
            rows = rows[1:]  # the column header row ("Argument | Description")
        return rows, []

    def parameter_rows(self, container: Tag) -> list[ApiParameter]:
        rows: list[ApiParameter] = []
        for row in container.select("p.tt-api-param-row"):
            name_el = row.select_one("span.tt-api-param-name")
            desc_el = row.select_one("span.tt-api-param-desc")
            name = collapse(name_el.get_text(" ")) if name_el is not None else ""
            description = collapse(inline_text(desc_el)) if desc_el is not None else ""
            if name or description:
                rows.append(ApiParameter(name, description))
        return rows

    def parameters_block(self, element: Tag) -> Block:
        function, template = self.parameter_table(element)
        parts = [
            "\n".join([label, *(_parameter_line(p) for p in params)])
            for label, params in (("Template parameters:", template), ("Parameters:", function))
            if params
        ]
        return Block("parameters", "\n".join(parts))

    def note(self, element: Tag, classes: list[str]) -> Block:
        kind = next((c for c in classes if c != "admonition"), "note")
        title_el = element.find("p", class_="admonition-title")
        title = collapse(inline_text(title_el)) if isinstance(title_el, Tag) else ""
        body = "\n".join(
            b.text
            for b in self.blocks(element, skip=title_el if isinstance(title_el, Tag) else None)
        )
        label = title or kind.capitalize()
        text = f"{label}:\n{body}" if "\n" in body else f"{label}: {body}"
        return Block("note", text.strip(), kind=kind)

    def definitions(self, dl: Tag) -> Block:
        lines: list[str] = []
        for dt in dl.find_all("dt", recursive=False):
            term = collapse(inline_text(dt)).rstrip(":").strip()
            dd = dt.find_next_sibling(["dd", "dt"])
            body_blocks = self.blocks(dd) if isinstance(dd, Tag) and dd.name == "dd" else []
            body = "\n".join(b.text for b in body_blocks if b.text)
            # Only a single one-line paragraph shares the term's line ("Deprecated: ...").
            same_line = (
                len(body_blocks) == 1 and body_blocks[0].type == "paragraph" and "\n" not in body
            )
            if not body:
                lines.append(term)
            elif same_line:
                lines.append(f"{term}: {body}")
            else:
                lines.append(f"{term}:\n{body}")
        return Block("definitions", "\n".join(line for line in lines if line))

    def field_list_parameters(self, dd: Tag) -> dict[str, list[ApiParameter]]:
        """Parameters listed in Sphinx field lists, e.g. "Template Parameters:"."""
        found: dict[str, list[ApiParameter]] = {}
        for field_list in dd.select("dl.field-list"):
            for dt in field_list.find_all("dt", recursive=False):
                term = collapse(dt.get_text(" ")).rstrip(":").strip().lower()
                body = dt.find_next_sibling("dd")
                params: list[ApiParameter] = []
                for item in body.find_all("li") if isinstance(body, Tag) else []:
                    name_el = item.select_one(".tt-api-param-name")
                    desc_el = item.select_one(".tt-api-param-desc")
                    if name_el is not None:
                        description = collapse(inline_text(desc_el)) if desc_el is not None else ""
                        params.append(ApiParameter(collapse(name_el.get_text(" ")), description))
                found[term] = params
        return found

    def api(self, dl: Tag, classes: list[str]) -> Block:
        kind = next((c for c in classes if c != "cpp"), "entity")
        dts = dl.find_all("dt", recursive=False)
        signatures = [s for s in (signature_text(dt) for dt in dts) if s]
        names = api_function_names(dl)
        anchor = next((str(dt["id"]) for dt in dts if dt.get("id")), None)
        dd = dl.find("dd", recursive=False)
        body = self.blocks(dd) if isinstance(dd, Tag) else []

        returns = next(
            (
                m.group(1).strip()
                for b in body
                if b.type == "paragraph" and (m := _RETURN_VALUE.match(b.text))
            ),
            None,
        )
        parameters: list[ApiParameter] = []
        template_parameters: list[ApiParameter] = []
        if isinstance(dd, Tag):
            for param_list in dd.select("div.tt-api-param-list"):
                if param_list.find_parent("dl") is dl:
                    function, template = self.parameter_table(param_list)
                    parameters.extend(function)
                    template_parameters.extend(template)
            fields = self.field_list_parameters(dd)
            template_parameters.extend(fields.get("template parameters", []))
            parameters.extend(fields.get("parameters", []))

        entry = ApiEntry(
            name=names[0] if names else None,
            kind=kind,
            signatures=signatures,
            anchor=anchor,
            url=f"{self.page_url}#{anchor}" if anchor else None,
            returns=returns,
            parameters=parameters,
            template_parameters=template_parameters,
        )
        parts = [_fenced("\n".join(signatures), "cpp")] if signatures else []
        parts.extend(b.text for b in body if b.text)
        return Block("api", "\n\n".join(parts), kind=kind, api=entry)

    def list_text(self, element: Tag) -> str:
        ordered = element.name == "ol"
        start = str(element.get("start") or "1")
        number = int(start) if ordered and start.isdigit() else 1
        lines: list[str] = []
        for item in element.find_all("li", recursive=False):
            marker = f"{number}." if ordered else "-"
            number += 1
            body = "\n".join(b.text for b in self.blocks(item) if b.text)
            if not body:
                continue
            indent = " " * (len(marker) + 1)
            first, *rest = body.split("\n")
            lines.append(f"{marker} {first}")
            lines.extend(f"{indent}{line}" if line else "" for line in rest)
        return "\n".join(lines)

    def table(self, table: Tag) -> str:
        def cell(element: Tag) -> str:
            text = " ".join(b.text for b in self.blocks(element) if b.text)
            return collapse(text).replace("|", "\\|")

        header_rows = [tr for tr in table.find_all("tr") if tr.find_parent("thead") is not None]
        body_rows = [tr for tr in table.find_all("tr") if tr.find_parent("thead") is None]
        rows = [
            [cell(c) for c in tr.find_all(["th", "td"], recursive=False)]
            for tr in [*header_rows, *body_rows]
        ]
        rows = [row for row in rows if any(row)]
        if not rows:
            return ""
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        header, body = rows[0], rows[1:]  # first row is the header (thead or not)
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
            *("| " + " | ".join(row) + " |" for row in body),
        ]
        caption = table.find("caption")
        if isinstance(caption, Tag) and collapse(caption.get_text(" ")):
            lines.insert(0, f"Table: {collapse(inline_text(caption))}")
        return "\n".join(lines)

    def figure(self, element: Tag) -> list[Block]:
        caption_el = element.find("figcaption")
        caption = collapse(inline_text(caption_el)) if isinstance(caption_el, Tag) else ""
        image = element.find("img")
        alt = collapse(str(image.get("alt") or "")) if isinstance(image, Tag) else ""
        label = caption or alt
        return [Block("figure", f"[Figure: {label}]")] if label else []


# -- page parsing --------------------------------------------------------------------------


def _clean(main: Tag) -> int:
    """Remove non-content and unsafe elements from the main content. Returns the count."""
    removed = 0
    targets = [
        *main.find_all(REMOVED_TAGS),
        *main.find_all(True, attrs={"hidden": True}),
        *main.find_all(style=_HIDDEN_STYLE),
    ]
    for element in targets:
        if not element.decomposed:
            element.decompose()
            removed += 1
    for comment in main.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    remove_headerlinks(main)
    return removed


def parse_page(
    content: bytes,
    *,
    url: str,
    doc_id: str,
    scope_prefix: str,
    encoding: str | None = "utf-8",
) -> ParsedPage:
    """Parse one page. Raises ParseError if it has no main content."""
    soup = parse_html(content, encoding)
    main = select_main_content(soup)
    if main is None:
        raise ParseError("no main content (div[role=main])")
    removed = _clean(main)
    title = page_title(soup, main)
    renderer = _Renderer(url, scope_prefix)
    sections = renderer.sections(main, doc_id, title)
    blocks = [block for section in sections for block in section.blocks]
    block_types = Counter(block.type for block in blocks)
    stats = {
        "sections": len(sections),
        "chars": sum(len(section.text) for section in sections),
        "api_entries": block_types["api"],
        "code_blocks": len(main.find_all("pre")),
        "tables": len(main.find_all("table")),
        "notes": len(main.select("div.admonition")),
        "figures": len(main.find_all("figure")),
        "links": sum(len(section.links) for section in sections),
        "removed_elements": removed,
        "toc_sections_removed": renderer.toc_sections_removed,
    }
    return ParsedPage(
        url=url,
        title=title,
        breadcrumbs=breadcrumbs(soup),
        api_names=api_function_names(main),
        sections=sections,
        stats=stats,
        unhandled_elements=dict(renderer.unhandled),
    )


_HASHED_KEYS = (
    "parser_version",
    "url",
    "title",
    "category",
    "category_label",
    "breadcrumbs",
    "api_names",
    "sections",
)


def build_document(
    page: ParsedPage,
    *,
    doc_id: str,
    category: str,
    category_label: str,
    crawl: PageState,
    sections: Sequence[Section] | None = None,
) -> dict[str, Any]:
    chosen = page.sections if sections is None else sections
    document: dict[str, Any] = {
        "schema_version": DOCUMENT_SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "doc_id": doc_id,
        "url": page.url,
        "title": page.title,
        "category": category,
        "category_label": category_label,
        "breadcrumbs": page.breadcrumbs,
        "api_names": page.api_names,
        "source": {
            "content_hash": crawl.content_hash,
            "raw_sha256": crawl.raw_sha256,
            "crawled_at": crawl.last_success_at,
            "crawl_status": crawl.crawl_status,
        },
        "stats": page.stats,
        "sections": [section.to_dict() for section in chosen],
    }
    hashed = {key: document[key] for key in _HASHED_KEYS}
    document["parsed_hash"] = sha256_digest(
        json.dumps(hashed, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )
    return document


# -- the run --------------------------------------------------------------------------------


@dataclass
class PageReport:
    doc_id: str
    url: str
    status: str  # parsed | failed | empty | duplicate
    change: str | None = None  # new | changed | unchanged (parsed pages only)
    detail: str | None = None
    stats: dict[str, int] = field(default_factory=dict)
    unhandled_elements: dict[str, int] = field(default_factory=dict)


@dataclass
class ParseRun:
    documents: list[dict[str, Any]] = field(default_factory=list)
    pages: list[PageReport] = field(default_factory=list)
    duplicate_sections: list[dict[str, str]] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def failed(self) -> list[PageReport]:
        return [page for page in self.pages if page.status == "failed"]

    def counts(self) -> dict[str, int]:
        statuses = Counter(page.status for page in self.pages)
        changes = Counter(page.change for page in self.pages if page.change)
        return {
            "pages": len(self.pages),
            "parsed": statuses["parsed"],
            "failed": statuses["failed"],
            "empty": statuses["empty"],
            "duplicate_pages": statuses["duplicate"],
            "duplicate_sections": len(self.duplicate_sections),
            "new": changes["new"],
            "changed": changes["changed"],
            "unchanged": changes["unchanged"],
            "removed": len(self.removed),
        }

    def totals(self) -> dict[str, Any]:
        blocks: Counter[str] = Counter()
        unhandled: Counter[str] = Counter()
        for document in self.documents:
            for section in document["sections"]:
                blocks.update(block["type"] for block in section["blocks"])
        for page in self.pages:
            unhandled.update(page.unhandled_elements)
        return {
            "sections": sum(len(d["sections"]) for d in self.documents),
            "chars": sum(s["char_count"] for d in self.documents for s in d["sections"]),
            "blocks_by_type": dict(sorted(blocks.items())),
            "unhandled_elements": dict(sorted(unhandled.items())),
        }


def _encoding(content_type: str | None) -> str | None:
    match = re.search(r"charset=([\w.-]+)", content_type or "", re.IGNORECASE)
    return match.group(1) if match else None


def parse_all(
    manifest: Mapping[str, Any],
    states: Mapping[str, PageState],
    raw_dir: Path,
    previous_hashes: Mapping[str, str],
    *,
    read_bytes: Callable[[Path], bytes] = Path.read_bytes,
) -> ParseRun:
    """Parse every manifest page from its crawled copy; problems are reported per page."""
    scope, pages = manifest_pages(manifest)
    per_category = manifest.get("summary", {}).get("per_category", {})
    run = ParseRun()
    content_owner: dict[str, str] = {}
    section_owner: dict[str, str] = {}

    for page in pages:
        url = page["url"]
        doc_id = raw_relative_path(url, scope).as_posix()
        report = PageReport(doc_id=doc_id, url=url, status="failed")
        run.pages.append(report)
        state = states.get(url)
        try:
            if state is None or state.raw_file is None:
                raise ParseError("not crawled yet (no stored copy); run ingestion.crawler")
            if state.raw_file != doc_id:
                raise ParseError(f"crawl state points to an unexpected file {state.raw_file!r}")
            try:
                content = read_bytes(raw_dir / doc_id)
            except OSError as exc:
                raise ParseError(f"cannot read stored copy: {type(exc).__name__}") from exc
            if sha256_digest(content) != state.raw_sha256:
                raise ParseError("stored copy does not match the crawl state; re-run the crawler")
            parsed = parse_page(
                content,
                url=url,
                doc_id=doc_id,
                scope_prefix=scope,
                encoding=_encoding(state.content_type),
            )
        except ParseError as exc:
            report.detail = str(exc)
            logger.warning("failed    %s (%s)", doc_id, exc)
            continue
        except Exception as exc:  # one malformed page must not stop the run
            report.detail = f"parsing error: {type(exc).__name__}: {exc}"[:300]
            logger.error("error     %s (%s)", doc_id, report.detail)
            continue

        report.stats = parsed.stats
        report.unhandled_elements = parsed.unhandled_elements
        if state.content_hash is not None and state.content_hash in content_owner:
            report.status = "duplicate"
            report.detail = f"same content as {content_owner[state.content_hash]}"
            logger.warning("duplicate %s (%s)", doc_id, report.detail)
            continue
        if state.content_hash is not None:
            content_owner[state.content_hash] = doc_id

        kept: list[Section] = []
        for section in parsed.sections:
            text = section.text
            key = sha256_digest(collapse(text).encode("utf-8"))
            if len(text) >= MIN_DUPLICATE_SECTION_CHARS and key in section_owner:
                run.duplicate_sections.append(
                    {"section_id": section.section_id, "duplicate_of": section_owner[key]}
                )
                logger.warning(
                    "duplicate section %s (same text as %s); dropped",
                    section.section_id,
                    section_owner[key],
                )
                continue
            section_owner.setdefault(key, section.section_id)
            kept.append(section)
        if not kept:
            report.status = "empty"
            report.detail = "no text content in the main area"
            logger.warning("empty     %s", doc_id)
            continue

        category = page.get("category", "")
        label = per_category.get(category, {}).get("label", category)
        document = build_document(
            parsed,
            doc_id=doc_id,
            category=category,
            category_label=label,
            crawl=state,
            sections=kept,
        )
        previous = previous_hashes.get(doc_id)
        report.change = (
            "new"
            if previous is None
            else "unchanged"
            if previous == document["parsed_hash"]
            else "changed"
        )
        report.status = "parsed"
        run.documents.append(document)
        stats = parsed.stats
        logger.info(
            "parsed    %s sections=%d apis=%d code=%d tables=%d chars=%d (%s)",
            doc_id,
            len(kept),
            stats["api_entries"],
            stats["code_blocks"],
            stats["tables"],
            stats["chars"],
            report.change,
        )
        if parsed.unhandled_elements:
            logger.info("          %s unhandled elements: %s", doc_id, parsed.unhandled_elements)

    current = {document["doc_id"] for document in run.documents}
    run.removed = sorted(doc_id for doc_id in previous_hashes if doc_id not in current)
    for doc_id in run.removed:
        logger.info("removed   %s (no longer produced)", doc_id)
    return run


def load_previous_hashes(path: Path) -> dict[str, str]:
    """doc_id -> parsed_hash from an earlier output, for change reporting."""
    if not path.exists():
        return {}
    hashes: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                document = json.loads(line)
                hashes[document["doc_id"]] = document["parsed_hash"]
    except ValueError, KeyError, TypeError:
        logger.warning("ignoring unreadable previous output %s; all pages count as new", path)
        return {}
    return hashes


def documents_jsonl(documents: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in documents).encode("utf-8")


def build_report(run: ParseRun, *, generated_at: str, inputs: Mapping[str, str]) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "parser_version": PARSER_VERSION,
        "inputs": dict(inputs),
        "counts": run.counts(),
        "totals": run.totals(),
        "pages": [asdict(page) for page in run.pages],
        "duplicate_sections": run.duplicate_sections,
        "removed": run.removed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse crawled documentation pages into structured JSONL documents."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.error("cannot read the manifest %s: %s", args.manifest, exc)
        return 2
    states = load_state(args.state)
    if not states:
        logger.error("no crawl state at %s; run python -m ingestion.crawler first", args.state)
        return 2
    try:
        run = parse_all(manifest, states, args.raw_dir, load_previous_hashes(args.out))
    except ManifestError as exc:
        logger.error("invalid manifest %s: %s", args.manifest, exc)
        return 2

    atomic_write(args.out, documents_jsonl(run.documents))
    report = build_report(
        run,
        generated_at=utc_now(),
        inputs={
            "manifest": Path(args.manifest).as_posix(),
            "state": Path(args.state).as_posix(),
            "raw_dir": Path(args.raw_dir).as_posix(),
        },
    )
    atomic_write(args.report, json_bytes(report))
    counts, totals = report["counts"], report["totals"]
    logger.info("wrote %s and %s", args.out, args.report)
    logger.info(
        "pages=%d parsed=%d failed=%d empty=%d duplicate_pages=%d duplicate_sections=%d "
        "new=%d changed=%d unchanged=%d removed=%d sections=%d chars=%d",
        counts["pages"],
        counts["parsed"],
        counts["failed"],
        counts["empty"],
        counts["duplicate_pages"],
        counts["duplicate_sections"],
        counts["new"],
        counts["changed"],
        counts["unchanged"],
        counts["removed"],
        totals["sections"],
        totals["chars"],
    )
    return 1 if run.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
