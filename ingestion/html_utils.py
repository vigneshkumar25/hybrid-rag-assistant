"""HTML helpers shared by discovery (M1) and the parser (M3).

Site structure, verified against live pages on 2026-12-08 (Sphinx, Read-the-Docs theme):

- main content: ``div[role=main]``
- left navigation: ``div.wy-menu-vertical`` (top-level sections plus the current path only)
- site-wide top bar ``nav.tt-top-nav`` and the footer: links to other products (ignored)
- breadcrumbs: ``ul.wy-breadcrumbs > li.breadcrumb-item``
- heading permalink icons: ``a.headerlink`` (private-use glyph U+F0C1; must be removed)
- C++ API signatures: ``dt.sig-object`` inside ``dl.cpp``; the function name is the
  ``span.sig-name.descname`` followed by ``span.sig-paren``. Template parameters use
  the same ``descname`` class, so "last descname" alone is not reliable.
- parameter lists: ``div.tt-api-param-list > p.tt-api-param-row`` (site-specific markup)
"""

from __future__ import annotations

import hashlib

from bs4 import BeautifulSoup, Tag

MAIN_CONTENT_SELECTORS = ("div[role=main]", "main", "article")
SIDEBAR_SELECTOR = "div.wy-menu-vertical"
SPHINX_TITLE_SEPARATOR = " — "  # "<page> — <project> documentation"


def parse_html(content: bytes, encoding: str | None = None) -> BeautifulSoup:
    return BeautifulSoup(content, "lxml", from_encoding=encoding)


def select_main_content(soup: BeautifulSoup) -> Tag | None:
    for selector in MAIN_CONTENT_SELECTORS:
        found = soup.select_one(selector)
        if found is not None:
            return found
    return None


def remove_headerlinks(root: Tag) -> None:
    """Remove Sphinx permalink anchors (icon glyphs that pollute text)."""
    for anchor in root.select("a.headerlink"):
        anchor.decompose()


def normalized_text(element: Tag) -> str:
    """Element text with all whitespace runs collapsed to single spaces."""
    return " ".join(element.get_text(" ", strip=True).split())


def content_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def main_content_hash(soup: BeautifulSoup) -> str | None:
    """The page fingerprint shared by discovery (M1) and the crawler (M2).

    sha256 of the main content's text, with permalink icons removed and whitespace
    collapsed, so theme, navigation or build-timestamp changes do not count as
    content changes. Removes headerlinks from ``soup`` in place. Returns None when
    the page has no main content or it is empty.
    """
    main = select_main_content(soup)
    if main is None:
        return None
    remove_headerlinks(main)
    text = normalized_text(main)
    return content_hash(text) if text else None


def page_title(soup: BeautifulSoup, main: Tag | None) -> str | None:
    """First h1 in the main content; falls back to <title> without the project suffix."""
    if main is not None:
        h1 = main.select_one("h1")
        if h1 is not None:
            text = normalized_text(h1)
            if text:
                return text
    if soup.title is not None:
        text = normalized_text(soup.title).split(SPHINX_TITLE_SEPARATOR)[0].strip()
        return text or None
    return None


def breadcrumbs(soup: BeautifulSoup) -> list[str]:
    items = (normalized_text(li) for li in soup.select("ul.wy-breadcrumbs > li.breadcrumb-item"))
    return [item for item in items if item]


def api_function_names(main: Tag) -> list[str]:
    """Names of documented C++ entities, in page order, without duplicates (overloads)."""
    names: list[str] = []
    for signature in main.select("dt.sig-object"):
        candidates = signature.select("span.sig-name.descname")
        chosen: Tag | None = None
        for span in candidates:
            following = span.find_next_sibling()
            if isinstance(following, Tag) and "sig-paren" in (following.get("class") or []):
                chosen = span
        if chosen is None and candidates:
            chosen = candidates[-1]
        if chosen is not None:
            name = normalized_text(chosen)
            if name and name not in names:
                names.append(name)
    return names
