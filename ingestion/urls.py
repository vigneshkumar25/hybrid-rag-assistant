"""URL normalization and scope rules for the documentation site.

Normalization makes different spellings of the same page compare equal, so each
page is fetched once and listed once.
"""

from __future__ import annotations

from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

# Sphinx asset folders and utility pages: never documentation content.
EXCLUDED_PATH_PARTS = ("/_static/", "/_sources/", "/_images/", "/_downloads/")
EXCLUDED_FILENAMES = frozenset({"genindex.html", "search.html", "py-modindex.html"})


def normalize_url(href: str, base_url: str | None = None) -> str | None:
    """Resolve ``href`` against ``base_url`` and return its canonical form.

    Canonical form: lowercase scheme and host, no fragment, no query string, and
    directory URLs ending in ``index.html``. Returns None for anything that is not
    an absolute http(s) URL after resolution (``mailto:``, ``javascript:``, empty).
    """
    href = href.strip()
    if not href:
        return None
    absolute = urljoin(base_url, href) if base_url else href
    absolute, _fragment = urldefrag(absolute)
    parts = urlsplit(absolute)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    path = parts.path or "/"
    if path.endswith("/"):
        path += "index.html"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


def is_in_scope(url: str, scope_prefix: str) -> bool:
    """True if a normalized ``url`` is an HTML documentation page under ``scope_prefix``."""
    if not url.startswith(scope_prefix):
        return False
    path = urlsplit(url).path
    if not path.endswith(".html"):
        return False
    if any(part in path for part in EXCLUDED_PATH_PARTS):
        return False
    return path.rsplit("/", 1)[-1] not in EXCLUDED_FILENAMES


def relative_to_scope(url: str, scope_prefix: str) -> str:
    """Path of ``url`` relative to ``scope_prefix`` (for compact logs and reports)."""
    return url[len(scope_prefix) :] if url.startswith(scope_prefix) else url
