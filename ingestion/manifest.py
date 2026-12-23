"""Page manifest (M1): the reviewed list of documentation pages approved for ingestion.

Inputs
    config/page_selection.json     human-curated: category and reason per URL, coverage notes
    data/discovery/inventory.json  machine output of ``ingestion.discovery``

Outputs
    data/page_manifest.json        selection joined with discovery facts, validated
    handover/discovery_report.md   human-readable summary for the Gate 1 review

Judgment (what to include, and why) lives only in the selection file. Facts (title,
size, content hash, HTTP status) come only from discovery. Re-running this tool after
editing the selection regenerates both outputs consistently.

Run from the repository root:
    python -m ingestion.manifest
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ingestion.file_utils import atomic_write
from ingestion.logging_setup import configure_cli_logging
from ingestion.urls import relative_to_scope

logger = logging.getLogger(__name__)

DEFAULT_SELECTION = Path("config/page_selection.json")
DEFAULT_INVENTORY = Path("data/discovery/inventory.json")
DEFAULT_MANIFEST = Path("data/page_manifest.json")
DEFAULT_REPORT = Path("handover/discovery_report.md")  # private working notes

CONTENT_HASH_ALGORITHM = (
    "sha256 of the page's main-content text (div[role=main]) with Sphinx permalink "
    "icons removed and whitespace collapsed"
)
CRAWL_STATUS_VALUES = {
    "discovered": "fetched successfully during discovery; not yet crawled for ingestion",
    "crawled": "the latest crawl stored new or changed content (ingestion.crawler)",
    "unchanged": "the latest crawl found the content unchanged (HTTP 304 or same content hash)",
    "failed": "the latest crawl failed; the last good copy, if any, is kept",
}
CHARS_PER_TOKEN_ESTIMATE = 4  # rough rule of thumb for English prose; code is denser


@dataclass
class ManifestBuild:
    manifest: dict[str, Any]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def build_manifest(
    selection: dict[str, Any],
    inventory: dict[str, Any],
    *,
    selection_path: str,
    inventory_path: str,
    generated_at: str,
) -> ManifestBuild:
    """Join the curated selection with discovery facts and validate the result."""
    errors: list[str] = []
    warnings: list[str] = []
    categories: dict[str, dict[str, Any]] = selection.get("categories", {})
    pages_by_url: dict[str, dict[str, Any]] = {p["url"]: p for p in inventory.get("pages", [])}
    scope = inventory.get("scope_prefix", "")

    entries: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    hash_owner: dict[str, str] = {}
    for position, item in enumerate(selection.get("pages", []), start=1):
        url = item.get("url", "")
        label = f"selection #{position} ({relative_to_scope(url, scope) or 'no url'})"
        category = item.get("category")
        reason = (item.get("reason") or "").strip()

        if category not in categories:
            errors.append(f"{label}: unknown category {category!r}")
        if not reason:
            errors.append(f"{label}: reason must not be empty")
        if url in seen_urls:
            errors.append(f"{label}: URL selected more than once")
            continue
        seen_urls.add(url)

        page = pages_by_url.get(url)
        if page is None:
            errors.append(f"{label}: URL was not found by discovery (typo or out of scope?)")
            continue
        metrics = page.get("metrics")
        if page.get("error") is not None or page.get("status_code") != 200 or metrics is None:
            errors.append(f"{label}: page failed during discovery ({page.get('error')})")
            continue

        digest = metrics.get("content_hash")
        if digest:
            if digest in hash_owner:
                errors.append(
                    f"{label}: same content as already-selected "
                    f"{relative_to_scope(hash_owner[digest], scope)}"
                )
            else:
                hash_owner[digest] = url
        if metrics.get("is_navigation_page"):
            warnings.append(f"{label}: discovery classified this page as navigation-only")

        entries.append(
            {
                "url": url,
                "title": metrics.get("title"),
                "category": category,
                "reason": reason,
                "crawl_status": "discovered",
                "content_hash": digest,
                "content_chars": metrics.get("content_chars", 0),
                "word_count": metrics.get("word_count", 0),
                "api_names": metrics.get("api_names", []),
                "breadcrumbs": metrics.get("breadcrumbs", []),
                "etag": page.get("etag"),
                "last_modified": page.get("last_modified"),
                "last_seen_at": inventory.get("generated_at"),
            }
        )

    selected_per_category = Counter(entry["category"] for entry in entries)
    per_category: dict[str, dict[str, Any]] = {}
    for key, spec in categories.items():
        target = spec.get("target")
        selected = selected_per_category.get(key, 0)
        per_category[key] = {
            "label": spec.get("label", key),
            "target": target,
            "selected": selected,
        }
        # Targets are minimum coverage goals: exceeding one is fine, falling short is flagged.
        if target is not None and selected < target:
            warnings.append(
                f"category {key!r}: {selected} selected, below target {target} "
                "(see coverage notes for the reason)"
            )

    max_total = selection.get("max_total_pages")
    if max_total is not None and len(entries) > max_total:
        errors.append(f"{len(entries)} pages selected; the approved maximum is {max_total}")

    stats = inventory.get("stats", {})
    selected_chars = sum(entry["content_chars"] for entry in entries)
    manifest = {
        "schema_version": 1,
        "generated_at": generated_at,
        "source": {
            "selection_file": selection_path,
            "inventory_file": inventory_path,
            "inventory_generated_at": inventory.get("generated_at"),
        },
        "scope_prefix": scope,
        "content_hash_algorithm": CONTENT_HASH_ALGORITHM,
        "crawl_status_values": CRAWL_STATUS_VALUES,
        "summary": {
            "total_discovered": stats.get("pages_fetched"),
            "discovered_ok": stats.get("ok"),
            "discovered_content_pages": stats.get("content_pages"),
            "discovered_navigation_pages": stats.get("navigation_pages"),
            "total_selected": len(entries),
            "max_total_pages": max_total,
            "per_category": per_category,
            "selected_content_chars": selected_chars,
            "selected_word_count": sum(entry["word_count"] for entry in entries),
            "selected_estimated_tokens": selected_chars // CHARS_PER_TOKEN_ESTIMATE,
        },
        "pages": entries,
        "duplicates_identified": inventory.get("duplicates", []),
        "redirects": inventory.get("redirects", []),
        "failed_urls": inventory.get("failures", []),
        "coverage_notes": selection.get("coverage_notes", []),
        "warnings": warnings,
    }
    return ManifestBuild(manifest=manifest, errors=errors, warnings=warnings)


def _section_of(url: str, scope: str) -> str:
    rel = relative_to_scope(url, scope)
    return rel.rsplit("/", 1)[0] if "/" in rel else "(root)"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_report(manifest: dict[str, Any], inventory: dict[str, Any]) -> str:
    """Markdown report for the Gate 1 review. Generated; do not edit by hand."""
    scope = manifest["scope_prefix"]
    summary = manifest["summary"]
    lines: list[str] = [
        "# Documentation Discovery Report",
        "",
        "> Generated by `python -m ingestion.manifest`; do not edit by hand. "
        "Edit `config/page_selection.json` and regenerate.",
        "",
        f"- Generated: {manifest['generated_at']}",
        f"- Discovery run: {manifest['source']['inventory_generated_at']}",
        f"- Scope: `{scope}`",
        "",
        "## Summary",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Pages discovered (fetched) | {summary['total_discovered']} |",
        f"| Fetched successfully | {summary['discovered_ok']} |",
        f"| Content pages | {summary['discovered_content_pages']} |",
        f"| Navigation-only pages | {summary['discovered_navigation_pages']} |",
        f"| Failed or inaccessible | {len(manifest['failed_urls'])} |",
        f"| Duplicate-content groups | {len(manifest['duplicates_identified'])} |",
        f"| **Pages selected** | **{summary['total_selected']}** |",
        f"| Approved maximum | {summary['max_total_pages'] or 'not set'} |",
        f"| Selected content (characters) | {summary['selected_content_chars']:,} |",
        f"| Selected content (words) | {summary['selected_word_count']:,} |",
        f"| Selected content (≈ tokens, chars/4) | {summary['selected_estimated_tokens']:,} |",
        "",
        "## Pages per category",
        "",
        "Targets are the minimum coverage goals from the project brief.",
        "",
        "| Category | Target (minimum) | Selected |",
        "|---|---|---|",
    ]
    for spec in summary["per_category"].values():
        lines.append(f"| {_cell(spec['label'])} | {spec['target']} | {spec['selected']} |")

    lines += ["", "## Selected pages", ""]
    for key, spec in summary["per_category"].items():
        pages = [p for p in manifest["pages"] if p["category"] == key]
        lines += [
            f"### {spec['label']} ({len(pages)})",
            "",
            "| # | Page | Path | Chars | APIs documented | Reason |",
            "|---|---|---|---|---|---|",
        ]
        for number, page in enumerate(pages, start=1):
            apis = ", ".join(page["api_names"][:6]) + (" …" if len(page["api_names"]) > 6 else "")
            lines.append(
                f"| {number} | {_cell(page['title'])} | `{relative_to_scope(page['url'], scope)}` "
                f"| {page['content_chars']:,} | {_cell(apis) or '–'} | {_cell(page['reason'])} |"
            )
        lines.append("")

    selected_urls = {p["url"] for p in manifest["pages"]}
    discovered: Counter[str] = Counter()
    discovered_content: Counter[str] = Counter()
    chosen: Counter[str] = Counter()
    for page in inventory.get("pages", []):
        section = _section_of(page["url"], scope)
        discovered[section] += 1
        metrics = page.get("metrics")
        if metrics is not None and not metrics.get("is_navigation_page"):
            discovered_content[section] += 1
        if page["url"] in selected_urls:
            chosen[section] += 1
    lines += [
        "## Discovered pages by section",
        "",
        "| Section | Discovered | Content pages | Selected |",
        "|---|---|---|---|",
    ]
    for section in sorted(discovered):
        lines.append(
            f"| `{section}` | {discovered[section]} | {discovered_content[section]} "
            f"| {chosen[section]} |"
        )

    lines += ["", "## Duplicates identified", ""]
    if manifest["duplicates_identified"]:
        for group in manifest["duplicates_identified"]:
            paths = ", ".join(f"`{relative_to_scope(u, scope)}`" for u in group["urls"])
            lines.append(f"- Same content: {paths}")
    else:
        lines.append("- None (no two pages had identical main-content text).")
    if manifest["redirects"]:
        lines.append("")
        for redirect in manifest["redirects"]:
            lines.append(
                f"- Redirect: `{relative_to_scope(redirect['url'], scope)}` → "
                f"`{relative_to_scope(redirect['final_url'], scope)}`"
            )

    lines += ["", "## Failed or inaccessible URLs", ""]
    if manifest["failed_urls"]:
        for failure in manifest["failed_urls"]:
            lines.append(
                f"- `{relative_to_scope(failure['url'], scope)}`: {_cell(failure['error'])}"
            )
    else:
        lines.append("- None.")

    lines += ["", "## Coverage notes and gaps", ""]
    lines += [f"- {note}" for note in manifest["coverage_notes"]] or ["- None recorded."]

    lines += ["", "## Validation warnings", ""]
    lines += [f"- {warning}" for warning in manifest["warnings"]] or ["- None."]
    return "\n".join(lines) + "\n"


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and validate the page manifest.")
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    try:
        selection = _load_json(args.selection)
        inventory = _load_json(args.inventory)
    except (OSError, ValueError) as exc:
        logger.error("cannot read the inputs: %s", exc)
        return 2
    build = build_manifest(
        selection,
        inventory,
        selection_path=args.selection.as_posix(),
        inventory_path=args.inventory.as_posix(),
        generated_at=_utc_now(),
    )
    for warning in build.warnings:
        logger.warning("%s", warning)
    if build.errors:
        for error in build.errors:
            logger.error("%s", error)
        logger.error("manifest NOT written: %d validation error(s)", len(build.errors))
        return 1

    for path, text in (
        (args.out, json.dumps(build.manifest, indent=2, ensure_ascii=False) + "\n"),
        (args.report, render_report(build.manifest, inventory)),
    ):
        atomic_write(path, text.encode("utf-8"))
        logger.info("wrote %s", path)
    summary = build.manifest["summary"]
    logger.info(
        "selected %d pages (%s chars, ~%s tokens); %d warning(s)",
        summary["total_selected"],
        f"{summary['selected_content_chars']:,}",
        f"{summary['selected_estimated_tokens']:,}",
        len(build.warnings),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
