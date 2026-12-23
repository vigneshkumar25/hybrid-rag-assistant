"""Gate 2 review report for the chunking configuration (M4).

Chunks the parsed documents with the configured settings and with alternative settings,
and writes handover/chunking_report.md: the configuration, statistics, a comparison with the
alternatives, every chunk flagged as possibly losing context, automatic checks, and
representative chunks chosen by fixed rules (so the report is reproducible).

Run from the repository root (after python -m ingestion.parser):
    python -m ingestion.chunk_review
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ingestion.chunker import (
    DEFAULT_CONFIG,
    FLAG_BELOW_MIN,
    FLAG_BORROWED_CONTEXT,
    FLAG_CODE_ONLY,
    FLAG_GROUP_SPLIT,
    FLAG_REFERENCE_START,
    FLAG_SPLIT_API,
    FLAG_SPLIT_CODE,
    FLAG_SPLIT_TABLE,
    FLAG_SPLIT_TEXT,
    FLAG_UNBALANCED_FENCE,
    Chunk,
    ChunkingConfig,
    ConfigError,
    TokenCounter,
    chunk_all,
    load_config,
    load_documents,
    load_token_counter,
    token_statistics,
)
from ingestion.file_utils import atomic_write, utc_now
from ingestion.logging_setup import configure_cli_logging
from ingestion.parser import DEFAULT_OUTPUT as DEFAULT_DOCUMENTS

logger = logging.getLogger(__name__)

DEFAULT_REVIEW = Path("handover/chunking_report.md")  # private working notes

# Alternatives compared with the configured settings (overrides of the configuration).
ALTERNATIVES: list[tuple[str, dict[str, Any]]] = [
    (
        "size 256, overlap 32",
        {"chunk_size_tokens": 256, "chunk_overlap_tokens": 32, "min_chunk_tokens": 32},
    ),
    (
        "size 320, overlap 40",
        {"chunk_size_tokens": 320, "chunk_overlap_tokens": 40, "min_chunk_tokens": 40},
    ),
    ("size 448, overlap 56", {"chunk_size_tokens": 448, "chunk_overlap_tokens": 56}),
    ("size 510, overlap 64", {"chunk_size_tokens": 510, "chunk_overlap_tokens": 64}),
    ("no overlap", {"chunk_overlap_tokens": 0}),
    ("no grouping rules", {"keep_intro_with_next": False, "keep_code_with_explanation": False}),
    ("no context line", {"context_header": False}),
]

FLAG_NOTES: dict[str, str] = {
    FLAG_GROUP_SPLIT: "An introduction and its code, or code and its explanation, are in "
    "different chunks: together they exceed the hard limit and the code was kept whole.",
    FLAG_CODE_ONLY: "Code with no explanatory text in the same chunk (the context line still "
    "names the page and section). Mostly middle parts of long code blocks and sections that "
    "contain only code.",
    FLAG_REFERENCE_START: "A later chunk of a section opens with \u201cThis\u201d, \u201cThe "
    "above\u201d, \u2026 (a heuristic): what it refers to may be in the previous chunk.",
    FLAG_BELOW_MIN: "Own content (overlap excluded) below min_chunk_tokens that could not be "
    "merged within the hard limit. Mostly whole small sections: chunks never cross sections.",
    FLAG_UNBALANCED_FENCE: "A code fence opened but not closed (should never happen).",
    FLAG_SPLIT_CODE: "Part of a code block above the hard limit, cut at blank lines or "
    "top-level statements and fenced again.",
    FLAG_SPLIT_API: "Part of an API entry above the hard limit; every part repeats the signature.",
    FLAG_SPLIT_TABLE: "Part of a table above the hard limit; every part repeats the header.",
    FLAG_SPLIT_TEXT: "Part of a long paragraph, list or note.",
    FLAG_BORROWED_CONTEXT: "Informational: code that had no explanation in its chunk borrowed "
    "the nearest paragraph (repeated, like overlap).",
}
LOSS_FLAGS = [
    FLAG_GROUP_SPLIT,
    FLAG_CODE_ONLY,
    FLAG_REFERENCE_START,
    FLAG_BELOW_MIN,
    FLAG_UNBALANCED_FENCE,
]
SPLIT_FLAGS = [
    FLAG_SPLIT_CODE,
    FLAG_SPLIT_API,
    FLAG_SPLIT_TABLE,
    FLAG_SPLIT_TEXT,
    FLAG_BORROWED_CONTEXT,
]

_WORD = re.compile(r"[A-Za-z0-9_]+")
_FENCE_LINE = re.compile(r"^[ \t]*(?:```|~~~~)", re.MULTILINE)


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    return lines


def _body(chunk: Chunk) -> str:
    return chunk.content.split("\n\n", 1)[1] if "\n\n" in chunk.content else chunk.content


def summarize(chunks: Sequence[Chunk]) -> dict[str, Any]:
    flags = Counter(f for c in chunks for f in c.flags)
    stats = token_statistics([c.token_count for c in chunks])
    return {
        "chunks": len(chunks),
        "median": stats.get("median"),
        "p90": stats.get("p90"),
        "max": stats.get("max"),
        **{flag: flags[flag] for flag in (*LOSS_FLAGS, *SPLIT_FLAGS)},
    }


def checks(documents: Sequence[Mapping[str, Any]], chunks: Sequence[Chunk]) -> dict[str, Any]:
    """Plain-text checks that do not reuse the chunker's rendering."""
    by_section: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_section[chunk.section_id].append(chunk)
    sections = [s for d in documents for s in d.get("sections") or []]
    words_lost = 0
    code = Counter[str]()
    for sec in sections:
        held = by_section.get(sec["section_id"], [])
        have = Counter(w for c in held for w in _WORD.findall(c.content))
        want = Counter(_WORD.findall(sec.get("text", "")))
        words_lost += sum(max(0, n - have[w]) for w, n in want.items())
        joined = "\n".join(c.content for c in held)
        for block in sec.get("blocks") or []:
            if block.get("type") != "code":
                continue
            lines = [line for line in block["text"].split("\n")[1:-1] if line.strip()]
            if block["text"] in joined:
                code["whole"] += 1
            elif all(line in joined for line in lines):
                code["split, every line kept"] += 1
            else:
                code["lines missing"] += 1
    return {
        "sections without a chunk": sum(not by_section.get(s["section_id"]) for s in sections),
        "words of a section missing from its chunks": words_lost,
        "largest chunk incl. [CLS]/[SEP] (model limit 512)": max(
            (c.token_count + 2 for c in chunks), default=0
        ),
        "code blocks": ", ".join(f"{n} {k}" for k, n in sorted(code.items())) or "none",
        "chunks with an unbalanced code fence": sum(
            len(_FENCE_LINE.findall(c.content)) % 2 for c in chunks
        ),
        "duplicate chunk IDs": len(chunks) - len({c.chunk_id for c in chunks}),
    }


def pick_samples(chunks: Sequence[Chunk]) -> list[tuple[str, Chunk]]:
    """Representative chunks, chosen by fixed rules (first match in document order)."""
    samples: list[tuple[str, Chunk]] = []
    taken: set[str] = set()

    def add(label: str, candidates: Iterable[Chunk]) -> None:
        for chunk in candidates:
            if chunk.chunk_id not in taken:
                samples.append((label, chunk))
                taken.add(chunk.chunk_id)
                return

    labels: dict[str, str] = {}
    for chunk in chunks:
        labels.setdefault(chunk.category, chunk.category_label or chunk.category)
    for category, label in labels.items():
        plain = [c for c in chunks if c.category == category and not c.flags]
        if plain:
            middle = statistics.median(c.token_count for c in plain)
            add(
                f"Typical chunk (median size): {label}",
                sorted(plain, key=lambda c: abs(c.token_count - middle)),
            )

    def code_between_prose(c: Chunk) -> bool:
        text = _body(c)
        return (
            "```" in text
            and not text.startswith(("```", "~~~~"))
            and not text.rstrip().endswith(("```", "~~~~"))
        )

    add(
        "API entry kept whole: signature, description, return value, parameters",
        (
            c
            for c in chunks
            if c.block_types == ["api"]
            and not c.flags
            and "Parameters:" in c.content
            and c.section_chunk_count == 1
        ),
    )
    add(
        "Long API entry split: the signature is repeated",
        (c for c in chunks if FLAG_SPLIT_API in c.flags and c.chunk_index > 0),
    )
    add(
        "Code with its introduction and explanation",
        (c for c in chunks if not c.flags and code_between_prose(c)),
    )
    add(
        "Code that borrowed the paragraph explaining it",
        (c for c in chunks if FLAG_BORROWED_CONTEXT in c.flags),
    )
    add(
        "Middle part of a long code block",
        (
            c
            for c in chunks
            if FLAG_SPLIT_CODE in c.flags and 0 < c.chunk_index < c.section_chunk_count - 1
        ),
    )
    add(
        "Context lost: introduction and code in different chunks",
        (c for c in chunks if FLAG_GROUP_SPLIT in c.flags),
    )
    add(
        "Context lost: opens with a reference to the previous chunk",
        (c for c in chunks if FLAG_REFERENCE_START in c.flags),
    )
    add("Smallest chunk: a whole small section", sorted(chunks, key=lambda c: c.token_count))
    return samples


def _fence_for(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(4, longest + 1)


def render_report(
    *,
    config: ChunkingConfig,
    chunks: Sequence[Chunk],
    documents: Sequence[Mapping[str, Any]],
    alternatives: Sequence[tuple[str, dict[str, Any]]],
    generated_at: str,
) -> str:
    stats = token_statistics([c.token_count for c in chunks])
    per_section = Counter(Counter(c.section_id for c in chunks).values())
    lines = [
        "# Gate 2: chunking configuration and samples",
        "",
        f"Generated {generated_at} by `python -m ingestion.chunk_review` from "
        f"`{DEFAULT_DOCUMENTS.as_posix()}` and `{DEFAULT_CONFIG.as_posix()}` "
        f"(fingerprint `{config.fingerprint()[:19]}`).",
        "",
        "All sizes are tokens of the embedding model's tokenizer "
        f"(`{config.tokenizer_model}` at revision `{config.tokenizer_revision[:12]}`), measured on "
        "the exact text that is embedded: the context line plus the chunk text.",
        "",
        "## 1. Configuration",
        "",
        *_table(
            ["Setting", "Value", "Meaning"],
            [
                ("chunk_size_tokens", config.chunk_size_tokens, "packing target"),
                (
                    "max_chunk_tokens",
                    config.max_chunk_tokens,
                    "hard limit (model: 512 minus [CLS]/[SEP]); never exceeded",
                ),
                (
                    "chunk_overlap_tokens",
                    config.chunk_overlap_tokens,
                    "trailing units repeated at the start of the next chunk",
                ),
                (
                    "min_chunk_tokens",
                    config.min_chunk_tokens,
                    "smaller chunks are merged into a neighbour (same section)",
                ),
                (
                    "text_separators",
                    " , ".join(repr(s) for s in config.text_separators),
                    "tried in order",
                ),
                (
                    "code_separators",
                    " , ".join(repr(s) for s in config.code_separators),
                    "tried in order",
                ),
                (
                    "context_header",
                    config.context_header,
                    "breadcrumbs + heading path as the first line",
                ),
                (
                    "keep_intro_with_next",
                    config.keep_intro_with_next,
                    "a block ending with \u201c:\u201d (or \u201cbelow.\u201d) stays with the next",
                ),
                (
                    "keep_code_with_explanation",
                    config.keep_code_with_explanation,
                    "code stays with the paragraph after it",
                ),
            ],
        ),
        "",
        "## 2. Results",
        "",
        f"{len(documents)} pages, {len({c.section_id for c in chunks})} sections, "
        f"**{len(chunks)} chunks**. Tokens per chunk: min {stats.get('min')}, "
        f"p10 {stats.get('p10')}, median {stats.get('median')}, "
        f"p90 {stats.get('p90')}, max {stats.get('max')} (total {stats.get('total')}).",
        "",
        *_table(["Tokens", "Chunks"], stats.get("histogram", {}).items()),
        "",
        *_table(
            ["Chunks in a section", "Sections"],
            sorted(per_section.items()),
        ),
        "",
        *_table(
            ["Category", "Chunks", "Median tokens"],
            [
                (
                    label,
                    sum(c.category == category for c in chunks),
                    int(statistics.median(c.token_count for c in chunks if c.category == category)),
                )
                for category, label in dict((c.category, c.category_label) for c in chunks).items()
            ],
        ),
        "",
        "## 3. Alternatives compared",
        "",
        "Same documents, one setting changed at a time. Structural measures only: retrieval "
        "quality is measured in M12, where configurations can be compared on the evaluation set.",
        "",
        *_table(
            [
                "Configuration",
                "Chunks",
                "Median",
                "p90",
                "Max",
                *LOSS_FLAGS[:3],
                FLAG_SPLIT_API,
                FLAG_SPLIT_CODE,
                FLAG_BORROWED_CONTEXT,
            ],
            [
                (
                    name,
                    s["chunks"],
                    s["median"],
                    s["p90"],
                    s["max"],
                    *(s[f] for f in LOSS_FLAGS[:3]),
                    s[FLAG_SPLIT_API],
                    s[FLAG_SPLIT_CODE],
                    s[FLAG_BORROWED_CONTEXT],
                )
                for name, s in alternatives
            ],
        ),
        "",
        "## 4. Chunks that may lose context",
        "",
        *_table(
            ["Flag", "Chunks", "Meaning"],
            [
                (f, sum(f in c.flags for c in chunks), FLAG_NOTES[f])
                for f in (*LOSS_FLAGS, *SPLIT_FLAGS)
            ],
        ),
        "",
    ]
    for flag in LOSS_FLAGS:
        flagged = [c for c in chunks if flag in c.flags]
        if flagged:
            lines += [f"**{flag}** ({len(flagged)}):", ""]
            lines += [
                f"- `{c.chunk_id}` ({c.token_count} tokens; {', '.join(c.block_types)})"
                for c in flagged
            ]
            lines.append("")
    split_sections = Counter(
        c.section_id
        for c in chunks
        if {FLAG_SPLIT_API, FLAG_SPLIT_CODE, FLAG_SPLIT_TABLE, FLAG_SPLIT_TEXT} & set(c.flags)
    )
    lines += [
        f"Blocks too large for one chunk were split in {len(split_sections)} sections: "
        + ", ".join(f"`{s}` ({n})" for s, n in split_sections.most_common()),
        "",
        "## 5. Automatic checks",
        "",
        *_table(["Check", "Result"], checks(documents, chunks).items()),
        "",
        "## 6. Representative chunks",
        "",
        "Chosen by fixed rules (see `pick_samples`), shown in full. The first line of each chunk "
        "is its context line.",
        "",
    ]
    for number, (label, chunk) in enumerate(pick_samples(chunks), start=1):
        fence = _fence_for(chunk.content)
        lines += [
            f"### 6.{number} {label}",
            "",
            f"`{chunk.chunk_id}` \u00b7 {chunk.token_count} tokens \u00b7 "
            f"{chunk.category_label} \u00b7 blocks: {', '.join(chunk.block_types)} \u00b7 "
            f"flags: {', '.join(chunk.flags) or 'none'}  ",
            f"Source: {chunk.section_url}",
            "",
            f"{fence}text",
            chunk.content,
            fence,
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def compare(
    documents: Sequence[Mapping[str, Any]],
    config: ChunkingConfig,
    count: TokenCounter,
    alternatives: Sequence[tuple[str, dict[str, Any]]] = ALTERNATIVES,
) -> tuple[list[Chunk], list[tuple[str, dict[str, Any]]]]:
    selected = chunk_all(documents, config, count).chunks
    label = f"**selected: size {config.chunk_size_tokens}, overlap {config.chunk_overlap_tokens}**"
    rows = [(label, summarize(selected))]
    for name, change in alternatives:
        try:
            variant = dataclasses.replace(config, **change)
        except ConfigError as exc:
            logger.warning("skipping alternative %r: %s", name, exc)
            continue
        rows.append((name, summarize(chunk_all(documents, variant, count).chunks)))
    return selected, rows


def main(
    argv: Sequence[str] | None = None,
    *,
    token_counter_factory: Callable[[str, str], TokenCounter] = load_token_counter,
) -> int:
    parser = argparse.ArgumentParser(description="Write the Gate 2 chunking review report.")
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)
    try:
        config = load_config(args.config)
        documents = load_documents(args.documents)
        count = token_counter_factory(config.tokenizer_model, config.tokenizer_revision)
    except (ConfigError, ValueError, OSError) as exc:
        logger.error("cannot prepare the review: %s: %s", type(exc).__name__, exc)
        return 2
    chunks, rows = compare(documents, config, count)
    report = render_report(
        config=config, chunks=chunks, documents=documents, alternatives=rows, generated_at=utc_now()
    )
    atomic_write(args.out, report.encode("utf-8"))
    logger.info("wrote %s (%d chunks, %d alternatives)", args.out, len(chunks), len(rows) - 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
