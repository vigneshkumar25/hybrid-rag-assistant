"""Chunker (M4): split parsed sections into retrieval chunks with metadata and stable IDs.

Inputs
    data/processed/documents.jsonl    parser output (M3): pages -> sections -> typed blocks
    config/chunking.json              chunking configuration; every size is in model tokens

Outputs (git-ignored, regenerable)
    data/processed/chunks.jsonl       one JSON chunk per line, in page and section order
    data/processed/chunk_report.json  configuration, statistics, context-loss flags and
                                      changes since the last run

How a section becomes chunks
    1. Blocks are grouped. A block that introduces the next one (it ends with ":",
       "below." or "as follows.") stays with it, and a code block stays with the
       paragraph that follows it unless that paragraph introduces something else (the
       example pages put code first and explain it afterwards). A group that fits the
       hard limit is never split.
    2. A group above the hard limit falls back to its blocks. A block above the limit is
       split by the recursive character text splitter: the configured separators are
       tried in order (paragraphs, list items, lines, sentences, words, characters) and
       only the parts that are still too large are split further. Code uses its own
       separators and every piece is fenced again; a split API entry repeats its
       signature on every piece; a split table repeats its header.
    3. These units are packed in order into chunks of up to ``chunk_size_tokens``; up to
       ``chunk_overlap_tokens`` of trailing units are repeated at the start of the next
       chunk. A unit larger than the target, but within ``max_chunk_tokens``, gets a chunk
       of its own instead of being split. A chunk whose own content is below
       ``min_chunk_tokens`` is merged into a neighbour in the same section when the
       result stays within the hard limit.
    4. Every chunk starts with a context line (breadcrumbs and heading path), so a chunk
       taken from the middle of a section still names its page and section.

Sizes are measured with the embedding model's tokenizer on the exact text that will be
embedded. ``max_chunk_tokens`` is at most 510 (512 minus [CLS] and [SEP]) and is never
exceeded, so the model never truncates a chunk.

Chunk IDs are ``<section_id>::<index within the section>``: they depend only on the
section, so a change elsewhere on the page does not renumber them. ``content_hash`` tells
whether the content behind an ID changed (used for incremental updates in M6).

Run from the repository root:
    python -m ingestion.chunker
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import logging
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from ingestion.file_utils import atomic_write, json_bytes, sha256_digest, utc_now
from ingestion.logging_setup import configure_cli_logging
from ingestion.parser import DEFAULT_OUTPUT as DEFAULT_DOCUMENTS
from ingestion.parser import DOCUMENT_SCHEMA_VERSION

logger = logging.getLogger(__name__)

CHUNKER_VERSION = 1  # bump when the output for the same documents and config changes
CHUNK_SCHEMA_VERSION = 1
DEFAULT_CONFIG = Path("config/chunking.json")
DEFAULT_OUTPUT = Path("data/processed/chunks.jsonl")
DEFAULT_REPORT = Path("data/processed/chunk_report.json")
# bge-small-en-v1.5 reads at most 512 tokens (max_seq_length in sentence_bert_config.json),
# and two of them are [CLS] and [SEP].
MODEL_TOKEN_LIMIT = 510
MIN_CHUNK_SIZE = 32

TokenCounter = Callable[[str], int]

# Context-loss flags, reported for review at Gate 2.
FLAG_SPLIT_CODE = "split_code"  # holds part of a code block (each part is fenced again)
FLAG_SPLIT_API = "split_api"  # holds part of an API entry (its signature is repeated)
FLAG_SPLIT_TABLE = "split_table"  # holds part of a table (its header is repeated)
FLAG_SPLIT_TEXT = "split_text"  # holds part of a paragraph, list or note
FLAG_GROUP_SPLIT = "group_split"  # intro/code/explanation kept together are not together
FLAG_CODE_ONLY = "code_without_prose"  # code with no explanation in the same chunk
FLAG_REFERENCE_START = "starts_with_reference"  # a later chunk opening with "This ..." etc.
FLAG_BELOW_MIN = "below_min"  # own content below min_chunk_tokens (could not be merged)
FLAG_UNBALANCED_FENCE = "unbalanced_fence"  # a code fence opened but not closed, or vice versa
# Informational, not a loss: code that had no explanation borrowed the nearest paragraph.
FLAG_BORROWED_CONTEXT = "borrowed_context"

_INTRO_TYPES = frozenset({"paragraph", "list", "note", "definitions"})
_CONTEXT_TYPES = frozenset({"paragraph", "list", "note"})  # prose a code chunk may borrow
_PROSE_TYPES = frozenset({"paragraph", "list", "note", "definitions", "parameters", "api", "table"})
_INTRO_END = re.compile(r"(?::|\b(?:below|follows|following)\.)\s*\Z", re.IGNORECASE)
_CODE = re.compile(r"\A(?P<open>(?P<fence>```|~~~~)[^\n]*)\n(?P<body>.*)\n(?P=fence)\Z", re.DOTALL)
_API = re.compile(
    r"\A(?P<head>(?P<fence>```|~~~~)cpp\n.*?\n(?P=fence))(?:\n\n(?P<body>.*))?\Z", re.DOTALL
)
_TABLE_RULE = re.compile(r"\| ---(?: \| ---)* \|")
_FENCE_MARK = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>```|~~~~)")
_FENCE_MARK_ANYWHERE = re.compile(r"^[ \t]*(?:```|~~~~)", re.MULTILINE)
_REFERENCE_START = re.compile(
    r"(?:This|These|That|Those|It|They|Above|The above|Similarly|Likewise"
    r"|As (?:shown|mentioned|described))\b"
)
_REVISION = re.compile(r"[0-9a-f]{40}")


class ConfigError(ValueError):
    """The chunking configuration is invalid."""


class ChunkingError(RuntimeError):
    """A chunk could not be built within the configured limits (a bug, not bad input)."""


# -- configuration -------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunking parameters. Sizes are model tokens of the text that is embedded."""

    tokenizer_model: str
    tokenizer_revision: str
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    min_chunk_tokens: int
    max_chunk_tokens: int
    text_separators: tuple[str, ...]
    code_separators: tuple[str, ...]
    context_header: bool = True
    keep_intro_with_next: bool = True
    keep_code_with_explanation: bool = True

    def __post_init__(self) -> None:
        for name in ("tokenizer_model", "tokenizer_revision"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ConfigError(f"{name} must be a non-empty string")
        if not _REVISION.fullmatch(self.tokenizer_revision):
            raise ConfigError("tokenizer_revision must be a pinned 40-character commit hash")
        for name in (
            "chunk_size_tokens",
            "chunk_overlap_tokens",
            "min_chunk_tokens",
            "max_chunk_tokens",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ConfigError(f"{name} must be an integer")
        for name in ("context_header", "keep_intro_with_next", "keep_code_with_explanation"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} must be true or false")
        size, limit = self.chunk_size_tokens, self.max_chunk_tokens
        if not MIN_CHUNK_SIZE <= size <= limit <= MODEL_TOKEN_LIMIT:
            raise ConfigError(
                f"need {MIN_CHUNK_SIZE} <= chunk_size_tokens ({size}) <= max_chunk_tokens "
                f"({limit}) <= {MODEL_TOKEN_LIMIT} (the model's limit)"
            )
        if not 0 <= self.chunk_overlap_tokens <= size // 2:
            raise ConfigError("chunk_overlap_tokens must be between 0 and half the chunk size")
        if not 0 <= self.min_chunk_tokens < size:
            raise ConfigError("min_chunk_tokens must be at least 0 and below chunk_size_tokens")
        for name in ("text_separators", "code_separators"):
            _validate_separators(name, getattr(self, name))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChunkingConfig:
        if not isinstance(data, Mapping):
            raise ConfigError("the configuration must be a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known - {"notes"})
        if unknown:
            raise ConfigError(f"unknown keys: {', '.join(unknown)}")
        missing = sorted(f.name for f in fields(cls) if f.name not in data and f.default is MISSING)
        if missing:
            raise ConfigError(f"missing keys: {', '.join(missing)}")
        values = {k: v for k, v in data.items() if k in known}
        for name in ("text_separators", "code_separators"):
            if not isinstance(values[name], list):
                raise ConfigError(f"{name} must be a list of regular expressions")
            values[name] = tuple(values[name])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["text_separators"] = list(self.text_separators)
        data["code_separators"] = list(self.code_separators)
        return data

    def fingerprint(self) -> str:
        return sha256_digest(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8"))


def _validate_separators(name: str, separators: Sequence[str]) -> None:
    if not separators or not all(isinstance(s, str) for s in separators):
        raise ConfigError(f"{name} must be a non-empty list of strings")
    if separators[-1] != "" or "" in separators[:-1]:
        raise ConfigError(f'{name} must end with "" (split into characters as a last resort)')
    for separator in separators[:-1]:
        try:
            re.compile(separator)
        except re.error as exc:
            raise ConfigError(f"{name}: invalid regular expression {separator!r}: {exc}") from None


def load_config(path: Path) -> ChunkingConfig:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"configuration file not found: {path}") from None
    except ValueError as exc:
        raise ConfigError(f"configuration is not valid JSON: {exc}") from None
    return ChunkingConfig.from_dict(data)


def load_token_counter(model: str, revision: str) -> TokenCounter:
    """Count tokens with the embedding model's own tokenizer.

    The tokenizer file is downloaded from the Hugging Face Hub once, at the pinned
    revision, and cached locally. Counts exclude [CLS] and [SEP].
    """
    from tokenizers import Tokenizer  # imported here: tests use a fake counter

    tokenizer = Tokenizer.from_pretrained(model, revision=revision)
    tokenizer.no_truncation()  # count every token; never cut the text being measured
    tokenizer.no_padding()

    @functools.lru_cache(maxsize=65536)
    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


# -- recursive character text splitter -------------------------------------------------------


def split_keeping(text: str, separator: str) -> list[str]:
    """Split after each match of ``separator`` (a regex), keeping every character.

    The separator stays at the end of the part before it, so "".join(parts) == text.
    "" splits into characters. A cut that would leave a whitespace-only part is skipped.
    """
    if separator == "":
        return list(text)
    parts: list[str] = []
    start = 0
    for match in re.finditer(separator, text):
        end = match.end()
        if end <= start or end >= len(text) or not text[start:end].strip():
            continue
        parts.append(text[start:end])
        start = end
    parts.append(text[start:])
    return parts


def split_recursive(text: str, separators: Sequence[str], fits: Callable[[str], bool]) -> list[str]:
    """Split ``text`` into pieces that fit, trying the separators in order.

    The first separator that occurs in the text is used; a part that still does not fit
    is split again with the remaining separators. Joining the pieces gives back the text.
    Merging pieces back into chunks (with overlap) is done by the packer.
    """
    if not text:
        return []
    if fits(text):
        return [text]
    for position, separator in enumerate(separators):
        parts = split_keeping(text, separator)
        if len(parts) > 1:
            remaining = separators[position + 1 :]
            break
    else:
        return [text]  # nothing left to split on; the caller's limit check catches it
    pieces: list[str] = []
    for part in parts:
        pieces.extend([part] if fits(part) else split_recursive(part, remaining, fits))
    return pieces


# -- packing ---------------------------------------------------------------------------------


def pack_units(
    unit_count: int,
    size: Callable[[int, int], int],
    own: Callable[[int, int], int],
    *,
    target: int,
    limit: int,
    overlap: int,
    minimum: int,
) -> list[tuple[int, int]]:
    """Pack units [0, unit_count) into chunk ranges (start, end), in order.

    ``size(a, b)`` is the token count of a chunk made of units a..b-1 (with its context
    line); ``own(a, b)`` is the same without the context line. Every single unit must fit
    ``limit``. A chunk grows while it stays within ``target``; up to ``overlap`` tokens of
    trailing units start the next chunk; small chunks are then merged (see _merge_small).
    """
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < unit_count:
        end = _extend(start, unit_count, size, target)
        if ranges and end <= ranges[-1][1]:  # no progress: drop the overlap
            start = ranges[-1][1]
            end = _extend(start, unit_count, size, target)
        ranges.append((start, end))
        if end >= unit_count:
            break
        following = end
        while (
            following - 1 > start
            and own(following - 1, end) <= overlap
            and size(following - 1, end + 1) <= target
        ):
            following -= 1
        start = following
    return _merge_small(ranges, size, own, limit=limit, minimum=minimum)


def _extend(start: int, unit_count: int, size: Callable[[int, int], int], target: int) -> int:
    end = start + 1
    while end < unit_count and size(start, end + 1) <= target:
        end += 1
    return end


def _merge_small(
    ranges: list[tuple[int, int]],
    size: Callable[[int, int], int],
    own: Callable[[int, int], int],
    *,
    limit: int,
    minimum: int,
) -> list[tuple[int, int]]:
    """Merge a chunk whose new content (not in the previous chunk) is below ``minimum``
    into the next chunk, else the previous one, if the merged chunk fits ``limit``."""
    ranges = list(ranges)
    merged = True
    while merged and len(ranges) > 1:
        merged = False
        for k, (start, end) in enumerate(ranges):
            new_start = max(start, ranges[k - 1][1]) if k else start
            if new_start < end and own(new_start, end) >= minimum:
                continue
            for other in (k + 1, k - 1):
                if not 0 <= other < len(ranges):
                    continue
                low, high = min(k, other), max(k, other)
                candidate = (ranges[low][0], ranges[high][1])
                if size(*candidate) <= limit:
                    ranges[low : high + 1] = [candidate]
                    merged = True
                    break
            if merged:
                break
    return ranges


# -- blocks ----------------------------------------------------------------------------------


def _introduces(block: Mapping[str, Any]) -> bool:
    return block.get("type") in _INTRO_TYPES and bool(_INTRO_END.search(block.get("text", "")))


def group_blocks(
    blocks: Sequence[Mapping[str, Any]], *, keep_intro: bool = True, keep_code: bool = True
) -> list[list[int]]:
    """Indices of blocks that belong together: an introduction with what it introduces,
    a code block with the explanation that follows it."""
    groups: list[list[int]] = []
    current: list[int] = []
    for index, block in enumerate(blocks):
        current.append(index)
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        bind = following is not None and (
            (keep_intro and _introduces(block))
            or (
                keep_code
                and block.get("type") == "code"
                and following.get("type") == "paragraph"
                and not _introduces(following)
            )
        )
        if not bind:
            groups.append(current)
            current = []
    return groups


def repair_fences(prefix: str, fragment: str) -> str:
    """Make a fragment of text that contains fenced code self-contained.

    ``prefix`` is the text before the fragment. If the fragment starts inside a fenced
    code block, the opening fence line is repeated first; if it ends inside one, a
    closing fence with the same indentation is added.
    """
    opening: str | None = None
    for line in prefix.split("\n"):
        if _FENCE_MARK.match(line):
            opening = None if opening is not None else line
    text = f"{opening.rstrip()}\n{fragment}" if opening is not None else fragment
    still_open: str | None = None
    for line in text.split("\n"):
        if _FENCE_MARK.match(line):
            still_open = None if still_open is not None else line
    if still_open is not None and (mark := _FENCE_MARK.match(still_open)):
        text = f"{text}\n{mark['indent']}{mark['fence']}"
    return text


@dataclass(frozen=True)
class BlockView:
    """A parsed block, with the parts that are repeated when it has to be split."""

    index: int
    type: str
    text: str
    kind: str = "plain"  # plain | code | api | table
    head: str = ""  # code: opening fence; api: fenced signature; table: caption + header
    body: str = ""  # the part that is split
    tail: str = ""  # code: closing fence
    api_name: str | None = None

    @classmethod
    def from_block(cls, index: int, block: Mapping[str, Any]) -> BlockView:
        kind, text = str(block.get("type", "")), str(block.get("text", ""))
        api = block.get("api") or {}
        name = api.get("name") if isinstance(api, Mapping) else None
        if kind == "code" and (m := _CODE.match(text)):
            return cls(index, kind, text, "code", m["open"], m["body"], m["fence"])
        if kind == "api" and (m := _API.match(text)) and m["body"]:
            return cls(index, kind, text, "api", m["head"], m["body"], api_name=name)
        if kind == "table":
            lines = text.split("\n")
            rule = next((i for i, line in enumerate(lines) if _TABLE_RULE.fullmatch(line)), None)
            if rule is not None and rule + 1 < len(lines):
                head, body = "\n".join(lines[: rule + 1]), "\n".join(lines[rule + 1 :])
                return cls(index, kind, text, "table", head, body)
        return cls(index, kind, text, "plain", body=text, api_name=name)

    @property
    def has_nested_fences(self) -> bool:
        return self.kind in ("plain", "api") and ("```" in self.body or "~~~~" in self.body)

    def render(self, fragment: str, offset: int = 0) -> str:
        """The text of a piece of this block (starting at ``offset`` in the body), with
        the parts that give it context. Only blank lines are stripped at the edges:
        indentation is meaningful in code and nested lists."""
        if self.kind == "code":
            return f"{self.head}\n{fragment.strip(chr(10)).rstrip()}\n{self.tail}"
        if self.kind == "table":
            return f"{self.head}\n{fragment.strip()}"
        text = fragment.strip("\n").rstrip()
        if self.has_nested_fences:
            text = repair_fences(self.body[:offset], text)
        return f"{self.head}\n\n{text}" if self.kind == "api" else text


@dataclass(frozen=True)
class Piece:
    block: int
    text: str  # the whole block text, or a fragment of the block body
    whole: bool
    offset: int = 0  # where a fragment starts in the block body


@dataclass
class DraftChunk:
    pieces: list[Piece]
    content: str
    token_count: int
    flags: list[str]


def context_header(document: Mapping[str, Any], section: Mapping[str, Any]) -> str:
    """Breadcrumbs + heading path, e.g. "APIs > Host APIs > Kernels > CreateKernel"."""
    crumbs = [str(c) for c in document.get("breadcrumbs") or []]
    path = [str(h) for h in section.get("heading_path") or []]
    parts: list[str] = []
    for part in [*crumbs, *path]:
        if part and (not parts or parts[-1] != part):
            parts.append(part)
    return " > ".join(parts)


class SectionChunker:
    """Chunks the blocks of one section."""

    def __init__(
        self,
        blocks: Sequence[Mapping[str, Any]],
        *,
        header: str,
        config: ChunkingConfig,
        count: TokenCounter,
    ) -> None:
        self.blocks = blocks
        self.views = [BlockView.from_block(i, b) for i, b in enumerate(blocks)]
        self.header = header
        self.config = config
        self.count = count
        self.header_tokens = count(header) if header else 0

    def compose(self, body: str) -> str:
        return f"{self.header}\n\n{body}" if self.header else body

    def render(self, pieces: Sequence[Piece]) -> str:
        parts: list[str] = []
        i = 0
        while i < len(pieces):
            piece = pieces[i]
            if piece.whole:
                parts.append(piece.text)
                i += 1
                continue
            j = i
            while j < len(pieces) and not pieces[j].whole and pieces[j].block == piece.block:
                j += 1
            text = "".join(p.text for p in pieces[i:j])
            parts.append(self.views[piece.block].render(text, piece.offset))
            i = j
        return "\n\n".join(part for part in parts if part)

    def tokens(self, pieces: Sequence[Piece]) -> int:
        return self.count(self.compose(self.render(pieces)))

    def fragment_pieces(self, view: BlockView, reserve: int = 0) -> list[Piece]:
        """Split a block that is too large for one chunk.

        Pieces aim at ``chunk_size_tokens`` minus ``reserve`` (room for a bound
        neighbour, such as the paragraph introducing a code block), so that the first
        and last piece can stay with their neighbours.
        """
        config = self.config
        separators = config.code_separators if view.kind == "code" else config.text_separators
        overhead = self.count(self.compose(view.render("")))
        fences = [line for line in view.body.split("\n") if _FENCE_MARK.match(line)]
        repair = (
            2 * max((self.count(f) for f in fences), default=0) if view.has_nested_fences else 0
        )
        if overhead + repair >= config.max_chunk_tokens:
            raise ChunkingError(
                f"block {view.index} ({view.type}): its repeated parts alone need "
                f"{overhead + repair} tokens, at or above max_chunk_tokens"
            )
        target = config.chunk_size_tokens
        room = target - reserve if reserve <= target // 2 else target
        limit = room if overhead + repair < room // 2 else config.max_chunk_tokens

        def fits(fragment: str) -> bool:
            return self.count(self.compose(view.render(fragment))) + repair <= limit

        pieces: list[Piece] = []
        offset = 0
        for text in split_recursive(view.body, separators, fits):
            pieces.append(Piece(view.index, text, False, offset))
            offset += len(text)
        return pieces

    def units(self, groups: Sequence[Sequence[int]]) -> list[list[Piece]]:
        """Atomic units for packing: whole groups where they fit the hard limit."""
        limit = self.config.max_chunk_tokens
        units: list[list[Piece]] = []
        for group in groups:
            whole = [Piece(i, self.views[i].text, True) for i in group]
            if self.tokens(whole) <= limit:
                units.append(whole)
                continue
            # Too large together: one unit per block, and a large block is split. The
            # pieces on each side of a bound pair are joined into one unit if they fit.
            group_units: list[list[Piece]] = []
            for position, i in enumerate(group):
                piece = Piece(i, self.views[i].text, True)
                if self.tokens([piece]) <= limit:
                    block_units = [[piece]]
                else:
                    neighbours = [
                        group[p] for p in (position - 1, position + 1) if 0 <= p < len(group)
                    ]
                    reserve = max((self.count(self.views[n].text) for n in neighbours), default=0)
                    block_units = [[p] for p in self.fragment_pieces(self.views[i], reserve)]
                if (
                    group_units
                    and block_units
                    and self.tokens(group_units[-1] + block_units[0]) <= limit
                ):
                    group_units[-1] = group_units[-1] + block_units[0]
                    block_units = block_units[1:]
                group_units.extend(block_units)
            units.extend(group_units)
        return units

    def chunks(self) -> list[DraftChunk]:
        config = self.config
        groups = group_blocks(
            self.blocks,
            keep_intro=config.keep_intro_with_next,
            keep_code=config.keep_code_with_explanation,
        )
        units = self.units(groups)
        if not units:
            return []
        cache: dict[tuple[int, int], int] = {}

        def size(start: int, end: int) -> int:
            if (start, end) not in cache:
                cache[(start, end)] = self.tokens([p for unit in units[start:end] for p in unit])
            return cache[(start, end)]

        def own(start: int, end: int) -> int:
            return size(start, end) - self.header_tokens

        ranges = pack_units(
            len(units),
            size,
            own,
            target=config.chunk_size_tokens,
            limit=config.max_chunk_tokens,
            overlap=config.chunk_overlap_tokens,
            minimum=config.min_chunk_tokens,
        )
        # From here on a chunk is a range of pieces (a unit can now be shared).
        flat = [p for unit in units for p in unit]
        offsets = list(itertools.accumulate((len(u) for u in units), initial=0))
        spans, borrowed = self._borrow_context(flat, [(offsets[a], offsets[b]) for a, b in ranges])
        drafts: list[DraftChunk] = []
        previous_end = 0
        for index, (start, end) in enumerate(spans):
            pieces = flat[start:end]
            content = self.compose(self.render(pieces))
            token_count = self.count(content)
            if token_count > config.max_chunk_tokens:
                raise ChunkingError(f"chunk {index} has {token_count} tokens, above the limit")
            new_start = max(start, previous_end) if index else start
            own_tokens = (
                self.tokens(flat[new_start:end]) - self.header_tokens if new_start < end else 0
            )
            flags = self._flags(pieces, index, own_tokens < config.min_chunk_tokens)
            if (start, end) in borrowed:
                flags.append(FLAG_BORROWED_CONTEXT)
            drafts.append(DraftChunk(pieces, content, token_count, flags))
            previous_end = end
        self._flag_split_groups(groups, drafts)
        return drafts

    def _borrow_context(
        self, flat: Sequence[Piece], spans: Sequence[tuple[int, int]]
    ) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
        """Give a chunk that holds code but no explanation the nearest prose piece of its
        section (the one before it, else the one after), repeated like overlap, when the
        chunk stays within the hard limit. A chunk this makes redundant is dropped.

        Which side explains the code varies on this site, even within one page; this
        recovers the common cases that fixed grouping rules cannot.
        """
        limit = self.config.max_chunk_tokens
        result = list(spans)
        borrowed: set[tuple[int, int]] = set()
        for k, (start, end) in enumerate(result):
            if not self._code_only(flat[start:end]):
                continue
            for a, b in ((start - 1, end), (start, end + 1)):
                if a < 0 or b > len(flat):
                    continue
                added = flat[a] if a < start else flat[b - 1]
                if (
                    self.views[added.block].type in _CONTEXT_TYPES
                    and self.tokens(flat[a:b]) <= limit
                ):
                    result[k] = (a, b)
                    borrowed.add((a, b))
                    break
        kept: list[tuple[int, int]] = []
        for k, (a, b) in enumerate(result):
            redundant = any(
                (c <= a and b <= d) and ((c, d) != (a, b) or j < k)
                for j, (c, d) in enumerate(result)
                if j != k
            )
            if not redundant:
                kept.append((a, b))
        return kept, borrowed

    def _code_only(self, pieces: Sequence[Piece]) -> bool:
        types = {self.views[p.block].type for p in pieces}
        return "code" in types and not types & _PROSE_TYPES

    def _flags(self, pieces: Sequence[Piece], index: int, below_min: bool) -> list[str]:
        flags: list[str] = []
        split_kinds = {self.views[p.block].kind for p in pieces if not p.whole}
        for kind, flag in (
            ("code", FLAG_SPLIT_CODE),
            ("api", FLAG_SPLIT_API),
            ("table", FLAG_SPLIT_TABLE),
            ("plain", FLAG_SPLIT_TEXT),
        ):
            if kind in split_kinds:
                flags.append(flag)
        if self._code_only(pieces):
            flags.append(FLAG_CODE_ONLY)
        first = pieces[0]
        first_text = first.text if first.whole else first.text.lstrip()
        if (
            index > 0
            and self.views[first.block].kind == "plain"
            and _REFERENCE_START.match(first_text)
        ):
            flags.append(FLAG_REFERENCE_START)
        if below_min:
            flags.append(FLAG_BELOW_MIN)
        if len(_FENCE_MARK_ANYWHERE.findall(self.render(pieces))) % 2:
            flags.append(FLAG_UNBALANCED_FENCE)
        return flags

    @staticmethod
    def _flag_split_groups(groups: Sequence[Sequence[int]], drafts: Sequence[DraftChunk]) -> None:
        """Flag the chunks on either side of a bound pair (introduction -> code, code ->
        explanation) that no chunk holds together: the end of the first block and the
        start of the second."""
        keys = [{(p.block, p.offset) for p in d.pieces} for d in drafts]
        last_offset: dict[int, int] = {}
        for draft in drafts:
            for p in draft.pieces:
                last_offset[p.block] = max(last_offset.get(p.block, 0), p.offset)
        for group in groups:
            for first, second in itertools.pairwise(group):
                end_first, start_second = (first, last_offset.get(first, 0)), (second, 0)
                if any(end_first in k and start_second in k for k in keys):
                    continue
                for draft, k in zip(drafts, keys, strict=True):
                    if (
                        end_first in k or start_second in k
                    ) and FLAG_GROUP_SPLIT not in draft.flags:
                        draft.flags.append(FLAG_GROUP_SPLIT)


# -- documents -------------------------------------------------------------------------------


@dataclass
class Chunk:
    schema_version: int
    chunk_id: str
    doc_id: str
    section_id: str
    source_url: str
    section_url: str
    page_title: str
    category: str
    category_label: str
    section_heading: str
    parent_heading: str | None
    heading_path: list[str]
    breadcrumbs: list[str]
    chunk_index: int  # position within the section (part of chunk_id)
    section_chunk_count: int
    api_names: list[str]
    block_types: list[str]
    token_count: int  # model tokens of content, without [CLS]/[SEP]
    char_count: int
    flags: list[str]
    content_hash: str
    content: str  # context line + chunk text: what is embedded and shown to the LLM


def chunk_document(
    document: Mapping[str, Any], config: ChunkingConfig, count: TokenCounter
) -> list[Chunk]:
    chunks: list[Chunk] = []
    title = str(document.get("title") or document["doc_id"])
    for section in document.get("sections") or []:
        blocks = section.get("blocks") or []
        if not blocks:
            continue
        header = context_header(document, section) if config.context_header else ""
        chunker = SectionChunker(blocks, header=header, config=config, count=count)
        drafts = chunker.chunks()
        for index, draft in enumerate(drafts):
            views = [chunker.views[p.block] for p in draft.pieces]
            api_names = list(dict.fromkeys(v.api_name for v in views if v.api_name))
            chunks.append(
                Chunk(
                    schema_version=CHUNK_SCHEMA_VERSION,
                    chunk_id=f"{section['section_id']}::{index}",
                    doc_id=str(document["doc_id"]),
                    section_id=str(section["section_id"]),
                    source_url=str(document["url"]),
                    section_url=str(section.get("url") or document["url"]),
                    page_title=title,
                    category=str(document.get("category") or ""),
                    category_label=str(document.get("category_label") or ""),
                    section_heading=str(section.get("heading") or title),
                    parent_heading=section.get("parent_heading"),
                    heading_path=list(section.get("heading_path") or []),
                    breadcrumbs=list(document.get("breadcrumbs") or []),
                    chunk_index=index,
                    section_chunk_count=len(drafts),
                    api_names=api_names,
                    block_types=list(dict.fromkeys(v.type for v in views)),
                    token_count=draft.token_count,
                    char_count=len(draft.content),
                    flags=draft.flags,
                    content_hash=sha256_digest(draft.content.encode("utf-8")),
                    content=draft.content,
                )
            )
    return chunks


@dataclass
class ChunkRun:
    chunks: list[Chunk] = field(default_factory=list)
    documents: int = 0
    sections: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    changes: Counter[str] = field(default_factory=Counter)
    removed: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        hashes = Counter(c.content_hash for c in self.chunks)
        return {
            "documents": self.documents,
            "sections": self.sections,
            "chunks": len(self.chunks),
            "failed_documents": len(self.failures),
            "duplicate_content": sum(n - 1 for n in hashes.values() if n > 1),
            "new": self.changes["new"],
            "changed": self.changes["changed"],
            "unchanged": self.changes["unchanged"],
            "removed": len(self.removed),
        }


def chunk_all(
    documents: Iterable[Mapping[str, Any]],
    config: ChunkingConfig,
    count: TokenCounter,
    previous: Mapping[str, str] | None = None,
) -> ChunkRun:
    """Chunk every document. A document that fails is reported; the others continue."""
    run = ChunkRun()
    for document in documents:
        run.documents += 1
        doc_id = str(document.get("doc_id"))
        try:
            chunks = chunk_document(document, config, count)
        except Exception as exc:  # noqa: BLE001 - one bad document must not stop the run
            logger.error("failed    %s: %s: %s", doc_id, type(exc).__name__, exc)
            run.failures.append({"doc_id": doc_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        run.sections += len({c.section_id for c in chunks})
        run.chunks.extend(chunks)
    seen = {c.chunk_id for c in run.chunks}
    if len(seen) != len(run.chunks):
        duplicates = [i for i, n in Counter(c.chunk_id for c in run.chunks).items() if n > 1]
        raise ChunkingError(f"duplicate chunk IDs: {duplicates[:5]}")
    previous = previous or {}
    for chunk in run.chunks:
        old = previous.get(chunk.chunk_id)
        run.changes[
            "new" if old is None else "unchanged" if old == chunk.content_hash else "changed"
        ] += 1
    failed = {f["doc_id"] for f in run.failures}
    run.removed = sorted(i for i in previous if i not in seen and i.split("#", 1)[0] not in failed)
    return run


def load_documents(path: Path) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        document = json.loads(line)
        if document.get("schema_version") != DOCUMENT_SCHEMA_VERSION:
            raise ValueError(
                f"line {number}: document schema_version {document.get('schema_version')!r}, "
                f"expected {DOCUMENT_SCHEMA_VERSION}; re-run python -m ingestion.parser"
            )
        documents.append(document)
    return documents


def load_previous_hashes(path: Path) -> dict[str, str]:
    """chunk_id -> content_hash from an earlier output, for change reporting."""
    if not path.exists():
        return {}
    try:
        return {
            c["chunk_id"]: c["content_hash"]
            for c in (
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
    except ValueError, KeyError, TypeError:
        logger.warning("ignoring unreadable previous output %s; all chunks count as new", path)
        return {}


def chunks_jsonl(chunks: Sequence[Chunk]) -> bytes:
    return "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in chunks).encode("utf-8")


def token_statistics(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {}
    ordered = sorted(values)

    def percentile(p: float) -> int:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    bounds = [(0, 64), (64, 128), (128, 256), (256, 384), (384, 448), (448, MODEL_TOKEN_LIMIT + 1)]
    return {
        "min": ordered[0],
        "p10": percentile(0.10),
        "median": int(statistics.median(ordered)),
        "p90": percentile(0.90),
        "max": ordered[-1],
        "mean": round(statistics.fmean(ordered), 1),
        "total": sum(ordered),
        "histogram": {f"{lo}-{hi - 1}": sum(lo <= v < hi for v in ordered) for lo, hi in bounds},
    }


def build_report(
    run: ChunkRun, config: ChunkingConfig, *, generated_at: str, inputs: Mapping[str, str]
) -> dict[str, Any]:
    flags: dict[str, list[str]] = {}
    for chunk in run.chunks:
        for flag in chunk.flags:
            flags.setdefault(flag, []).append(chunk.chunk_id)
    per_section = Counter(c.section_id for c in run.chunks)
    categories: dict[str, dict[str, int]] = {}
    for chunk in run.chunks:
        entry = categories.setdefault(chunk.category, {"chunks": 0, "tokens": 0})
        entry["chunks"] += 1
        entry["tokens"] += chunk.token_count
    return {
        "generated_at": generated_at,
        "chunker_version": CHUNKER_VERSION,
        "config": config.to_dict(),
        "config_fingerprint": config.fingerprint(),
        "inputs": dict(inputs),
        "counts": run.counts(),
        "tokens": token_statistics([c.token_count for c in run.chunks]),
        "chunks_per_section": dict(sorted(Counter(per_section.values()).items())),
        "categories": dict(sorted(categories.items())),
        "flags": {
            name: {"count": len(ids), "chunk_ids": ids} for name, ids in sorted(flags.items())
        },
        "failures": run.failures,
        "removed": run.removed,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    token_counter_factory: Callable[[str, str], TokenCounter] = load_token_counter,
) -> int:
    parser = argparse.ArgumentParser(description="Split parsed documents into retrieval chunks.")
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error("invalid chunking configuration %s: %s", args.config, exc)
        return 2
    if not args.documents.exists():
        logger.error("no documents at %s; run python -m ingestion.parser first", args.documents)
        return 2
    try:
        documents = load_documents(args.documents)
    except ValueError as exc:
        logger.error("invalid documents %s: %s", args.documents, exc)
        return 2
    try:
        count = token_counter_factory(config.tokenizer_model, config.tokenizer_revision)
    except Exception as exc:  # noqa: BLE001 - network, cache or file errors from the Hub client
        logger.error(
            "cannot load the tokenizer %s@%s: %s: %s",
            config.tokenizer_model,
            config.tokenizer_revision[:12],
            type(exc).__name__,
            exc,
        )
        return 2

    run = chunk_all(documents, config, count, load_previous_hashes(args.out))
    atomic_write(args.out, chunks_jsonl(run.chunks))
    report = build_report(
        run,
        config,
        generated_at=utc_now(),
        inputs={"documents": args.documents.as_posix(), "config": args.config.as_posix()},
    )
    atomic_write(args.report, json_bytes(report))
    counts, tokens = report["counts"], report["tokens"]
    logger.info("wrote %s and %s", args.out, args.report)
    logger.info(
        "documents=%d sections=%d chunks=%d failed=%d new=%d changed=%d unchanged=%d "
        "removed=%d tokens(min/median/max)=%s/%s/%s",
        counts["documents"],
        counts["sections"],
        counts["chunks"],
        counts["failed_documents"],
        counts["new"],
        counts["changed"],
        counts["unchanged"],
        counts["removed"],
        tokens.get("min"),
        tokens.get("median"),
        tokens.get("max"),
    )
    for name, entry in report["flags"].items():
        logger.info("flag %-22s %d chunks", name, entry["count"])
    return 1 if run.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
