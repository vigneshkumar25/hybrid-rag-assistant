"""Tests for the chunker (M4).

A fake token counter (words and punctuation marks, like the model's pre-tokenizer) keeps
these tests independent of the network and the model files. The real tokenizer is only
used by the CLI, and its output was verified separately (see the implementation log).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ingestion import chunker
from ingestion.chunker import (
    FLAG_BORROWED_CONTEXT,
    FLAG_SPLIT_API,
    FLAG_SPLIT_CODE,
    FLAG_SPLIT_TABLE,
    MODEL_TOKEN_LIMIT,
    ChunkingConfig,
    chunk_all,
    chunk_document,
    context_header,
    group_blocks,
    load_config,
    pack_units,
    split_keeping,
    split_recursive,
)

SCOPE = "https://docs.tenstorrent.com/tt-metal/latest/"
DOC_ID = "tt_metal/guides/guide.html"
REPO_CONFIG = Path(__file__).resolve().parents[2] / "config" / "chunking.json"
_TOKEN = re.compile(r"\w+|[^\w\s]")


def count(text: str) -> int:
    return len(_TOKEN.findall(text))


def config(**overrides: Any) -> ChunkingConfig:
    base = load_config(REPO_CONFIG)
    small = {
        "chunk_size_tokens": 60,
        "chunk_overlap_tokens": 10,
        "min_chunk_tokens": 8,
        "max_chunk_tokens": 100,
    }
    return dataclasses.replace(base, **{**small, **overrides})


def sentences(prefix: str, n: int, words: int = 8) -> str:
    """n sentences of ``words`` unique words each (words + 1 tokens per sentence)."""
    return " ".join(
        " ".join(f"{prefix}{i}w{j}" for j in range(words)).capitalize() + "." for i in range(n)
    )


def para(text: str) -> dict[str, Any]:
    return {"type": "paragraph", "text": text}


def code(body: str, language: str = "cpp") -> dict[str, Any]:
    return {"type": "code", "text": f"```{language}\n{body}\n```", "language": language}


def section(
    anchor: str, blocks: list[dict[str, Any]], path: tuple[str, ...] = ("Guide",)
) -> dict[str, Any]:
    return {
        "section_id": f"{DOC_ID}#{anchor}",
        "anchor": anchor,
        "url": f"{SCOPE}{DOC_ID}#{anchor}",
        "level": len(path),
        "heading": path[-1],
        "heading_path": list(path),
        "parent_heading": path[-2] if len(path) > 1 else None,
        "blocks": blocks,
    }


def document(*sections: dict[str, Any], doc_id: str = DOC_ID) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "doc_id": doc_id,
        "url": SCOPE + doc_id,
        "title": "Guide",
        "category": "getting_started_programming_model",
        "category_label": "Getting started and programming model",
        "breadcrumbs": ["Guides", "Guide"],
        "sections": list(sections),
    }


def body(content: str) -> str:
    """Chunk content without its context line."""
    return content.split("\n\n", 1)[1]


def holder(chunks: list[chunker.Chunk], text: str) -> list[int]:
    return [i for i, c in enumerate(chunks) if text in c.content]


# -- configuration -----------------------------------------------------------------------


def test_repository_config_is_valid_and_pins_the_tokenizer() -> None:
    loaded = load_config(REPO_CONFIG)
    assert loaded.tokenizer_model == "BAAI/bge-small-en-v1.5"
    assert re.fullmatch(r"[0-9a-f]{40}", loaded.tokenizer_revision)
    assert loaded.max_chunk_tokens <= MODEL_TOKEN_LIMIT == 510
    assert loaded.chunk_overlap_tokens < loaded.chunk_size_tokens <= loaded.max_chunk_tokens


# -- recursive character text splitter -----------------------------------------------------


def test_split_keeping_loses_no_character_and_keeps_separators_on_the_left() -> None:
    text = "One. Two!  Three?\nFour"
    parts = split_keeping(text, r"(?<=[.!?])\s+")
    assert parts == ["One. ", "Two!  ", "Three?\n", "Four"]
    assert "".join(parts) == text
    assert split_keeping("ab", "") == ["a", "b"]
    assert split_keeping("\n\nlead", "\n\n") == ["\n\nlead"]  # no whitespace-only part


def test_split_recursive_uses_the_coarsest_separator_that_works() -> None:
    separators = ["\n\n", r"(?<=[.!?])\s+", " ", ""]
    text = "Short one.\n\n" + sentences("a", 3) + "\n\nShort two."

    def fits(t: str) -> bool:
        return count(t) <= 12

    pieces = split_recursive(text, separators, fits)
    assert "".join(pieces) == text
    assert pieces[0] == "Short one.\n\n"  # fitting paragraphs stay whole
    assert pieces[-1] == "Short two."
    assert all(fits(p) for p in pieces)
    assert len(pieces) == 5  # the long paragraph is split into its 3 sentences
    assert split_recursive("abcdefgh", [""], lambda t: len(t) <= 3) == list("abcdefgh")


# -- packing -------------------------------------------------------------------------------


def packer(sizes: list[int]) -> tuple[Any, Any]:
    def size(a: int, b: int) -> int:
        return sum(sizes[a:b])

    return size, size


def test_pack_units_fills_to_the_target_with_overlap() -> None:
    size, own = packer([20, 20, 20, 20])
    ranges = pack_units(4, size, own, target=50, limit=100, overlap=20, minimum=0)
    assert ranges == [(0, 2), (1, 3), (2, 4)]
    no_overlap = pack_units(4, size, own, target=50, limit=100, overlap=0, minimum=0)
    assert no_overlap == [(0, 2), (2, 4)]


def test_pack_units_gives_a_large_unit_its_own_chunk_and_merges_small_ones() -> None:
    size, own = packer([10, 80, 10])
    assert pack_units(3, size, own, target=50, limit=100, overlap=0, minimum=0) == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]
    # A small chunk the packer could not combine within the target is merged within the
    # limit: into the next chunk if possible, else into the previous one.
    for sizes in ([58, 5, 58], [50, 58, 5]):
        size, own = packer(sizes)
        assert pack_units(3, size, own, target=60, limit=100, overlap=0, minimum=0) == [
            (0, 1),
            (1, 2),
            (2, 3),
        ]
        merged = pack_units(3, size, own, target=60, limit=100, overlap=0, minimum=8)
        assert merged == [(0, 1), (1, 3)]
    size, own = packer([58, 5, 58])
    assert pack_units(3, size, own, target=60, limit=62, overlap=0, minimum=8) == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]  # no merge that would exceed the limit


# -- grouping and section chunking -----------------------------------------------------------


def test_group_blocks_binds_introductions_and_explanations() -> None:
    blocks = [
        para("Plain text."),
        para("Run the following:"),
        code("run();"),
        para("This runs it."),
        code("first();"),
        para("Then configure it as follows:"),
        code("second();"),
    ]
    assert group_blocks(blocks) == [[0], [1, 2, 3], [4], [5, 6]]
    assert group_blocks(blocks, keep_intro=False, keep_code=False) == [[i] for i in range(7)]


def test_context_header_joins_breadcrumbs_and_heading_path_once() -> None:
    doc = document()
    assert context_header(doc, section("s", [], ("Guide", "Setup"))) == "Guides > Guide > Setup"


def test_small_section_is_one_chunk_with_context_line_and_metadata() -> None:
    blocks = [para("Hello world."), code("int a = 0;")]
    sec = section("setup", blocks, ("Guide", "Setup"))
    (chunk,) = chunk_document(document(sec), config(), count)
    expected = "Guides > Guide > Setup\n\nHello world.\n\n```cpp\nint a = 0;\n```"
    assert chunk.content == expected
    assert chunk.chunk_id == f"{DOC_ID}#setup::0"
    assert (chunk.source_url, chunk.section_url) == (SCOPE + DOC_ID, f"{SCOPE}{DOC_ID}#setup")
    assert (chunk.page_title, chunk.category) == ("Guide", "getting_started_programming_model")
    assert (chunk.section_heading, chunk.parent_heading) == ("Setup", "Guide")
    assert (chunk.chunk_index, chunk.section_chunk_count) == (0, 1)
    assert chunk.content_hash == "sha256:" + hashlib.sha256(expected.encode()).hexdigest()
    assert chunk.token_count == count(expected)
    assert chunk.block_types == ["paragraph", "code"]
    assert chunk.flags == []


def test_code_stays_with_its_introduction_and_explanation() -> None:
    intro, explanation = "Run the following:", "That loop reads every tile once."
    blocks = [
        para(sentences("a", 3)),
        para(sentences("b", 3)),
        para(intro),
        code("for (int i = 0; i < n; i++) {\n    read(i);\n}"),
        para(explanation),
        para(sentences("c", 3)),
    ]
    chunks = chunk_document(document(section("s", blocks)), config(), count)
    assert len(chunks) > 1
    (held,) = holder(chunks, "read(i);")
    assert intro in chunks[held].content and explanation in chunks[held].content


def test_large_code_block_is_split_at_blank_lines_and_fenced_again() -> None:
    functions = [
        f"int f{i}(int a) {{\n    int b = a + {i};\n    int c = b * {i};\n    return c;\n}}"
        for i in range(6)
    ]
    source = "\n\n".join(functions)
    chunks = chunk_document(document(section("s", [code(source)])), config(), count)
    assert len(chunks) > 1
    for chunk in chunks:
        text = body(chunk.content)
        assert text.startswith("```cpp\n") and text.endswith("\n```")
        assert FLAG_SPLIT_CODE in chunk.flags
        assert chunk.token_count <= 100
    for function in functions:  # cut between functions, indentation kept
        assert len(holder(chunks, function)) >= 1


def test_split_api_entry_repeats_its_signature() -> None:
    signature = "```cpp\nvoid ckernel::pack_tile(uint32_t idst)\n```"
    api_text = "\n\n".join(
        [signature, sentences("d", 4), sentences("e", 4), sentences("f", 4), "Return value: None"]
    )
    block = {"type": "api", "text": api_text, "api": {"name": "pack_tile"}}
    chunks = chunk_document(document(section("s", [block])), config(), count)
    assert len(chunks) > 1
    for chunk in chunks:
        assert body(chunk.content).startswith(signature + "\n\n")
        assert chunk.api_names == ["pack_tile"]
        assert FLAG_SPLIT_API in chunk.flags
    assert "Return value: None" in chunks[-1].content


def test_split_table_repeats_its_header() -> None:
    header = "| Name | Value |\n| --- | --- |"
    rows = "\n".join(f"| row{i} | value{i} |" for i in range(40))
    block = {"type": "table", "text": f"{header}\n{rows}"}
    chunks = chunk_document(document(section("s", [block])), config(), count)
    assert len(chunks) > 1
    for chunk in chunks:
        assert body(chunk.content).startswith(header + "\n| row")
        assert FLAG_SPLIT_TABLE in chunk.flags
    assert all(len(holder(chunks, f"| row{i} |")) >= 1 for i in range(40))


def test_text_with_nested_code_keeps_fences_balanced_when_split() -> None:
    lines = "\n".join(f"  int value{i} = compute({i});" for i in range(40))
    listing = f"- Step one:\n  ```cpp\n{lines}\n  ```\n- Step two."
    chunks = chunk_document(
        document(section("s", [{"type": "list", "text": listing}])), config(), count
    )
    assert len(chunks) > 1
    for chunk in chunks:
        fences = re.findall(r"^[ \t]*```", chunk.content, re.MULTILINE)
        assert len(fences) % 2 == 0, chunk.content
        assert chunk.token_count <= 100
    middle = body(chunks[1].content)
    assert middle.startswith("  ```cpp\n")  # reopened with its indentation and language
    assert all(len(holder(chunks, f"value{i} = compute({i});")) >= 1 for i in range(40))


def test_overlap_repeats_the_last_sentence_of_the_previous_chunk() -> None:
    text = sentences("g", 20)
    sec = section("s", [para(text)])
    with_overlap = chunk_document(document(sec), config(chunk_overlap_tokens=10), count)
    without = chunk_document(document(sec), config(chunk_overlap_tokens=0), count)
    for chunks, shared in ((with_overlap, True), (without, False)):
        assert len(chunks) > 2
        for previous, current in zip(chunks, chunks[1:], strict=False):
            last_sentence = body(previous.content).rsplit(". ", 1)[-1]
            assert body(current.content).startswith(last_sentence) is shared


@pytest.mark.parametrize(("before", "copies"), [(5, 1), (2, 2)])
def test_code_without_explanation_borrows_the_nearest_paragraph(before: int, copies: int) -> None:
    near = sentences("n", 4)  # 36 tokens; does not introduce the code
    snippet = "\n".join(f"int v{i} = {i};" for i in range(9))  # 45 tokens + fences
    blocks = [para(sentences("m", before)), para(near), code(snippet)]
    chunks = chunk_document(document(section("s", blocks)), config(), count)
    (held,) = holder(chunks, "int v8 = 8;")
    assert near in chunks[held].content
    assert FLAG_BORROWED_CONTEXT in chunks[held].flags
    # Alone in its chunk, the paragraph's chunk becomes redundant and is dropped; shared
    # with other text, it is repeated like overlap.
    assert len(holder(chunks, near)) == copies


@pytest.mark.parametrize(("target", "limit"), [(32, 48), (60, 100), (200, 300), (384, 510)])
def test_mixed_content_never_exceeds_the_limit_and_loses_no_word(target: int, limit: int) -> None:
    big_code = "\n".join(f"    call_{i}(arg_{i}, other_{i});" for i in range(60))
    blocks = [
        para(sentences("p", 12)),
        para("Configure it as follows:"),
        code(f"void run() {{\n{big_code}\n}}"),
        para(sentences("q", 3)),
        {
            "type": "list",
            "text": "\n".join(f"- item {i}: {sentences(f'l{i}x', 2)}" for i in range(15)),
        },
        {"type": "note", "text": "Warning: " + sentences("r", 6)},
        {
            "type": "table",
            "text": "| A | B |\n| --- | --- |\n" + "\n".join(f"| a{i} | b{i} |" for i in range(30)),
        },
    ]
    sec = section("mixed", blocks, ("Guide", "Mixed"))
    cfg = config(
        chunk_size_tokens=target,
        max_chunk_tokens=limit,
        chunk_overlap_tokens=target // 4,
        min_chunk_tokens=8,
    )
    chunks = chunk_document(document(sec), cfg, count)
    assert all(c.token_count <= limit for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    words = {w for b in blocks for w in re.findall(r"\w+", b["text"])}
    covered = {w for c in chunks for w in re.findall(r"\w+", c.content)}
    assert words <= covered


def test_chunk_ids_and_hashes_stay_stable_when_another_section_changes() -> None:
    first = section("first", [para(sentences("s", 10))])
    before = chunk_document(
        document(first, section("second", [para("Old text.")])), config(), count
    )
    after = chunk_document(document(first, section("second", [para("New text.")])), config(), count)
    stable = [(c.chunk_id, c.content_hash) for c in before if c.section_id.endswith("#first")]
    assert stable == [
        (c.chunk_id, c.content_hash) for c in after if c.section_id.endswith("#first")
    ]
    assert before[-1].chunk_id == after[-1].chunk_id
    assert before[-1].content_hash != after[-1].content_hash


# -- runs and command line --------------------------------------------------------------------


def test_chunk_all_reports_changes_removals_and_contains_failures() -> None:
    good = document(section("a", [para("Alpha text.")]), section("b", [para("Beta text.")]))
    broken = document(section("x", [para("X.")]), doc_id="tt_metal/broken.html")
    del broken["sections"][0]["section_id"]
    first = chunk_all([good], config(), count)
    previous = {c.chunk_id: c.content_hash for c in first.chunks}
    previous[f"{DOC_ID}#a::0"] = "sha256:old"
    previous[f"{DOC_ID}#gone::0"] = "sha256:gone"
    previous["tt_metal/broken.html#x::0"] = "sha256:kept-while-failing"
    run = chunk_all([good, broken], config(), count, previous)
    counts = run.counts()
    assert (counts["changed"], counts["unchanged"], counts["new"]) == (1, 1, 0)
    assert run.removed == [f"{DOC_ID}#gone::0"]  # a failed page's chunks are not removed
    assert [f["doc_id"] for f in run.failures] == ["tt_metal/broken.html"]
    assert counts["failed_documents"] == 1


def write_inputs(tmp_path: Path, documents: list[dict[str, Any]], **overrides: Any) -> list[str]:
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("".join(json.dumps(d) + "\n" for d in documents), encoding="utf-8")
    config_path = tmp_path / "chunking.json"
    config_path.write_text(json.dumps({**config().to_dict(), **overrides}), encoding="utf-8")
    return [
        "--documents", str(docs_path),
        "--config", str(config_path),
        "--out", str(tmp_path / "chunks.jsonl"),
        "--report", str(tmp_path / "chunk_report.json"),
        "--log-level", "WARNING",
    ]  # fmt: skip


def fake_factory(model: str, revision: str) -> chunker.TokenCounter:
    return count


def test_cli_writes_chunks_and_report_deterministically(tmp_path: Path) -> None:
    args = write_inputs(tmp_path, [document(section("a", [para(sentences("t", 20))]))])
    assert chunker.main(args, token_counter_factory=fake_factory) == 0
    output = (tmp_path / "chunks.jsonl").read_bytes()
    lines = [json.loads(line) for line in output.decode().splitlines()]
    assert len(lines) > 1 and lines[0]["chunk_id"] == f"{DOC_ID}#a::0"
    report = json.loads((tmp_path / "chunk_report.json").read_text(encoding="utf-8"))
    assert report["counts"]["new"] == len(lines)
    assert report["config"]["chunk_size_tokens"] == 60
    assert report["tokens"]["max"] <= 100

    assert chunker.main(args, token_counter_factory=fake_factory) == 0
    assert (tmp_path / "chunks.jsonl").read_bytes() == output
    report = json.loads((tmp_path / "chunk_report.json").read_text(encoding="utf-8"))
    assert report["counts"]["unchanged"] == len(lines)
