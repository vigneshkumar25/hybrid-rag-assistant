"""Parser: sections, blocks, API extraction, exclusions, links, failures, duplicates, changes.

Synthetic pages reproduce the real markup patterns (Sphinx + Read-the-Docs theme, as
surveyed on the 69 crawled pages on 2026-12-08). Real pages are not copied into the
repository, so third-party content is not redistributed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import ingestion.parser as parser_module
from ingestion.crawler import PageState, save_state
from ingestion.file_utils import sha256_digest
from ingestion.html_utils import main_content_hash, parse_html
from ingestion.parser import (
    MIN_DUPLICATE_SECTION_CHARS,
    ParsedPage,
    load_previous_hashes,
    main,
    parse_all,
    parse_page,
)

SCOPE = "https://docs.example.com/tt-metal/latest/tt-metalium/"
GLYPH = ""
NAV_MARKERS = ("SIDEBAR-NAV-TEXT", "TOPNAV-TEXT", "FOOTER-TEXT", "BREADCRUMB-TEXT")


def page(main_html: str | None, title: str = "Page") -> bytes:
    main = f'<div class="document" role="main"><div itemprop="articleBody">{main_html}</div></div>'
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/>
<title>{title} — TT-Metalium documentation</title><script>var tracking = 1;</script></head>
<body><nav class="tt-top-nav">TOPNAV-TEXT</nav>
<div class="wy-menu wy-menu-vertical"><ul><li><a href="x.html">SIDEBAR-NAV-TEXT</a></li></ul></div>
<div role="navigation"><ul class="wy-breadcrumbs"><li class="breadcrumb-item">BREADCRUMB-TEXT</li></ul></div>
{main if main_html is not None else ""}
<footer>FOOTER-TEXT</footer></body></html>""".encode()


API_MAIN = f"""<section id="cb-wait-front"><h1>cb_wait_front<a class="headerlink" href="#cb-wait-front">{GLYPH}</a></h1>
<dl class="cpp function"><dt class="sig sig-object cpp" id="_CPPv413cb_wait_front7int32_t7int32_t">
<span class="target" id="t1"></span><span class="kt"><span class="pre">void</span></span> <span class="sig-name descname"><span class="n"><span class="pre">cb_wait_front</span></span></span><span class="sig-paren">(</span><span class="n"><span class="pre">int32_t</span></span> <span class="n sig-param"><span class="pre">operand</span></span>, <span class="n"><span class="pre">int32_t</span></span> <span class="n sig-param"><span class="pre">num_pages</span></span><span class="sig-paren">)</span><br/><a class="headerlink" href="#_CPPv4">{GLYPH}</a></dt>
<dd><p>A blocking call that waits for tiles. Pair it with <a class="reference internal" href="cb_pop_front.html#pop"><span class="std std-ref">cb_pop_front()</span></a>.</p>
<p>Return value: None</p><p></p>
<div class="tt-api-param-list colwidths-auto docutils container">
<p class="tt-api-param-row"><span class="tt-api-param-name">Argument </span><span class="tt-api-param-desc">Description </span></p>
<p class="tt-api-param-row"><span class="tt-api-param-name">cb_id </span><span class="tt-api-param-desc">The index of the circular buffer (CB) </span></p>
<p class="tt-api-param-row"><span class="tt-api-param-name">num_tiles </span><span class="tt-api-param-desc">The number of tiles to wait for </span></p>
</div></dd></dl></section>"""

TEMPLATE_API_MAIN = """<section id="add-binary-tile"><h1>add_binary_tile</h1>
<dl class="cpp function"><dt class="sig sig-object cpp" id="_CPPv4add">
<span class="k"><span class="pre">template</span></span><span class="p"><span class="pre">&lt;</span></span><span class="kt"><span class="pre">bool</span></span><span class="w"> </span><span class="sig-name descname"><span class="n"><span class="pre">is_fp32_dest_acc_en</span></span></span><span class="p"><span class="pre">&gt;</span></span><br/>
<span class="kt"><span class="pre">void</span></span><span class="w"> </span><span class="sig-prename descclassname"><span class="n"><span class="pre">ckernel</span></span><span class="p"><span class="pre">::</span></span></span><span class="sig-name descname"><span class="n"><span class="pre">add_binary_tile</span></span></span><span class="sig-paren">(</span><span class="kt"><span class="pre">uint32_t</span></span><span class="w"> </span><span class="n sig-param"><span class="pre">idst0</span></span><span class="sig-paren">)</span><br/></dt>
<dd><p>Adds two tiles in DST.</p>
<dl class="field-list simple"><dt class="field-odd">Template Parameters<span class="colon">:</span></dt><dd class="field-odd"><ul class="simple">
<li><p><span class="tt-api-param-name"><strong>is_fp32_dest_acc_en</strong></span><span class="tt-api-param-desc">Enables fp32 DEST accumulation.</span></p></li>
</ul></dd></dl></dd></dl></section>"""

MACRO_MAIN = """<section id="ct"><h1>get_compile_time_arg_val</h1>
<dl class="cpp macro"><dt class="sig sig-object cpp" id="c.get_compile_time_arg_val"><span class="sig-name descname"><span class="n"><span class="pre">get_compile_time_arg_val</span></span></span><span class="sig-paren">(</span><span class="n"><span class="pre">arg_idx</span></span><span class="sig-paren">)</span><br/></dt>
<dd><p>Returns a compile-time argument.</p><p>Return value: constexpr uint32_t</p></dd></dl>
<dl><dt class="sig sig-object cpp"><em><span class="pre">Deprecated:</span></em></dt><dd><p>Use <code class="docutils literal notranslate"><a class="reference internal" href="reg_api.html#x"><span class="std std-ref"><span class="pre">tile_regs_acquire()</span></span></a></code> instead.</p></dd></dl>
</section>"""

GUIDE_MAIN = """<section id="guide"><h1>Guide</h1>
<p>Intro with <code class="docutils literal notranslate"><span class="pre">noc_async_read</span></code> and <cite>CMD_BUF</cite>.</p>
<nav class="contents" id="toc"><p class="topic-title">Table of Contents</p><ul><li><a href="#setup">Setup</a></li></ul></nav>
<script>steal()</script><div hidden="">HIDDEN-DIV-TEXT</div><p style="display: none">INVISIBLE-TEXT</p><!-- COMMENT-TEXT -->
<section id="setup"><h2>Setup</h2>
<div class="highlight-c++ notranslate"><div class="highlight"><pre><span class="k">for</span> (int i = 0; i &lt; n; i++) {
    noc_async_read(src, dst, size);
}
</pre></div></div>
<p>The loop above reads <strong>every</strong> tile.</p>
<section id="details"><h3>Details</h3>
<ol class="arabic simple"><li><p>First step</p></li><li><p>Second step</p><ul><li><p>Nested item</p></li></ul></li></ol>
<div class="admonition warning"><p class="admonition-title">Warning</p><p>Do not mix APIs.</p></div>
<table class="docutils align-default"><thead><tr><th><p>Scenario</p></th><th><p>Option</p></th></tr></thead>
<tbody><tr><td><p>Default</p></td><td><p><code class="docutils literal notranslate"><span class="pre">a|b</span></code></p></td></tr></tbody></table>
<figure class="align-center"><img alt="tile layout" src="../_images/x.webp"/><figcaption><p><span class="caption-text">A 32x32 tile.</span></p></figcaption></figure>
<blockquote><div><ul class="simple"><li><p>quoted item</p></li></ul></div></blockquote>
<p>Links: <a class="reference external" href="https://github.com/tenstorrent/tt-metal">repo</a>, <a class="reference internal" href="../apis/other.html#sec">other</a>, <a href="#setup">same page</a>, <a href="mailto:x@example.com">mail</a>.</p>
</section></section>
<section id="only-heading"><h2>Only heading</h2></section>
</section>"""


def parse(main_html: str, rel: str = "tt_metal/guides/guide.html") -> ParsedPage:
    return parse_page(page(main_html), url=SCOPE + rel, doc_id=rel, scope_prefix=SCOPE)


def by_anchor(parsed: ParsedPage) -> dict[str | None, Any]:
    return {section.anchor: section for section in parsed.sections}


# -- structure ------------------------------------------------------------------------


def test_sections_follow_the_heading_hierarchy_and_keep_block_order() -> None:
    parsed = parse(GUIDE_MAIN)
    sections = by_anchor(parsed)

    assert list(sections) == ["guide", "setup", "details"]  # "Only heading" has no content
    assert [(s.level, s.heading_path) for s in parsed.sections] == [
        (1, ["Guide"]),
        (2, ["Guide", "Setup"]),
        (3, ["Guide", "Setup", "Details"]),
    ]
    details = sections["details"].to_dict()
    assert details["parent_heading"] == "Setup"
    assert details["section_id"] == "tt_metal/guides/guide.html#details"
    assert details["url"] == SCOPE + "tt_metal/guides/guide.html#details"
    # code comes before its explanation on this site: the order must survive
    assert [b.type for b in sections["setup"].blocks] == ["code", "paragraph"]
    assert parsed.title == "Guide"


def test_block_rendering() -> None:
    sections = by_anchor(parse(GUIDE_MAIN))
    intro, setup, details = sections["guide"], sections["setup"], sections["details"]

    assert intro.text == "Intro with `noc_async_read` and CMD_BUF."
    code = setup.blocks[0]
    assert code.language == "cpp"
    assert code.text == (
        "```cpp\nfor (int i = 0; i < n; i++) {\n    noc_async_read(src, dst, size);\n}\n```"
    )
    assert setup.blocks[1].text == "The loop above reads every tile."
    texts: dict[str, str] = {}
    for b in details.blocks:  # first block of each type (the blockquote adds a second list)
        texts.setdefault(b.type, b.text)
    assert texts["list"] == "1. First step\n2. Second step\n   - Nested item"
    assert texts["note"] == "Warning: Do not mix APIs."
    assert texts["table"] == "| Scenario | Option |\n| --- | --- |\n| Default | `a\\|b` |"
    assert texts["figure"] == "[Figure: A 32x32 tile.]"
    assert "- quoted item" in details.text
    assert [b.kind for b in details.blocks if b.type == "note"] == ["warning"]


def test_navigation_hidden_and_unsafe_content_is_excluded() -> None:
    parsed = parse(GUIDE_MAIN)
    text = json.dumps([s.to_dict() for s in parsed.sections], ensure_ascii=False)
    for marker in (*NAV_MARKERS, "Table of Contents", "steal()", "tracking"):
        assert marker not in text
    for marker in ("HIDDEN-DIV-TEXT", "INVISIBLE-TEXT", "COMMENT-TEXT", GLYPH):
        assert marker not in text
    assert parsed.stats["removed_elements"] >= 4  # nav, script, hidden div, display:none


def test_authored_in_page_table_of_contents_is_dropped_but_real_lists_are_kept() -> None:
    toc = """<section id="g"><h1>Guide</h1><p>Intro.</p>
<section id="table-of-contents"><h2>Table of Contents</h2>
<ol><li><p><a href="#overview">Overview</a></p><ul><li><p><a href="#noc">NoC</a></p></li></ul></li></ol></section>
<section id="see-also"><h2>See also</h2><ul><li><p><a href="other.html">Other page</a></p></li></ul></section>
<section id="steps"><h2>Steps</h2><ul><li><p><a href="#overview">Overview</a> explains the setup.</p></li></ul></section>
<section id="overview"><h2>Overview</h2><p>Real content.</p></section></section>"""
    parsed = parse(toc)
    assert [s.anchor for s in parsed.sections] == ["g", "see-also", "steps", "overview"]
    assert parsed.stats["toc_sections_removed"] == 1


def test_links_are_absolute_classified_and_exclude_same_page_anchors() -> None:
    details = by_anchor(parse(GUIDE_MAIN))["details"]
    assert details.links == [
        {"text": "repo", "url": "https://github.com/tenstorrent/tt-metal", "internal": False},
        {"text": "other", "url": SCOPE + "tt_metal/apis/other.html#sec", "internal": True},
    ]


# -- API entries ----------------------------------------------------------------------------


def test_function_signature_parameters_and_return_value() -> None:
    rel = "tt_metal/apis/kernel_apis/circular_buffers/cb_wait_front.html"
    parsed = parse(API_MAIN, rel)
    (section,) = parsed.sections
    (block,) = section.blocks
    api = block.api
    assert api is not None

    assert (block.type, block.kind, api.kind, api.name) == (
        "api",
        "function",
        "function",
        "cb_wait_front",
    )
    assert api.signatures == ["void cb_wait_front(int32_t operand, int32_t num_pages)"]
    assert api.returns == "None"
    assert [(p.name, p.description) for p in api.parameters] == [
        ("cb_id", "The index of the circular buffer (CB)"),
        ("num_tiles", "The number of tiles to wait for"),
    ]
    assert api.anchor == "_CPPv413cb_wait_front7int32_t7int32_t"
    assert api.url == SCOPE + rel + "#_CPPv413cb_wait_front7int32_t7int32_t"
    assert block.text == (
        "```cpp\nvoid cb_wait_front(int32_t operand, int32_t num_pages)\n```\n\n"
        "A blocking call that waits for tiles. Pair it with cb_pop_front().\n\n"
        "Return value: None\n\n"
        "Parameters:\n"
        "- cb_id: The index of the circular buffer (CB)\n"
        "- num_tiles: The number of tiles to wait for"
    )
    assert parsed.api_names == ["cb_wait_front"]
    assert (
        section.links[0]["url"]
        == SCOPE + "tt_metal/apis/kernel_apis/circular_buffers/cb_pop_front.html#pop"
    )


def test_template_signature_and_template_parameters() -> None:
    (section,) = parse(TEMPLATE_API_MAIN).sections
    api = section.blocks[0].api
    assert api is not None
    assert api.name == "add_binary_tile"  # not the template parameter name
    assert api.signatures == [
        "template<bool is_fp32_dest_acc_en>\nvoid ckernel::add_binary_tile(uint32_t idst0)"
    ]
    assert [(p.name, p.description) for p in api.template_parameters] == [
        ("is_fp32_dest_acc_en", "Enables fp32 DEST accumulation.")
    ]
    assert "Template Parameters:\n- is_fp32_dest_acc_en: Enables fp32 DEST accumulation." in (
        section.text
    )


KIND_PARAMS_MAIN = """<section id="pack-tile"><h1>pack_tile</h1>
<dl class="cpp function"><dt class="sig sig-object cpp" id="_CPPv4pack"><span class="kt"><span class="pre">void</span></span><span class="w"> </span><span class="sig-name descname"><span class="n"><span class="pre">pack_tile</span></span></span><span class="sig-paren">(</span><span class="kt"><span class="pre">uint32_t</span></span><span class="w"> </span><span class="n sig-param"><span class="pre">ifrom_dst</span></span><span class="sig-paren">)</span><br/></dt>
<dd><p>Copies a tile.</p><p>Return value: None</p>
<div class="tt-api-param-list colwidths-auto docutils container">
<p class="tt-api-param-row"><span class="tt-api-param-name">Param Type </span><span class="tt-api-param-desc">Name </span></p>
<p class="tt-api-param-row"><span class="tt-api-param-name">Template </span><span class="tt-api-param-desc">out_of_order_output </span></p>
<p class="tt-api-param-row"><span class="tt-api-param-name">Function </span><span class="tt-api-param-desc">ifrom_dst </span></p>
</div></dd></dl></section>"""


def test_param_type_layout_maps_kind_and_name_without_a_header_row() -> None:
    # Some pages list parameters as "Param Type | Name" (Template/Function + name, no
    # description) instead of "Argument | Description".
    (section,) = parse(KIND_PARAMS_MAIN).sections
    api = section.blocks[0].api
    assert api is not None
    assert [(p.name, p.description) for p in api.parameters] == [("ifrom_dst", "")]
    assert [(p.name, p.description) for p in api.template_parameters] == [
        ("out_of_order_output", "")
    ]
    assert "Template parameters:\n- out_of_order_output\nParameters:\n- ifrom_dst" in section.text
    assert "Param Type" not in section.text


def test_macro_and_definition_list() -> None:
    (section,) = parse(MACRO_MAIN).sections
    macro, deprecated = section.blocks
    assert macro.api is not None
    assert (macro.kind, macro.api.name, macro.api.returns) == (
        "macro",
        "get_compile_time_arg_val",
        "constexpr uint32_t",
    )
    assert macro.api.signatures == ["get_compile_time_arg_val(arg_idx)"]
    assert deprecated.type == "definitions"
    assert deprecated.text == "Deprecated: Use `tile_regs_acquire()` instead."


# -- the run over the crawled copies ----------------------------------------------------------


class Site:
    """Raw files, crawl state and manifest on disk, as the crawler would leave them."""

    def __init__(self, root: Path) -> None:
        self.raw_dir = root / "raw" / "html"
        self.states: dict[str, PageState] = {}
        self.pages: list[dict[str, Any]] = []

    def add(self, rel: str, body: bytes, category: str = "compute_apis") -> None:
        path = self.raw_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        url = SCOPE + rel
        self.states[url] = PageState(
            url=url,
            raw_file=rel,
            raw_sha256=sha256_digest(body),
            content_hash=main_content_hash(parse_html(body)),
            content_type="text/html; charset=utf-8",
            crawl_status="crawled",
            last_success_at="2026-12-08T10:00:00Z",
        )
        self.pages.append({"url": url, "category": category, "reason": "test"})

    def manifest(self) -> dict[str, Any]:
        return {
            "scope_prefix": SCOPE,
            "summary": {"per_category": {"compute_apis": {"label": "Compute APIs"}}},
            "pages": self.pages,
        }

    def run(self, previous: dict[str, str] | None = None) -> parser_module.ParseRun:
        return parse_all(self.manifest(), self.states, self.raw_dir, previous or {})


@pytest.fixture
def site(tmp_path: Path) -> Site:
    return Site(tmp_path)


def test_documents_carry_page_metadata_and_provenance(site: Site) -> None:
    site.add("a/cb_wait_front.html", page(API_MAIN))
    site.add("b/guide.html", page(GUIDE_MAIN))

    run = site.run()

    assert run.counts()["parsed"] == 2 and not run.failed
    doc = run.documents[0]
    state = site.states[SCOPE + "a/cb_wait_front.html"]
    assert doc["doc_id"] == "a/cb_wait_front.html"
    assert (doc["url"], doc["title"]) == (SCOPE + "a/cb_wait_front.html", "cb_wait_front")
    assert (doc["category"], doc["category_label"]) == ("compute_apis", "Compute APIs")
    assert doc["source"] == {
        "content_hash": state.content_hash,
        "raw_sha256": state.raw_sha256,
        "crawled_at": "2026-12-08T10:00:00Z",
        "crawl_status": "crawled",
    }
    assert doc["parsed_hash"].startswith("sha256:")
    assert json.loads(json.dumps(doc)) == doc  # JSON-serializable


def test_change_detection_against_the_previous_output(site: Site) -> None:
    site.add("a/one.html", page(API_MAIN))
    site.add("a/two.html", page(GUIDE_MAIN))
    first = site.run()
    previous = {d["doc_id"]: d["parsed_hash"] for d in first.documents}
    assert [p.change for p in first.pages] == ["new", "new"]

    assert [p.change for p in site.run(previous).pages] == ["unchanged", "unchanged"]

    changed = page(GUIDE_MAIN.replace("Do not mix APIs.", "Never mix APIs."))
    site.pages.pop()
    site.add("a/two.html", changed)
    run = site.run(previous | {"a/gone.html": "sha256:old"})
    assert [p.change for p in run.pages] == ["unchanged", "changed"]
    assert run.removed == ["a/gone.html"]


def test_duplicate_pages_and_sections_are_dropped_and_reported(site: Site) -> None:
    shared = "<p>" + "Shared paragraph text. " * 6 + "</p>"
    assert len(shared) > MIN_DUPLICATE_SECTION_CHARS
    site.add("one.html", page(GUIDE_MAIN))
    site.add("copy.html", page(GUIDE_MAIN))  # same content, other URL
    site.add(
        "a.html",
        page(
            f'<section id="s"><h1>A</h1>{shared}</section><section id="u"><h1>U</h1><p>unique a</p></section>'
        ),
    )
    site.add(
        "b.html",
        page(
            f'<section id="s"><h1>B</h1>{shared}</section><section id="v"><h1>V</h1><p>unique b</p></section>'
        ),
    )

    run = site.run()

    statuses = {p.doc_id: p.status for p in run.pages}
    assert statuses == {
        "one.html": "parsed",
        "copy.html": "duplicate",
        "a.html": "parsed",
        "b.html": "parsed",
    }
    assert run.duplicate_sections == [{"section_id": "b.html#s", "duplicate_of": "a.html#s"}]
    b_doc = next(d for d in run.documents if d["doc_id"] == "b.html")
    assert [s["anchor"] for s in b_doc["sections"]] == ["v"]


# -- command line ---------------------------------------------------------------------------


def test_cli_writes_jsonl_and_report_deterministically(site: Site, tmp_path: Path) -> None:
    site.add("a/cb_wait_front.html", page(API_MAIN))
    site.add("b/guide.html", page(GUIDE_MAIN))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(site.manifest()), encoding="utf-8")
    state_path = tmp_path / "raw" / "crawl_state.json"
    save_state(state_path, site.states, {"status": "complete"})
    out, report = tmp_path / "processed" / "documents.jsonl", tmp_path / "processed" / "report.json"
    args = [
        "--manifest",
        str(manifest_path),
        "--state",
        str(state_path),
        "--raw-dir",
        str(site.raw_dir),
        "--out",
        str(out),
        "--report",
        str(report),
        "--log-level",
        "WARNING",
    ]

    assert main(args) == 0
    first = out.read_bytes()
    lines = first.decode("utf-8").splitlines()
    assert [json.loads(line)["doc_id"] for line in lines] == [
        "a/cb_wait_front.html",
        "b/guide.html",
    ]
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["counts"]["parsed"] == 2 and summary["counts"]["new"] == 2
    assert summary["totals"]["blocks_by_type"]["api"] == 1

    assert main(args) == 0
    assert out.read_bytes() == first  # same input, byte-identical output
    assert json.loads(report.read_text(encoding="utf-8"))["counts"]["unchanged"] == 2
    assert load_previous_hashes(out) == {
        json.loads(line)["doc_id"]: json.loads(line)["parsed_hash"] for line in lines
    }
