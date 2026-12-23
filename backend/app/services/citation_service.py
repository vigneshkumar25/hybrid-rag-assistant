"""Citations (M7): map the model's [S1]-style labels back to documentation URLs and sections.

Only labels that were given to the model count. Labels it invents ([S9] when there were
three excerpts) are removed from the answer text and reported, so the user never sees a
citation that points nowhere.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from backend.app.services.prompt_builder import Source

# [S1]  [S1, S3]  [S1; S2]  [ S2 ]
_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_LABEL = re.compile(r"S\d+")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([.,;:!?])")
_DOUBLE_SPACE = re.compile(r"(?<=\S)[ \t]{2,}")


@dataclass(frozen=True)
class Citation:
    label: str
    chunk_id: str
    page_title: str
    section_heading: str
    url: str  # the section's URL, with its anchor
    similarity: float


@dataclass(frozen=True)
class CitedAnswer:
    text: str
    citations: list[Citation]  # in order of first use
    unknown_labels: list[str]


def resolve_citations(answer: str, sources: Sequence[Source]) -> CitedAnswer:
    by_label = {source.label: source for source in sources}
    used: list[str] = []
    unknown: list[str] = []

    def keep_known(match: re.Match[str]) -> str:
        known = []
        for label in _LABEL.findall(match.group(1)):
            if label in by_label:
                known.append(label)
                if label not in used:
                    used.append(label)
            elif label not in unknown:
                unknown.append(label)
        return f"[{', '.join(known)}]" if known else ""

    text = _GROUP.sub(keep_known, answer)
    if unknown:
        text = _DOUBLE_SPACE.sub(" ", _SPACE_BEFORE_PUNCT.sub(r"\1", text))
    citations = [
        Citation(
            label=label,
            chunk_id=by_label[label].hit.chunk_id,
            page_title=by_label[label].hit.metadata.page_title,
            section_heading=by_label[label].hit.metadata.section_heading,
            url=by_label[label].hit.metadata.section_url,
            similarity=by_label[label].hit.similarity,
        )
        for label in used
    ]
    return CitedAnswer(text=text.strip(), citations=citations, unknown_labels=unknown)
