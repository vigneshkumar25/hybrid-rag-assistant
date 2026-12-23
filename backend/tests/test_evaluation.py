"""Evaluation scoring (M12): ranks, hit rates, answer-word check, intervals."""

from __future__ import annotations

from types import SimpleNamespace

from evaluation.retrieval_eval import score_question, wilson


def hit(rank: int, doc_id: str, content: str, similarity: float = 0.8) -> SimpleNamespace:
    meta = SimpleNamespace(doc_id=doc_id, page_title=doc_id, section_heading="s")
    return SimpleNamespace(
        rank=rank, chunk_id=f"{doc_id}::{rank}", content=content, metadata=meta,
        similarity=similarity,
    )  # fmt: skip


def test_scores_follow_the_first_expected_chunk_and_the_answer_words() -> None:
    question = {"id": "q", "type": "multi", "category": "c", "question": "?",
                "expected_pages": ["A", "B"], "expected_doc_ids": ["a", "b"],
                "answer_terms": ["get_arg_val", "setruntimeargs"]}  # fmt: skip
    hits = [hit(1, "x", "Lab text"), hit(2, "a", "use get_arg_val<T>(i)"),
            hit(3, "y", "SetRuntimeArgs(program, ...)")] + [hit(r, "z", "") for r in range(4, 11)]  # fmt: skip
    row = score_question(question, hits)
    assert row["first_expected_rank"] == 2 and row["rr"] == 0.5
    assert (row["hit@1"], row["hit@3"], row["recall@5"]) == (0, 1, 0.5)
    assert row["answer@5"] == 1 and row["missing_terms"] == []


def test_wilson_interval_brackets_the_share_and_stays_in_range() -> None:
    low, high = wilson(36, 40)
    assert 0.76 < low < 0.9 < high < 0.97
    assert wilson(40, 40)[1] == 1.0 and wilson(0, 0) == (0.0, 0.0)


def test_fusion_page_cap_and_ragas_precision() -> None:
    from evaluation.grade_answers import context_precision
    from evaluation.retrieval_experiments import cap_per_page, rrf, sign_test

    assert rrf([0, 1, 2], [2, 0, 1])[:2] == [0, 2]  # in both lists near the top wins
    assert cap_per_page([0, 1, 2, 3], ["a", "a", "b", "a"], 1) == [0, 2]
    assert context_precision([True, False, True]) == (1 + 2 / 3) / 2
    assert context_precision([False, False]) == 0.0 and context_precision([]) is None
    assert sign_test(0, 0) == 1.0 and sign_test(0, 5) == 0.062
