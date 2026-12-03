"""Offline tests for passage-level metrics and safe evaluation commands."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import write_artifact_set


def make_record(**overrides):
    record = {
        "id": "q-001",
        "question": "What are the benefits of Alpha?",
        "question_type": "named_scheme",
        "allowed_slugs": ["alpha"],
        "relevant_chunk_ids": ["alpha::0"],
        "answerable": True,
        "language": "English",
        "split": "development",
    }
    record.update(overrides)
    return record


def write_eval(path, records):
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return path


def test_load_accuracy_eval_accepts_valid_records(tmp_path):
    from evaluate import load_accuracy_eval

    path = write_eval(
        tmp_path / "eval.jsonl",
        [
            make_record(),
            make_record(
                id="q-002",
                question="Schemes for farmers",
                question_type="broad_group",
                allowed_slugs=["alpha", "beta"],
                relevant_chunk_ids=[],
                answerable=False,
                language="Hindi",
                split="heldout",
            ),
        ],
    )

    records = load_accuracy_eval(
        path, chunk_slugs={"alpha::0": "alpha", "beta::0": "beta"}
    )

    assert len(records) == 2
    assert records[1]["language"] == "Hindi"


def test_load_accuracy_eval_applies_backward_compatible_defaults(tmp_path):
    from evaluate import load_accuracy_eval

    path = write_eval(
        tmp_path / "eval.jsonl",
        [
            make_record(id="named"),
            make_record(
                id="comparison",
                question_type="comparison",
                allowed_slugs=["alpha", "beta"],
                relevant_chunk_ids=["alpha::0", "beta::0"],
            ),
            make_record(
                id="broad",
                question_type="broad_group",
                allowed_slugs=["alpha", "beta"],
            ),
            make_record(
                id="ambiguous",
                question_type="ambiguous",
                allowed_slugs=["alpha", "beta"],
            ),
            make_record(
                id="unanswerable",
                question_type="ambiguous",
                allowed_slugs=["alpha", "beta"],
                relevant_chunk_ids=[],
                answerable=False,
            ),
        ],
    )

    records = load_accuracy_eval(path)

    assert [
        (record["scope_policy"], record["expected_answer_mode"])
        for record in records
    ] == [
        ("closed", "direct"),
        ("closed", "compare"),
        ("open", "list"),
        ("open", "clarify"),
        ("open", "abstain"),
    ]


@pytest.mark.parametrize("scope_policy", ["open", "closed"])
@pytest.mark.parametrize(
    "expected_answer_mode", ["direct", "list", "compare", "clarify", "abstain"]
)
def test_load_accuracy_eval_accepts_explicit_scope_fields(
    tmp_path, scope_policy, expected_answer_mode
):
    from evaluate import load_accuracy_eval

    path = write_eval(
        tmp_path / "eval.jsonl",
        [
            make_record(
                scope_policy=scope_policy,
                expected_answer_mode=expected_answer_mode,
            )
        ],
    )

    record = load_accuracy_eval(path)[0]

    assert record["scope_policy"] == scope_policy
    assert record["expected_answer_mode"] == expected_answer_mode


def test_load_accuracy_eval_rejects_duplicate_ids(tmp_path):
    from evaluate import load_accuracy_eval

    path = write_eval(tmp_path / "eval.jsonl", [make_record(), make_record()])

    with pytest.raises(ValueError, match="duplicate"):
        load_accuracy_eval(path)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"question_type": "unknown"}, "question_type"),
        ({"language": "French"}, "language"),
        ({"split": "test"}, "split"),
        ({"question": " "}, "question"),
        ({"allowed_slugs": "alpha"}, "allowed_slugs"),
        ({"relevant_chunk_ids": "alpha::0"}, "relevant_chunk_ids"),
        ({"relevant_chunk_ids": []}, "relevant_chunk_ids"),
        ({"scope_policy": "partial"}, "scope_policy"),
        ({"scope_policy": None}, "scope_policy"),
        ({"expected_answer_mode": "essay"}, "expected_answer_mode"),
        ({"expected_answer_mode": None}, "expected_answer_mode"),
    ],
)
def test_load_accuracy_eval_rejects_invalid_schema(tmp_path, overrides, match):
    from evaluate import load_accuracy_eval

    path = write_eval(tmp_path / "eval.jsonl", [make_record(**overrides)])

    with pytest.raises(ValueError, match=match):
        load_accuracy_eval(path)


def test_load_accuracy_eval_rejects_unknown_chunk_and_out_of_scope_slug(tmp_path):
    from evaluate import load_accuracy_eval

    path = write_eval(
        tmp_path / "eval.jsonl",
        [make_record(relevant_chunk_ids=["missing::0"])],
    )

    with pytest.raises(ValueError, match="unknown chunk"):
        load_accuracy_eval(
            path,
            chunk_slugs={"alpha::0": "alpha", "beta::0": "beta"},
        )

    path = write_eval(
        tmp_path / "eval.jsonl",
        [make_record(relevant_chunk_ids=["beta::0"], allowed_slugs=["alpha"])],
    )
    with pytest.raises(ValueError, match="outside allowed_slugs"):
        load_accuracy_eval(
            path, chunk_slugs={"alpha::0": "alpha", "beta::0": "beta"}
        )


def test_compute_retrieval_metrics_hand_calculated():
    from evaluate import compute_retrieval_metrics

    rows = [
        {
            "answerable": True,
            "relevant_chunk_ids": ["a", "b"],
            "retrieved_chunk_ids": ["x", "a"],
            "latency_ms": 10.0,
        },
        {
            "answerable": True,
            "relevant_chunk_ids": ["c"],
            "retrieved_chunk_ids": ["c"],
            "latency_ms": 20.0,
        },
        {
            "answerable": True,
            "relevant_chunk_ids": ["d"],
            "retrieved_chunk_ids": [],
            "latency_ms": 30.0,
        },
        {
            "answerable": False,
            "relevant_chunk_ids": [],
            "retrieved_chunk_ids": ["x"],
            "latency_ms": 40.0,
        },
    ]

    metrics = compute_retrieval_metrics(rows, k=5)
    one_hit_ndcg = (1 / math.log2(3)) / (1 + 1 / math.log2(3))

    assert metrics["recall@5"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["ndcg@5"] == pytest.approx((one_hit_ndcg + 1.0) / 3)
    assert metrics["total_answerable"] == 3
    assert metrics["total_unanswerable"] == 1


def test_open_scope_metrics_do_not_treat_unlisted_schemes_as_foreign():
    from evaluate import compute_retrieval_metrics

    rows = [
        {
            "question_type": "broad_group",
            "scope_policy": "open",
            "answerable": True,
            "allowed_slugs": ["alpha", "beta", "delta"],
            "relevant_chunk_ids": ["alpha::0", "beta::0"],
            "retrieved_chunk_ids": ["alpha::0", "gamma::0"],
            "retrieved_slugs": ["alpha", "gamma"],
            "latency_ms": 10.0,
        },
        {
            "question_type": "named_scheme",
            "scope_policy": "closed",
            "answerable": True,
            "allowed_slugs": ["alpha"],
            "relevant_chunk_ids": ["alpha::0"],
            "retrieved_chunk_ids": ["alpha::0"],
            "retrieved_slugs": ["alpha"],
            "latency_ms": 20.0,
        },
    ]

    metrics = compute_retrieval_metrics(rows, k=5)

    # Legacy values retain their original mixed-scope meaning. In particular,
    # the open row still contributes its labeled-passage Recall to recall@5.
    assert metrics["recall@5"] == pytest.approx(0.75)
    assert metrics["foreign_scheme_passage_rate"] == pytest.approx(1 / 3)

    # Closed ranking metrics use only the closed labeled passage.
    assert metrics["closed_question_count"] == 1
    assert metrics["closed_recall@5"] == pytest.approx(1.0)
    assert metrics["closed_mrr"] == pytest.approx(1.0)
    assert metrics["closed_ndcg@5"] == pytest.approx(1.0)
    assert metrics["closed_relevant_passage_hit_rate"] == pytest.approx(1.0)
    assert metrics["closed_foreign_scheme_passage_rate"] == pytest.approx(0.0)

    # Open discovery reports coverage of the allowed list and labeled hits.
    # The unlisted gamma scheme is a neutral diagnostic, not a scope error.
    assert metrics["open_question_count"] == 1
    assert metrics["open_allowed_scheme_coverage"] == pytest.approx(1 / 3)
    assert metrics["allowed_scheme_coverage"] == pytest.approx(1 / 3)
    assert metrics["open_allowed_scheme_hit_rate"] == pytest.approx(1.0)
    assert metrics["open_relevant_passage_hit_rate"] == pytest.approx(1.0)
    assert metrics["open_unlisted_scheme_passage_rate"] == pytest.approx(0.5)
    assert metrics["by_scope"]["open"]["allowed_scheme_coverage"] == (
        pytest.approx(1 / 3)
    )
    assert metrics["scope_metrics"] == metrics["by_scope"]


def test_closed_ranking_metrics_exclude_open_questions():
    from evaluate import compute_retrieval_metrics

    rows = [
        {
            "question_type": "named_scheme",
            "answerable": True,
            "allowed_slugs": ["alpha"],
            "relevant_chunk_ids": ["alpha::0"],
            "retrieved_chunk_ids": ["alpha::0"],
            "retrieved_slugs": ["alpha"],
        },
        {
            # No scope_policy: broad_group must default to open here too.
            "question_type": "broad_group",
            "answerable": True,
            "allowed_slugs": ["beta", "gamma"],
            "relevant_chunk_ids": ["beta::0"],
            "retrieved_chunk_ids": ["unlisted::0"],
            "retrieved_slugs": ["unlisted"],
        },
    ]

    metrics = compute_retrieval_metrics(rows, k=5)

    assert metrics["recall@5"] == pytest.approx(0.5)
    assert metrics["closed_recall@5"] == pytest.approx(1.0)
    assert metrics["closed_mrr"] == pytest.approx(1.0)
    assert metrics["open_relevant_passage_hit_rate"] == pytest.approx(0.0)
    assert metrics["open_allowed_scheme_coverage"] == pytest.approx(0.0)


def test_explicit_scope_policy_overrides_question_type_default():
    from evaluate import compute_retrieval_metrics

    rows = [
        {
            "question_type": "broad_group",
            "scope_policy": "closed",
            "answerable": True,
            "allowed_slugs": ["alpha"],
            "relevant_chunk_ids": ["alpha::0"],
            "retrieved_chunk_ids": ["alpha::0"],
            "retrieved_slugs": ["alpha"],
        },
        {
            "question_type": "named_scheme",
            "scope_policy": "open",
            "answerable": True,
            "allowed_slugs": ["beta"],
            "relevant_chunk_ids": ["beta::0"],
            "retrieved_chunk_ids": ["unlisted::0"],
            "retrieved_slugs": ["unlisted"],
        },
    ]

    metrics = compute_retrieval_metrics(rows, k=5)

    assert metrics["closed_question_count"] == 1
    assert metrics["closed_recall@5"] == pytest.approx(1.0)
    assert metrics["open_question_count"] == 1
    assert metrics["open_relevant_passage_hit_rate"] == pytest.approx(0.0)


def test_compute_retrieval_metrics_p95_uses_nearest_rank():
    from evaluate import compute_retrieval_metrics

    rows = [
        {
            "answerable": True,
            "relevant_chunk_ids": ["a"],
            "retrieved_chunk_ids": ["a"],
            "latency_ms": float(value),
        }
        for value in range(1, 21)
    ]

    assert compute_retrieval_metrics(rows)["latency_ms"]["p95"] == 19.0


def test_compute_answer_metrics_has_no_retrieval_recall_or_mrr():
    from evaluate import compute_answer_metrics

    rows = [
        {
            "answerable": True,
            "abstained": False,
            "citations_valid": True,
            "latency_ms": 100.0,
        },
        {
            "answerable": False,
            "abstained": True,
            "citations_valid": True,
            "latency_ms": 20.0,
        },
    ]

    metrics = compute_answer_metrics(rows)

    assert metrics["abstention_rate"] == pytest.approx(0.5)
    assert metrics["answerable_abstention_rate"] == pytest.approx(0.0)
    assert metrics["unanswerable_abstention_rate"] == pytest.approx(1.0)
    assert metrics["citation_validity_rate"] == pytest.approx(1.0)
    assert not any(key.startswith("recall@") for key in metrics)
    assert "mrr" not in metrics


def test_answer_operational_error_is_not_counted_as_abstention():
    from evaluate import compute_answer_metrics, evaluate_answer_generation

    class FailingGenerator:
        def generate(self, question, language="English"):
            raise RuntimeError("Ollama unavailable")

    rows = evaluate_answer_generation(FailingGenerator(), [make_record()])
    metrics = compute_answer_metrics(rows)

    assert rows[0]["operational_error"].startswith("RuntimeError:")
    assert rows[0]["abstained"] is None
    assert metrics["operational_error_count"] == 1
    assert metrics["abstention_rate"] == 0.0


def test_dry_run_does_not_import_retrieval_or_answer(tmp_path):
    artifacts = write_artifact_set(tmp_path)
    eval_path = write_eval(tmp_path / "eval.jsonl", [make_record()])
    project_root = Path(__file__).resolve().parents[1]
    code = (
        "import evaluate, sys; "
        "rc = evaluate.main(config_path=sys.argv[1], argv=sys.argv[2:]); "
        "print(f'retrieve_loaded={\"retrieve\" in sys.modules}'); "
        "print(f'answer_loaded={\"answer\" in sys.modules}')"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(artifacts["config_path"]),
            "--eval-set",
            str(eval_path),
            "--retrieval-only",
            "--dry-run",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert completed.returncode == 0, completed.stderr
    assert "retrieve_loaded=False" in completed.stdout
    assert "answer_loaded=False" in completed.stdout


def test_evaluate_retrieval_uses_production_resolver_scope(monkeypatch):
    import evaluate
    import retrieve as retrieve_module

    candidate = make_record()
    captured = {}

    def fake_retrieve(question, **kwargs):
        captured.update(kwargs)
        return [], 0.0

    monkeypatch.setattr(retrieve_module, "retrieve", fake_retrieve)
    monkeypatch.setattr(
        "answer.resolve_question_scope",
        lambda resolver, question: (object(), {"resolved-slug"}),
    )

    rows = evaluate.evaluate_retrieval(
        [candidate], resolver=object(), mode="lexical"
    )

    assert captured["slug_filter"] == {"resolved-slug"}
    assert captured["mode"] == "lexical"
    assert captured["rerank"] is False
    assert rows[0]["resolved_scope"] == ["resolved-slug"]
    assert rows[0]["mode"] == "lexical"


def test_evaluate_retrieval_matches_answer_flags_for_resolved_types(monkeypatch):
    import evaluate
    import retrieve as retrieve_module
    from resolve import QuestionType, ResolvedQuestion

    captured = []

    def fake_retrieve(question, **kwargs):
        captured.append(kwargs)
        return [], 0.0

    monkeypatch.setattr(retrieve_module, "retrieve", fake_retrieve)

    class FakeResolver:
        def __init__(self, question_type):
            self.question_type = question_type

        def resolve(self, question):
            return ResolvedQuestion(question_type=self.question_type)

    for question_type in (
        QuestionType.NAMED_SCHEME,
        QuestionType.BROAD_GROUP,
        QuestionType.COMPARISON,
        QuestionType.AMBIGUOUS,
    ):
        evaluate.evaluate_retrieval(
            [make_record()], resolver=FakeResolver(question_type)
        )

    assert [
        (kwargs["rerank"], kwargs["diversify"], kwargs["section_aware"])
        for kwargs in captured
    ] == [
        (True, False, False),
        (False, True, True),
        (False, False, False),
        (False, False, False),
    ]


def test_retrieval_only_saves_results_without_answer_results(tmp_path, monkeypatch):
    import evaluate
    import retrieve as retrieve_module

    artifacts = write_artifact_set(tmp_path, chunk_ids=("alpha::0", "beta::0"))
    eval_path = write_eval(tmp_path / "eval.jsonl", [make_record()])
    run_dir = tmp_path / "run"

    def fake_retrieve(question, **kwargs):
        assert kwargs["slug_filter"] == {"alpha"}
        return (
            [
                {
                    "id": "alpha::0",
                    "text": "Alpha benefit",
                    "scheme": "Alpha",
                    "slug": "alpha",
                    "section": "Benefits",
                    "level": "Central",
                    "state": None,
                    "url": "https://example.test/alpha",
                    "retrieved": "2026-12-03",
                    "score": 0.9,
                }
            ],
            0.9,
        )

    monkeypatch.setattr(retrieve_module, "retrieve", fake_retrieve)
    monkeypatch.setattr(
        "answer.resolve_question_scope",
        lambda resolver, question: (object(), {"alpha"}),
    )
    evaluate.main(
        config_path=str(artifacts["config_path"]),
        argv=[
            "--eval-set",
            str(eval_path),
            "--retrieval-only",
            "--run-dir",
            str(run_dir),
        ],
    )

    assert (run_dir / "retrieval_results.json").exists()
    assert (run_dir / "metrics_summary.json").exists()
    assert not (run_dir / "answer_results.json").exists()
    rows = json.loads((run_dir / "retrieval_results.json").read_text(encoding="utf-8"))
    assert rows[0]["retrieved_chunk_ids"] == ["alpha::0"]