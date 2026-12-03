"""Tests for live AnswerGenerator discovery evaluation."""
import json
from types import SimpleNamespace

import pytest

from test_evaluate import make_record, write_eval, write_artifact_set


def answer_result(**overrides):
    result = SimpleNamespace(
        answer="- Alpha Scheme [1]",
        citations=[
            {
                "index": 1,
                "slug": "alpha",
                "scheme": "Alpha Scheme",
                "section": "Benefits",
            }
        ],
        best_score=0.9,
        retrieved_chunks=2,
        provider="local",
        language="English",
        abstained=False,
        abstain_reason=None,
        answer_mode="list",
        discovered_schemes=[
            SimpleNamespace(
                slug="alpha",
                scheme="Alpha Scheme",
                passages=[
                    {"id": "alpha::0", "slug": "alpha"},
                    {"id": "alpha::1", "slug": "alpha"},
                ],
            ),
            {
                "slug": "beta",
                "scheme": "Beta Scheme",
                "passages": [{"id": "beta::0", "slug": "beta"}],
            },
        ],
    )
    for key, value in overrides.items():
        setattr(result, key, value)
    return result


def discovery_record(**overrides):
    return make_record(
        id="disc-1",
        question="Which schemes help students?",
        question_type="broad_group",
        scope_policy="open",
        expected_answer_mode="list",
        allowed_slugs=["alpha", "beta"],
        relevant_chunk_ids=["alpha::0"],
        **overrides,
    )


def test_live_discovery_extracts_schemes_passages_citations_and_mode():
    from evaluate import compute_discovery_metrics, evaluate_live_discovery

    class Generator:
        def generate(self, question, language="English"):
            assert question == "Which schemes help students?"
            assert language == "Hindi"
            return answer_result()

    rows = evaluate_live_discovery(Generator(), [discovery_record()], language="Hindi")

    assert rows[0]["returned_slugs"] == ["alpha", "beta"]
    assert rows[0]["retrieved_slugs"] == ["alpha", "alpha", "beta"]
    assert rows[0]["retrieved_chunk_ids"] == ["alpha::0", "alpha::1", "beta::0"]
    assert rows[0]["retrieved_passages"] == [
        {"id": "alpha::0", "slug": "alpha"},
        {"id": "alpha::1", "slug": "alpha"},
        {"id": "beta::0", "slug": "beta"},
    ]
    assert rows[0]["answer_mode"] == "list"
    assert rows[0]["expected_answer_mode"] == "list"
    assert rows[0]["citations_valid"] is True
    assert rows[0]["citations"][0]["valid"] is True
    assert rows[0]["latency_ms"] >= 0
    metrics = compute_discovery_metrics(rows, n=10)
    assert metrics["allowed_scheme_coverage_at_10"] == pytest.approx(1.0)
    assert metrics["relevant_passage_hit_rate"] == pytest.approx(1.0)
    assert metrics["answer_mode_accuracy"] == pytest.approx(1.0)


def test_live_discovery_uses_aligned_baseline_retrieval_for_disabled_mode():
    from evaluate import evaluate_live_discovery

    class Generator:
        def generate(self, question, language="English"):
            return answer_result(
                answer_mode="direct",
                discovered_schemes=None,
                citations=[{"index": 2, "slug": "beta"}],
            )

    retrieval_rows = [
        {
            "id": "disc-1",
            "retrieved_slugs": ["alpha", "beta"],
            "retrieved_chunk_ids": ["alpha::0", "beta::0"],
            "retrieved_passages": [
                {"id": "alpha::0", "slug": "alpha"},
                {"id": "beta::0", "slug": "beta"},
            ],
        }
    ]
    rows = evaluate_live_discovery(
        Generator(), [discovery_record()], retrieval_rows=retrieval_rows
    )

    assert rows[0]["returned_slugs"] == ["alpha", "beta"]
    assert rows[0]["retrieved_chunk_ids"] == ["alpha::0", "beta::0"]
    assert rows[0]["citations"][0]["valid"] is True
    assert rows[0]["citations_valid"] is True


def test_live_discovery_marks_citation_outside_returned_schemes_invalid():
    from evaluate import compute_discovery_metrics, evaluate_live_discovery

    class Generator:
        def generate(self, question, language="English"):
            return answer_result(citations=[{"index": 1, "slug": "unlisted"}])

    rows = evaluate_live_discovery(Generator(), [discovery_record()])
    metrics = compute_discovery_metrics(rows)

    assert rows[0]["citations_valid"] is False
    assert rows[0]["citations"][0]["valid"] is False
    assert metrics["citation_validity_rate"] == pytest.approx(0.0)
    assert metrics["citation_validity_scored_count"] == 1


def test_live_discovery_provider_exception_is_operational_not_abstention():
    from evaluate import compute_discovery_metrics, evaluate_live_discovery

    class Generator:
        def generate(self, question, language="English"):
            raise RuntimeError("Ollama unavailable")

    rows = evaluate_live_discovery(Generator(), [discovery_record()])
    metrics = compute_discovery_metrics(rows)

    assert rows[0]["operational_error"].startswith("RuntimeError:")
    assert rows[0]["abstained"] is None
    assert rows[0]["answer_mode"] is None
    assert rows[0]["citations_valid"] is None
    assert metrics["operational_error_count"] == 1
    assert metrics["answer_mode_scored_count"] == 0


def test_live_discovery_records_provider_failure_hidden_by_fallback():
    from evaluate import compute_discovery_metrics, evaluate_live_discovery

    class FailingLLM:
        def generate_with_citations(self, *args, **kwargs):
            raise RuntimeError("provider OOM")

    class Generator:
        def __init__(self):
            self.llm = FailingLLM()

        def generate(self, question, language="English"):
            try:
                self.llm.generate_with_citations(question, "context", language)
            except RuntimeError:
                pass
            return answer_result()

    generator = Generator()
    original_llm = generator.llm
    rows = evaluate_live_discovery(generator, [discovery_record()])
    metrics = compute_discovery_metrics(rows)

    assert rows[0]["operational_error"] == "RuntimeError: provider OOM"
    assert rows[0]["abstained"] is None
    assert rows[0]["answer"] == "- Alpha Scheme [1]"
    assert metrics["operational_error_count"] == 1
    assert metrics["answer_mode_scored_count"] == 0
    assert generator.llm is original_llm


def test_live_discovery_cli_saves_results_without_legacy_retrieval(
    tmp_path, monkeypatch
):
    import answer
    import evaluate

    artifacts = write_artifact_set(tmp_path, chunk_ids=("alpha::0", "beta::0"))
    eval_path = write_eval(tmp_path / "discovery.jsonl", [discovery_record()])
    run_dir = tmp_path / "live-run"

    class Generator:
        def __init__(self, config_path):
            assert config_path == str(artifacts["config_path"])

        def generate(self, question, language="English"):
            return answer_result()

    monkeypatch.setattr(answer, "AnswerGenerator", Generator)
    monkeypatch.setattr(
        evaluate,
        "evaluate_retrieval",
        lambda *args, **kwargs: pytest.fail("legacy retrieval must not run"),
    )

    rc = evaluate.main(
        config_path=str(artifacts["config_path"]),
        argv=[
            "--eval-set",
            str(eval_path),
            "--live-discovery",
            "--run-dir",
            str(run_dir),
        ],
    )

    assert rc == 0
    rows = json.loads((run_dir / "discovery_results.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert rows[0]["returned_slugs"] == ["alpha", "beta"]
    assert summary["discovery"]["total_questions"] == 1
    assert summary["discovery_n"] == 10
    assert not (run_dir / "retrieval_results.json").exists()
