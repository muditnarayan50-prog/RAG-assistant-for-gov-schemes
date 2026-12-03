"""Offline tests for open discovery metrics and the draft question set."""
import json
from collections import Counter
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def discovery_row(**overrides):
    row = {
        "id": "discovery-001",
        "question_type": "broad_group",
        "scope_policy": "open",
        "answerable": True,
        "allowed_slugs": ["alpha", "beta"],
        "relevant_chunk_ids": ["alpha::0", "beta::0"],
        "returned_slugs": ["alpha", "new-scheme", "alpha", "gamma"],
        "retrieved_chunk_ids": ["alpha::0", "new-scheme::0"],
        "expected_answer_mode": "list",
        "answer_mode": "list",
    }
    row.update(overrides)
    return row


def load_draft_records():
    path = PROJECT_ROOT / "data" / "eval_discovery.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_discovery_metrics_accept_scheme_and_passage_results():
    from evaluate import compute_discovery_metrics

    rows = [
        discovery_row(),
        discovery_row(
            id="discovery-002",
            allowed_slugs=["alpha", "beta"],
            relevant_chunk_ids=["beta::0"],
            returned_slugs=None,
            passages=[
                {"id": "beta::0", "slug": "beta"},
                {"id": "beta::1", "slug": "beta"},
            ],
            expected_answer_mode="clarify",
            answer_mode="list",
        ),
    ]

    metrics = compute_discovery_metrics(rows, n=3)

    # First row covers 1/2 allowed schemes and returns 3 distinct schemes.
    # Second covers 1/2, has one distinct scheme, and also hits its passage.
    assert metrics["distinct_schemes_returned"] == pytest.approx(2.0)
    assert metrics["distinct_schemes_returned_total"] == 4
    assert metrics["allowed_scheme_coverage_at_n"] == pytest.approx(0.5)
    assert metrics["allowed_scheme_coverage_at_3"] == pytest.approx(0.5)
    assert metrics["relevant_passage_hit_rate"] == pytest.approx(1.0)
    assert metrics["answer_mode_accuracy"] == pytest.approx(0.5)
    assert metrics["answer_mode_scored_count"] == 2


def test_discovery_metrics_support_retrieved_slug_and_passage_id_inputs():
    from evaluate import compute_discovery_metrics

    metrics = compute_discovery_metrics(
        [
            discovery_row(
                returned_slugs=None,
                retrieved_slugs=["alpha", "alpha", "unlisted"],
                retrieved_chunk_ids=["alpha::0", "alpha::1", "unlisted::0"],
            )
        ],
        n=2,
    )

    assert metrics["distinct_schemes_returned"] == pytest.approx(2.0)
    assert metrics["allowed_scheme_coverage_at_n"] == pytest.approx(0.5)
    assert metrics["relevant_passage_hit_rate"] == pytest.approx(1.0)


def test_empty_discovery_results_have_zero_rates_not_errors():
    from evaluate import compute_discovery_metrics

    metrics = compute_discovery_metrics(
        [discovery_row(returned_slugs=[], retrieved_chunk_ids=[])]
    )

    assert metrics["total_questions"] == 1
    assert metrics["distinct_schemes_returned"] == 0.0
    assert metrics["allowed_scheme_coverage_at_n"] == 0.0
    assert metrics["relevant_passage_hit_rate"] == 0.0
    assert metrics["answer_mode_accuracy"] == 1.0
    assert compute_discovery_metrics([]) == {}


def test_open_discovery_does_not_treat_unlisted_schemes_as_errors():
    from evaluate import compute_discovery_metrics

    metrics = compute_discovery_metrics(
        [
            discovery_row(
                allowed_slugs=["alpha"],
                returned_slugs=["new-scheme"],
                retrieved_chunk_ids=[],
                citations=[{"slug": "new-scheme", "valid": True}],
            )
        ]
    )

    assert metrics["open_unlisted_scheme_rate"] == pytest.approx(1.0)
    assert metrics["foreign_scheme_passage_rate"] == pytest.approx(0.0)
    assert metrics["operational_error_count"] == 0
    assert metrics["citation_validity_by_scheme"]["new-scheme"]["valid"] == 1
    assert metrics["citation_validity_by_scheme"]["new-scheme"]["total"] == 1


def test_citation_validity_is_grouped_by_scheme_when_present():
    from evaluate import compute_discovery_metrics

    metrics = compute_discovery_metrics(
        [
            discovery_row(
                citations=[
                    {"slug": "alpha", "valid": True},
                    {"slug": "alpha", "valid": False},
                    {"slug": "beta", "citation_valid": True},
                ]
            ),
            discovery_row(
                id="discovery-002",
                citations=[
                    {"slug": "alpha", "valid": True},
                    {"slug": "beta"},
                ],
            ),
        ]
    )

    assert metrics["citation_validity_by_scheme"] == {
        "alpha": {"valid": 2, "total": 3, "rate": pytest.approx(2 / 3)},
        "beta": {"valid": 1, "total": 1, "rate": 1.0},
    }
    assert metrics["citation_validity_scored_count"] == 4


def test_answer_mode_accuracy_uses_only_labeled_answer_modes():
    from evaluate import compute_discovery_metrics

    metrics = compute_discovery_metrics(
        [
            discovery_row(expected_answer_mode="list", answer_mode="list"),
            discovery_row(id="two", expected_answer_mode="clarify", answer_mode="list"),
            discovery_row(id="three", expected_answer_mode=None, answer_mode="list"),
            discovery_row(id="four", expected_answer_mode="list", answer_mode=None),
        ]
    )

    assert metrics["answer_mode_accuracy"] == pytest.approx(0.5)
    assert metrics["answer_mode_scored_count"] == 2
    assert metrics["answer_mode_labeled_count"] == 3


def test_discovery_metrics_use_row_level_citation_validity_for_each_cited_scheme():
    from evaluate import compute_discovery_metrics

    metrics = compute_discovery_metrics(
        [
            discovery_row(
                citations=[{"slug": "alpha"}, {"slug": "new-scheme"}],
                citations_valid=False,
            )
        ]
    )

    assert metrics["citation_validity_by_scheme"]["alpha"]["rate"] == 0.0
    assert metrics["citation_validity_by_scheme"]["new-scheme"]["total"] == 1


def test_compute_metrics_dispatches_discovery_results_without_changing_legacy_path():
    from evaluate import compute_discovery_metrics, compute_metrics

    rows = [
        discovery_row(
            schemes=[
                {"slug": "alpha", "passages": [{"id": "alpha::0", "slug": "alpha"}]},
                {"slug": "new-scheme", "passages": []},
            ],
            returned_slugs=None,
            retrieved_chunk_ids=None,
        )
    ]

    assert compute_metrics(rows, k=5) == compute_discovery_metrics(rows, n=5)


def test_nested_schemes_apply_cutoff_to_schemes_not_their_passages():
    from evaluate import compute_discovery_metrics

    schemes = [
        {
            "slug": slug,
            "passages": [
                {"id": f"{slug}::0", "slug": slug},
                {"id": f"{slug}::1", "slug": slug},
            ],
        }
        for slug in ["alpha", "beta", "gamma", "delta"]
    ]
    metrics = compute_discovery_metrics(
        [
            discovery_row(
                returned_slugs=None,
                retrieved_chunk_ids=None,
                schemes=schemes,
            )
        ],
        n=3,
    )

    assert metrics["distinct_schemes_returned"] == 3
    assert metrics["distinct_schemes_returned_total"] == 3


def test_discovery_results_cli_needs_no_config_or_production_modules(tmp_path):
    import subprocess
    import sys

    result_path = tmp_path / "discovery-results.json"
    result_path.write_text(
        json.dumps([discovery_row()], ensure_ascii=False), encoding="utf-8"
    )
    run_dir = tmp_path / "run"
    code = (
        "import evaluate, sys; "
        "rc = evaluate.main(argv=sys.argv[1:]); "
        "print(f'discovery_loaded={\"discovery\" in sys.modules}')"
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "--discovery-results",
            str(result_path),
            "--discovery-n",
            "3",
            "--run-dir",
            str(run_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert completed.returncode == 0, completed.stderr
    assert "discovery_loaded=False" in completed.stdout
    summary = json.loads((run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert summary["discovery_n"] == 3
    assert summary["discovery"]["allowed_scheme_coverage_at_3"] == pytest.approx(0.5)


def test_compute_metrics_keeps_legacy_answer_citation_behavior():
    from evaluate import compute_metrics

    metrics = compute_metrics(
        [
            {
                "answerable": True,
                "abstained": False,
                "citations": [{"slug": "alpha"}],
                "citations_valid": True,
            }
        ]
    )

    assert metrics["citation_validity_rate"] == 1.0
    assert "citation_validity_by_scheme" not in metrics


def test_draft_discovery_set_has_versioned_balanced_draft_records():
    records = load_draft_records()

    assert len(records) == 24
    assert len({record["id"] for record in records}) == 24
    assert Counter(record["language"] for record in records) == {
        "English": 12,
        "Hindi": 12,
    }
    assert Counter(record["split"] for record in records) == {
        "development": 16,
        "heldout": 8,
    }
    assert all(record["scope_policy"] == "open" for record in records)
    assert all(record["question_type"] in {"broad_group", "ambiguous"} for record in records)
    assert all(record["answerable"] == bool(record["relevant_chunk_ids"]) for record in records)
    assert all(record["expected_answer_mode"] in {"list", "clarify"} for record in records)
    assert all(record["review_status"] == "draft" for record in records)
    assert all(record["human_verified"] is False for record in records)
    assert all(record["eval_set_version"] == "discovery-draft-v1" for record in records)
    assert {record["category"] for record in records} >= {
        "farmers", "students", "women", "senior_citizens", "disability", "housing", "ambiguous"
    }


def test_draft_examples_come_from_reviewed_tags_and_splits_are_separated():
    from evaluate import load_accuracy_eval

    records = load_draft_records()
    reviewed = json.loads(
        (PROJECT_ROOT / "data" / "scheme_tags_reviewed_snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    chunks = json.loads((PROJECT_ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    chunk_slugs = {chunk["id"]: chunk["slug"] for chunk in chunks}

    assert load_accuracy_eval(PROJECT_ROOT / "data" / "eval_discovery.jsonl", chunk_slugs)
    for record in records:
        assert set(record["allowed_slugs"]) <= set(reviewed)
        assert record["label_semantics"] == "non_exhaustive_reviewed_examples"

    development_pairs = {
        (record["category"], tuple(record["allowed_slugs"]))
        for record in records
        if record["split"] == "development" and record["allowed_slugs"]
    }
    heldout_pairs = {
        (record["category"], tuple(record["allowed_slugs"]))
        for record in records
        if record["split"] == "heldout" and record["allowed_slugs"]
    }
    assert development_pairs.isdisjoint(heldout_pairs)
