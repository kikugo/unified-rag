from eval.chart import build_svg, counts


def _result(hit1: float, hit5: float, n: int = 90) -> dict:
    return {"totals": {"n_answerable": n, "hit@1": hit1, "hit@5": hit5}}


def test_counts_are_whole_questions():
    assert counts(_result(0.7, 0.9222222222222223)) == (90, 63, 83)


def test_one_bead_per_question_found_only_at_ranks_2_to_5():
    svg = build_svg({"dense": _result(49 / 90, 83 / 90), "bm25": _result(50 / 90, 72 / 90)})
    assert svg.count('r="1.8"') == (83 - 49) + (72 - 50)
    assert ">49<" in svg and ">83<" in svg and ">72<" in svg


def test_baseline_row_is_marked():
    svg = build_svg({"hybrid_rrf_rerank": _result(0.7, 0.92), "dense": _result(0.5, 0.9)})
    assert "Hybrid + rerank  (baseline)" in svg


def test_refuses_runs_on_different_question_counts():
    try:
        build_svg({"dense": _result(0.5, 0.9, n=90), "bm25": _result(0.5, 0.8, n=80)})
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_output_is_deterministic():
    runs = {"dense": _result(0.5, 0.9), "bm25": _result(0.55, 0.8)}
    assert build_svg(runs) == build_svg(runs)
