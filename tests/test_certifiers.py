import importlib
import importlib.util
import json

import pytest




def load_module():
    return importlib.import_module("bandit_tool.core.certifiers")


def constant_bound(target):
    """A deterministic bound: returns target regardless of counts."""

    def bound(errors, n, delta):
        return 1.0 if n == 0 else target

    return bound


def test_hoeffding_upper_matches_closed_form():
    import math

    module = load_module()
    n, errors, delta = 200, 20, 0.1
    expected = min(1.0, errors / n + math.sqrt(math.log(1 / delta) / (2 * n)))

    assert module.hoeffding_upper(errors, n, delta) == pytest.approx(expected)


def test_empty_selection_bound_is_one():
    module = load_module()

    assert module.hoeffding_upper(0, 0, 0.1) == 1.0


def test_bonferroni_selects_lowest_passing_threshold_for_max_recall():
    module = load_module()
    # scores high -> more precise; low threshold keeps more but noisier.
    score = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7]
    correct = [True, True, True, True, False, False]
    grid = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    # A bound that passes only when selected error rate <= 1 - tau exactly.
    def exact_rate_bound(errors, n, delta):
        return 1.0 if n == 0 else errors / n

    result = module.bonferroni_certify(
        grid, score, correct, tau=0.9, delta=0.1, bound_fn=exact_rate_bound
    )

    # threshold 0.8 keeps 4 items all correct (rate 0), so it should win over
    # higher thresholds because it maximizes recall while passing.
    assert result["threshold"] == 0.8
    assert result["certified"] is True
    assert result["selected_count"] == 4


def test_bonferroni_abstains_when_nothing_passes():
    module = load_module()
    score = [0.9, 0.8]
    correct = [False, False]
    grid = [0.8, 0.9]

    result = module.bonferroni_certify(
        grid, score, correct, tau=0.9, delta=0.1, bound_fn=constant_bound(0.5)
    )

    assert result["threshold"] is None
    assert result["certified"] is False
    assert result["no_certificate"] is True


def test_bonferroni_uses_corrected_level_per_candidate():
    module = load_module()
    seen = {}

    def recording_bound(errors, n, delta):
        seen["delta"] = delta
        return 0.0 if n else 1.0

    grid = [0.1, 0.2, 0.3, 0.4]
    module.bonferroni_certify(
        grid, [0.5], [True], tau=0.9, delta=0.1, bound_fn=recording_bound
    )

    assert seen["delta"] == pytest.approx(0.1 / len(grid))


def test_holm_is_valid_and_no_more_conservative_than_bonferroni():
    module = load_module()
    score = [0.95, 0.9, 0.85, 0.8, 0.75]
    correct = [True, True, True, True, False]
    grid = [0.75, 0.8, 0.85, 0.9, 0.95]
    bound = module.hoeffding_upper

    holm = module.holm_certify(grid, score, correct, tau=0.6, delta=0.1, bound_fn=bound)
    bonf = module.bonferroni_certify(
        grid, score, correct, tau=0.6, delta=0.1, bound_fn=bound
    )

    if bonf["certified"]:
        assert holm["certified"]
        # Holm keeps at least as many items (>= recall) as Bonferroni.
        assert holm["selected_count"] >= bonf["selected_count"]


def test_exact_binomial_pvalue_matches_boundary_null():
    module = load_module()
    from scipy.stats import binom

    assert module.exact_binomial_pvalue(2, 20, 0.1) == pytest.approx(
        binom.cdf(2, 20, 0.1)
    )
    assert module.exact_binomial_pvalue(0, 0, 0.1) == 1.0


def test_holm_orders_exact_pvalues_not_fixed_level_cp_bounds():
    module = load_module()

    # Threshold 0.9 selects (n=257, errors=0); threshold 0.8 selects
    # (n=300, errors=1). At delta=0.1 the first candidate has the smaller CP
    # upper bound, but the second has the smaller exact null p-value. Holm must
    # order by the latter.
    score = [0.95] * 257 + [0.85] * 43
    correct = [True] * 257 + [False] + [True] * 42
    result = module.holm_certify(
        [0.8, 0.9], score, correct, tau=0.9, delta=0.1,
        bound_fn=module.cp_upper,
    )

    assert [row["threshold"] for row in result["holm_tests"]] == [0.8, 0.9]
    assert result["holm_tests"][0]["p_value"] < result["holm_tests"][1]["p_value"]
    assert module.cp_upper(0, 257, 0.1) < module.cp_upper(1, 300, 0.1)


def test_holm_reports_selected_candidates_actual_step_level():
    module = load_module()
    score = [0.95] * 257 + [0.85] * 43
    correct = [True] * 257 + [False] + [True] * 42

    result = module.holm_certify(
        [0.8, 0.9], score, correct, tau=0.9, delta=0.1,
        bound_fn=module.cp_upper,
    )

    selected_test = next(
        row for row in result["holm_tests"]
        if row["threshold"] == result["threshold"]
    )
    assert result["corrected_level"] == selected_test["holm_level"]
    assert result["raw_p_value"] == selected_test["p_value"]
    assert result["upper_error_bound"] == pytest.approx(
        module.cp_upper(
            result["error_count"], result["selected_count"],
            result["corrected_level"],
        )
    )


def monotone_sample(n_high=700, n_low=300):
    """Tie-free, monotone score/correctness: high, distinct scores are correct;
    low, distinct scores are wrong. Mirrors well-separated real scores."""
    score = []
    correct = []
    for i in range(n_high):
        score.append(0.70 + 0.29 * (i + 1) / n_high)
        correct.append(True)
    for i in range(n_low):
        score.append(0.01 + 0.28 * (i + 1) / n_low)
        correct.append(False)
    return score, correct


def test_plan_start_monotone_in_buffer_multiplier():
    module = load_module()
    score, correct = monotone_sample()

    starts = [
        module._plan_start(
            score,
            correct,
            tau=0.8,
            delta=0.1,
            cal_size=1000,
            buffer_multiplier=value,
        )
        for value in [0.0, 0.5, 1.0, 2.0, 4.0]
    ]

    assert all(start is not None for start in starts)
    assert starts == sorted(starts)


@pytest.mark.parametrize("multiplier", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_plan_start_rejects_invalid_buffer_multiplier(multiplier):
    module = load_module()
    score, correct = monotone_sample()

    with pytest.raises(
        ValueError, match="buffer_multiplier must be finite and nonnegative"
    ):
        module._plan_start(
            score,
            correct,
            tau=0.8,
            delta=0.1,
            cal_size=1000,
            buffer_multiplier=multiplier,
        )


def test_plan_start_preserves_legacy_buffer_keyword_and_position():
    module = load_module()
    score, correct = monotone_sample()
    arguments = (score, correct, 0.8, 0.1, 1000)

    expected = module._plan_start(*arguments, buffer_multiplier=0.0)

    assert module._plan_start(*arguments, buffer=False) == expected
    assert module._plan_start(*arguments, False) == expected


def test_buffer_alias_cannot_be_combined_with_multiplier():
    module = load_module()
    score, correct = monotone_sample()

    with pytest.raises(
        TypeError, match="specify either buffer or buffer_multiplier"
    ):
        module._plan_start(
            score,
            correct,
            0.8,
            0.1,
            1000,
            buffer=False,
            buffer_multiplier=0.0,
        )

    with pytest.raises(
        TypeError, match="specify either buffer or buffer_multiplier"
    ):
        module.planned_fixed_sequence_certify(
            score,
            correct,
            score,
            correct,
            0.8,
            0.1,
            module.cp_upper,
            buffer=False,
            buffer_multiplier=0.0,
        )


def test_plan_start_fallback_is_independent_of_requested_buffer_margin():
    module = load_module()
    score = [0.9, 0.8, 0.7]
    correct = [True, False, True]

    starts = [
        module._plan_start(
            score,
            correct,
            tau=0.99,
            delta=0.1,
            cal_size=3,
            buffer_multiplier=multiplier,
        )
        for multiplier in (2.0, 4.0)
    ]

    assert starts == [0.7, 0.7]


def test_planned_fixed_sequence_certifies_from_planned_start():
    module = load_module()
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    plan_score, plan_correct = monotone_sample()
    cal_score, cal_correct = monotone_sample()

    result = module.planned_fixed_sequence_certify(
        plan_score,
        plan_correct,
        cal_score,
        cal_correct,
        tau=0.8,
        delta=0.1,
        bound_fn=module.cp_upper,
        grid=grid,
        step=0.02,
    )

    assert result["certified"] is True
    assert result["threshold"] is not None
    assert result["planned_start"] is not None
    assert result["threshold"] <= result["planned_start"]
    # Served precision must actually clear tau on the calibration sample.
    assert result["upper_error_bound"] <= 1 - 0.8


def test_planned_fixed_sequence_serializes_every_attempted_candidate():
    module = load_module()

    def pass_then_fail(errors, n, delta):
        return 0.1 if n <= 2 else 0.8

    result = module.planned_fixed_sequence_certify(
        plan_score=[0.9],
        plan_correct=[True],
        cal_score=[0.95, 0.91, 0.89],
        cal_correct=[True, True, False],
        tau=0.5,
        delta=0.2,
        bound_fn=pass_then_fail,
        buffer_multiplier=0.0,
        step=0.02,
    )

    assert result["buffer_multiplier"] == 0.0
    assert result["candidate_step"] == 0.02
    assert result["tests_attempted"] == 2
    assert [row["threshold"] for row in result["candidate_tests"]] == [0.9, 0.88]
    assert result["candidate_tests"][0]["passed"] is True
    assert result["candidate_tests"][1]["passed"] is False
    assert result["first_failure"] == result["candidate_tests"][1]
    assert result["threshold"] == 0.9


def test_planned_fixed_sequence_uses_only_supplied_grid_and_ceiling_start():
    module = load_module()

    result = module.planned_fixed_sequence_certify(
        plan_score=[0.87],
        plan_correct=[True],
        cal_score=[0.95, 0.85, 0.65, 0.45],
        cal_correct=[True, True, True, False],
        tau=0.5,
        delta=0.2,
        bound_fn=lambda errors, n, delta: 0.1 if n <= 3 else 0.8,
        grid=[0.4, 0.6, 0.8, 0.9],
        buffer_multiplier=0.0,
    )

    assert result["planned_start"] == 0.87
    assert result["planned_grid_start"] == 0.9
    assert result["candidate_grid"] == [0.4, 0.6, 0.8, 0.9]
    assert [candidate["threshold"] for candidate in result["candidate_tests"]] == [
        0.9, 0.8, 0.6, 0.4
    ]
    assert result["candidate_step"] is None


def test_planned_fixed_sequence_diagnostics_are_json_safe():
    module = load_module()

    result = module.planned_fixed_sequence_certify(
        plan_score=[0.9],
        plan_correct=[True],
        cal_score=[0.95, 0.91, 0.89],
        cal_correct=[True, True, False],
        tau=0.5,
        delta=0.2,
        bound_fn=lambda errors, n, delta: 0.1 if n <= 2 else 0.8,
        buffer_multiplier=0.0,
    )

    json.dumps(result, allow_nan=False)
    for candidate in result["candidate_tests"]:
        assert set(candidate) == {
            "threshold",
            "calibration_selected_count",
            "calibration_error_count",
            "upper_error_bound",
            "passed",
        }
        assert type(candidate["threshold"]) is float
        assert type(candidate["calibration_selected_count"]) is int
        assert type(candidate["calibration_error_count"]) is int
        assert type(candidate["upper_error_bound"]) is float
        assert type(candidate["passed"]) is bool


def test_planned_fixed_sequence_preserves_legacy_step_buffer_positions():
    module = load_module()
    arguments = (
        [0.9],
        [True],
        [0.95],
        [False],
        0.8,
        0.1,
        constant_bound(1.0),
        None,
    )

    expected = module.planned_fixed_sequence_certify(
        *arguments, step=0.01, buffer_multiplier=0.0
    )
    keyword_legacy = module.planned_fixed_sequence_certify(
        *arguments, step=0.01, buffer=False
    )
    positional_legacy = module.planned_fixed_sequence_certify(
        *arguments, 0.01, False
    )

    assert keyword_legacy == expected
    assert positional_legacy == expected
    assert positional_legacy["candidate_step"] == 0.01
    assert positional_legacy["buffer_multiplier"] == 0.0


def test_nobuffer_plan_starts_looser_than_buffered_plan():
    """The no-buffer ablation plans at the empirical tau boundary, so its
    start must be at or below (looser than) the two-slack buffered start."""
    module = load_module()
    plan_score, plan_correct = monotone_sample()

    buffered = module._plan_start(
        plan_score,
        plan_correct,
        tau=0.8,
        delta=0.1,
        cal_size=1000,
        buffer_multiplier=2.0,
    )
    unbuffered = module._plan_start(
        plan_score,
        plan_correct,
        tau=0.8,
        delta=0.1,
        cal_size=1000,
        buffer_multiplier=0.0,
    )

    assert buffered is not None and unbuffered is not None
    assert unbuffered <= buffered


def test_nobuffer_certifier_can_fail_where_buffered_succeeds():
    """On a boundary-precision sample the no-buffer start sits exactly at tau,
    so its first calibration test fails while the buffered start certifies."""
    module = load_module()
    # 80 correct then 20 wrong: running precision hits exactly 0.8 at the
    # full prefix, so buffer=False starts at the loosest score while
    # buffer=True retreats to a high-precision prefix.
    plan_score = [1.0 - 0.005 * i for i in range(100)]
    plan_correct = [True] * 80 + [False] * 20
    cal_score = list(plan_score)
    cal_correct = list(plan_correct)

    buffered = module.planned_fixed_sequence_certify(
        plan_score, plan_correct, cal_score, cal_correct,
        tau=0.8, delta=0.1, bound_fn=module.cp_upper,
    )
    unbuffered = module.planned_fixed_sequence_certify(
        plan_score, plan_correct, cal_score, cal_correct,
        tau=0.8, delta=0.1, bound_fn=module.cp_upper, buffer_multiplier=0.0,
    )

    assert unbuffered["planned_start"] <= buffered["planned_start"]
    # The unbuffered start selects the whole sample at empirical precision
    # exactly tau; the Clopper-Pearson upper error bound cannot clear it.
    assert unbuffered["certified"] is False
    assert buffered["certified"] is True


def test_single_threshold_certifier_tests_only_planned_grid_cutoff():
    module = load_module()
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    plan_score, plan_correct = monotone_sample()
    cal_score, cal_correct = monotone_sample()

    result = module.single_threshold_certify(
        plan_score, plan_correct, cal_score, cal_correct, grid,
        tau=0.8, delta=0.1, bound_fn=module.cp_upper,
    )

    assert result["certified"] is True
    assert result["threshold"] == result["planned_grid_start"]
    assert result["threshold"] >= result["planned_start"]
    assert result["candidate_grid"] == grid


def test_single_threshold_certifier_uses_supplied_candidate_family():
    module = load_module()

    result = module.single_threshold_certify(
        plan_score=[0.87],
        plan_correct=[True],
        cal_score=[0.95, 0.85, 0.65],
        cal_correct=[True, True, False],
        grid=[0.4, 0.6, 0.8, 0.9],
        tau=0.5,
        delta=0.2,
        bound_fn=lambda errors, n, delta: 0.1,
    )

    assert result["planned_start"] == 0.87
    assert result["planned_grid_start"] == 0.9
    assert result["threshold"] == 0.9


def test_all_certifiers_share_signature_and_registry():
    module = load_module()

    for name in ("ours_planned_fs", "ours_planned_fs_nobuffer",
                 "ltt_bonferroni", "ltt_holm", "coin_cp",
                 "coin_hoeffding", "hoeffding_aggregate"):
        assert name in module.CERTIFIERS

    grid = [0.6, 0.7, 0.8, 0.9]
    score = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65]
    correct = [True, True, True, True, True, False, False]
    for name, certifier in module.CERTIFIERS.items():
        result = certifier(
            plan_score=score,
            plan_correct=correct,
            cal_score=score,
            cal_correct=correct,
            grid=grid,
            tau=0.7,
            delta=0.1,
        )
        assert set(["threshold", "certified", "no_certificate", "selected_count"]).issubset(result)
