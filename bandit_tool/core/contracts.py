"""Shared guarantee contracts and audit-safe selective metrics."""

import json
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence


GUARANTEE_UNITS = {
    "none",
    "global_marginal",
    "preplanned_bucket",
    "per_group_marginal",
    "simultaneous_taxonomy",
    "online_deployment",
}
MULTIPLICITY_SCOPES = {
    "none",
    "single_global",
    "per_unit",
    "familywise",
    "audit_window",
    "time_uniform",
}
ADAPTIVE_TARGET_POLICIES = {
    "fixed_tau",
    "tail_minus_epsilon",
    "none",
}
MINIMUM_SUPPORT_POLICIES = {
    "report_only",
    "validity_requires_minimum",
}
ADAPTATION_STATUSES = {
    "frozen_offline",
    "adaptive_uncertified",
    "epoch_frozen_certified",
    "online_time_uniform",
}


class EvaluationContract:
    """Serializable statement of exactly what an experiment promises."""

    def __init__(
        self,
        *,
        tau: float,
        guarantee_unit: str,
        multiplicity_scope: str,
        delta: Optional[float],
        traffic_mixture: Mapping[str, Any],
        adaptive_target_policy: str,
        minimum_support_policy: str,
        minimum_support: int,
        tolerance: float,
        adaptation_status: str,
        probe_accounting: str,
        tolerance_is_sensitivity: bool = False,
    ):
        if not 0 < tau <= 1:
            raise ValueError("tau must lie in (0, 1]")
        if guarantee_unit not in GUARANTEE_UNITS:
            raise ValueError(f"unknown guarantee unit: {guarantee_unit}")
        if multiplicity_scope not in MULTIPLICITY_SCOPES:
            raise ValueError(f"unknown multiplicity scope: {multiplicity_scope}")
        if delta is not None and not 0 < delta < 1:
            raise ValueError("delta must lie in (0, 1)")
        if adaptive_target_policy not in ADAPTIVE_TARGET_POLICIES:
            raise ValueError(f"unknown adaptive target policy: {adaptive_target_policy}")
        if minimum_support_policy not in MINIMUM_SUPPORT_POLICIES:
            raise ValueError(f"unknown minimum support policy: {minimum_support_policy}")
        if adaptation_status not in ADAPTATION_STATUSES:
            raise ValueError(f"unknown adaptation status: {adaptation_status}")
        if minimum_support < 0:
            raise ValueError("minimum support must be nonnegative")
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if tolerance and not tolerance_is_sensitivity:
            raise ValueError("nonzero tolerance must be labeled as sensitivity")
        if probe_accounting not in {"included", "not_applicable_no_probes"}:
            raise ValueError("probe actions must be included or not applicable")
        if guarantee_unit == "none":
            if delta is not None or multiplicity_scope != "none":
                raise ValueError("no-guarantee lane requires delta=None and scope=none")
        elif delta is None:
            raise ValueError("a formal guarantee requires delta")
        if guarantee_unit == "global_marginal" and multiplicity_scope != "single_global":
            raise ValueError("global marginal guarantee requires single_global scope")
        if (
            guarantee_unit == "simultaneous_taxonomy"
            and multiplicity_scope != "familywise"
        ):
            raise ValueError("simultaneous taxonomy guarantee requires familywise scope")
        try:
            canonical_mixture = json.loads(
                json.dumps(dict(traffic_mixture), sort_keys=True)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("traffic mixture metadata must be JSON serializable") from error

        self.tau = float(tau)
        self.guarantee_unit = guarantee_unit
        self.multiplicity_scope = multiplicity_scope
        self.delta = None if delta is None else float(delta)
        self.traffic_mixture = canonical_mixture
        self.adaptive_target_policy = adaptive_target_policy
        self.minimum_support_policy = minimum_support_policy
        self.minimum_support = int(minimum_support)
        self.tolerance = float(tolerance)
        self.tolerance_is_sensitivity = bool(tolerance_is_sensitivity)
        self.adaptation_status = adaptation_status
        self.probe_accounting = probe_accounting

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tau": self.tau,
            "guarantee_unit": self.guarantee_unit,
            "multiplicity_scope": self.multiplicity_scope,
            "delta": self.delta,
            "traffic_mixture": dict(self.traffic_mixture),
            "adaptive_target_policy": self.adaptive_target_policy,
            "minimum_support_policy": self.minimum_support_policy,
            "minimum_support": self.minimum_support,
            "tolerance": self.tolerance,
            "tolerance_is_sensitivity": self.tolerance_is_sensitivity,
            "adaptation_status": self.adaptation_status,
            "probe_accounting": self.probe_accounting,
        }


def _ordered_groups(groups: Sequence[Any], all_groups: Optional[Iterable[Any]]):
    observed = list(dict.fromkeys(groups))
    if all_groups is not None:
        declared = list(all_groups)
        missing = [group for group in observed if group not in declared]
        if missing:
            raise ValueError(f"all_groups omits observed units: {missing!r}")
        return declared
    return observed


def _status(
    precision: Optional[float],
    target: float,
    tolerance: float,
) -> str:
    if precision is None:
        return "unavailable"
    return "pass" if precision >= target - tolerance else "fail"


def _simultaneous_status(statuses: Sequence[str]) -> str:
    if any(status == "fail" for status in statuses):
        return "fail"
    if any(
        status in {"unavailable", "insufficient_support"} for status in statuses
    ):
        return "unavailable"
    return "pass"


def evaluate_group_contract(
    *,
    correct: Sequence[bool],
    acted: Sequence[bool],
    groups: Sequence[Any],
    contract: EvaluationContract,
    adaptive_targets: Mapping[Any, float],
    all_groups: Optional[Iterable[Any]] = None,
    probes: Optional[Sequence[bool]] = None,
    certified: Optional[bool] = True,
) -> Dict[str, Any]:
    """Evaluate requested and adaptive floors without hiding unavailable units."""
    size = len(correct)
    if len(acted) != size or len(groups) != size:
        raise ValueError("correct, acted, and groups must have equal length")
    probe_flags = [False] * size if probes is None else list(probes)
    if len(probe_flags) != size:
        raise ValueError("probes must have the same length as correct")
    if (
        contract.probe_accounting == "not_applicable_no_probes"
        and any(probe_flags)
    ):
        raise ValueError("probe actions exist but the contract marks them absent")

    if contract.probe_accounting == "included":
        served = [bool(action or probe) for action, probe in zip(acted, probe_flags)]
    else:
        served = [bool(action) for action in acted]
    if contract.guarantee_unit == "none" and certified is not None:
        raise ValueError("no-guarantee lane must use certified=None")
    if contract.guarantee_unit != "none" and certified is None:
        raise ValueError("formal guarantee requires an explicit certificate state")
    if certified is False and any(served):
        raise ValueError("a no-certificate policy must abstain from all actions")

    served_count = sum(served)
    correct_served = sum(
        bool(is_correct) for is_correct, is_served in zip(correct, served) if is_served
    )
    global_precision = (
        correct_served / served_count if served_count else None
    )
    group_metrics = {}
    for group in _ordered_groups(groups, all_groups):
        indices = [index for index, value in enumerate(groups) if value == group]
        group_served = [index for index in indices if served[index]]
        traffic = len(group_served)
        precision = (
            sum(bool(correct[index]) for index in group_served) / traffic
            if traffic
            else None
        )
        adaptive_target = float(adaptive_targets.get(group, contract.tau))
        if not math.isfinite(adaptive_target) or not 0 <= adaptive_target <= 1:
            raise ValueError(
                f"adaptive target for group {group!r} must lie in [0, 1]"
            )
        available = traffic > 0
        meets_minimum_support = (
            available and traffic >= contract.minimum_support
        )
        support_status = (
            "unavailable"
            if not available
            else "sufficient"
            if meets_minimum_support
            else "insufficient_support"
        )
        requested_status = _status(
            precision,
            contract.tau,
            contract.tolerance,
        )
        adaptive_status = _status(
            precision,
            adaptive_target,
            contract.tolerance,
        )
        group_metrics[group] = {
            "traffic": traffic,
            "precision": precision,
            "available": available,
            "meets_minimum_support": meets_minimum_support,
            "support_status": support_status,
            "requested_target": contract.tau,
            "adaptive_target": adaptive_target,
            "requested_status": requested_status,
            "adaptive_status": adaptive_status,
            "validity_requested_status": (
                requested_status
                if meets_minimum_support
                else support_status
            ),
            "validity_adaptive_status": (
                adaptive_status
                if meets_minimum_support
                else support_status
            ),
        }

    requested_statuses = [
        metrics["requested_status"] for metrics in group_metrics.values()
    ]
    adaptive_statuses = [
        metrics["adaptive_status"] for metrics in group_metrics.values()
    ]
    validity_requested_statuses = [
        metrics["validity_requested_status"] for metrics in group_metrics.values()
    ]
    validity_adaptive_statuses = [
        metrics["validity_adaptive_status"] for metrics in group_metrics.values()
    ]
    return {
        "contract": contract.to_dict(),
        "certified": certified,
        "no_certificate": certified is False,
        "no_guarantee": contract.guarantee_unit == "none",
        "served_count": served_count,
        "probe_count": sum(bool(flag) for flag in probe_flags),
        "coverage": served_count / size if size else 0.0,
        "global_precision": global_precision,
        "global_status": _status(
            global_precision,
            contract.tau,
            contract.tolerance,
        ),
        "global_support_status": (
            "unavailable"
            if not served_count
            else "sufficient"
            if served_count >= contract.minimum_support
            else "insufficient_support"
        ),
        "simultaneous_requested_status": _simultaneous_status(
            requested_statuses
        ),
        "simultaneous_adaptive_status": _simultaneous_status(
            adaptive_statuses
        ),
        "simultaneous_validity_requested_status": _simultaneous_status(
            validity_requested_statuses
        ),
        "simultaneous_validity_adaptive_status": _simultaneous_status(
            validity_adaptive_statuses
        ),
        "groups": group_metrics,
        "requested_floor_failures": sum(
            metrics["requested_status"] == "fail"
            for metrics in group_metrics.values()
        ),
        "adaptive_target_failures": sum(
            metrics["adaptive_status"] == "fail"
            for metrics in group_metrics.values()
        ),
        "unavailable_groups": sum(
            metrics["requested_status"] == "unavailable"
            for metrics in group_metrics.values()
        ),
        "insufficient_support_groups": sum(
            metrics["support_status"] == "insufficient_support"
            for metrics in group_metrics.values()
        ),
        "dead_groups": sum(
            not metrics["available"] for metrics in group_metrics.values()
        ),
    }
