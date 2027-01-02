"""Tests for calibration and raking functionality."""

import numpy as np
import pandas as pd
import pytest

from setjoin.calibration import (
    CalibratedMatchResult,
    CalibrationSpec,
    calibrated_match,
    compute_calibration_penalty,
    rake_weights,
)
from setjoin.hierarchy import HierarchySpec


class TestCalibrationSpec:
    def test_basic_construction(self) -> None:
        spec = CalibrationSpec(
            margins={"age": {0: 0.3, 1: 0.4, 2: 0.3}},
            tolerance=0.05,
        )
        assert spec.margins["age"][0] == 0.3
        assert spec.tolerance == 0.05

    def test_margins_must_sum_to_one(self) -> None:
        with pytest.raises(ValueError, match="sum to"):
            CalibrationSpec(margins={"age": {0: 0.5, 1: 0.2}})

    def test_multiple_variables(self) -> None:
        spec = CalibrationSpec(
            margins={
                "age": {0: 0.5, 1: 0.5},
                "region": {"north": 0.4, "south": 0.6},
            }
        )
        assert len(spec.margins) == 2
        assert spec.margins["region"]["south"] == 0.6

    def test_from_dataframe(self) -> None:
        df = pd.DataFrame(
            {
                "age": [0, 0, 0, 1, 1, 1, 1, 2, 2, 2],
                "region": ["N", "N", "N", "N", "N", "S", "S", "S", "S", "S"],
            }
        )
        spec = CalibrationSpec.from_dataframe(df, columns=["age", "region"])

        assert abs(spec.margins["age"][0] - 0.3) < 0.01
        assert abs(spec.margins["age"][1] - 0.4) < 0.01
        assert abs(spec.margins["region"]["N"] - 0.5) < 0.01


class TestRakeWeights:
    def test_empty_matches(self) -> None:
        df = pd.DataFrame({"age": [0, 1, 2]})
        spec = CalibrationSpec(margins={"age": {0: 0.33, 1: 0.34, 2: 0.33}})

        weights, _achieved, iterations = rake_weights([], df, spec)
        assert len(weights) == 0
        assert iterations == 0

    def test_hits_target_margins(self) -> None:
        df = pd.DataFrame({"age": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1], "idx": range(10)})
        matches = [(i, i) for i in range(10)]

        spec = CalibrationSpec(
            margins={"age": {0: 0.5, 1: 0.5}},
            tolerance=0.01,
            max_iterations=100,
        )

        weights, achieved, _iterations = rake_weights(matches, df, spec)

        assert len(weights) == 10
        assert abs(achieved["age"][0] - 0.5) < 0.02
        assert abs(achieved["age"][1] - 0.5) < 0.02

    def test_multiple_variables(self) -> None:
        df = pd.DataFrame(
            {
                "age": [0, 0, 1, 1, 0, 0, 1, 1],
                "region": ["N", "N", "N", "N", "S", "S", "S", "S"],
            }
        )
        matches = [(i, i) for i in range(8)]

        spec = CalibrationSpec(
            margins={
                "age": {0: 0.6, 1: 0.4},
                "region": {"N": 0.5, "S": 0.5},
            },
            tolerance=0.05,
        )

        _weights, achieved, _ = rake_weights(matches, df, spec)

        assert abs(achieved["age"][0] - 0.6) < 0.1
        assert abs(achieved["region"]["N"] - 0.5) < 0.1

    def test_missing_variable_raises(self) -> None:
        df = pd.DataFrame({"age": [0, 1, 2]})
        matches = [(0, 0), (1, 1)]

        spec = CalibrationSpec(margins={"missing_var": {0: 0.5, 1: 0.5}})

        with pytest.raises(ValueError, match="not found"):
            rake_weights(matches, df, spec)

    def test_unavailable_positive_category_raises(self) -> None:
        df = pd.DataFrame({"region": ["north", "north"]})
        spec = CalibrationSpec(margins={"region": {"north": 0.5, "south": 0.5}})
        with pytest.raises(ValueError, match="no matched source records"):
            rake_weights([(0, 0), (1, 1)], df, spec)

    def test_incompatible_joint_margins_raise(self) -> None:
        df = pd.DataFrame({"x": [0, 1], "y": [0, 1]})
        spec = CalibrationSpec(
            margins={"x": {0: 0.9, 1: 0.1}, "y": {0: 0.1, 1: 0.9}},
            max_iterations=20,
            tolerance=0.01,
        )
        with pytest.raises(ValueError, match="did not reach"):
            rake_weights([(0, 0), (1, 1)], df, spec)


class TestCalibratedMatch:
    def test_basic_calibration(self) -> None:
        scores = np.array(
            [
                [10.0, 1.0, 1.0, 1.0],
                [1.0, 10.0, 1.0, 1.0],
                [1.0, 1.0, 10.0, 1.0],
                [1.0, 1.0, 1.0, 10.0],
            ]
        )
        source_df = pd.DataFrame(
            {"age": [0, 0, 1, 1], "idx": range(4)},
            index=range(4),
        )

        spec = CalibrationSpec(
            margins={"age": {0: 0.5, 1: 0.5}},
            tolerance=0.01,
        )

        result = calibrated_match(scores, source_df, spec)

        assert isinstance(result, CalibratedMatchResult)
        assert len(result.matches) == 4
        assert len(result.weights) == 4
        assert "calibrated" in result.method
        assert result.iterations_used > 0

    def test_with_hierarchy(self) -> None:
        scores = np.array(
            [
                [10.0, 9.0, 1.0, 1.0],
                [9.0, 10.0, 1.0, 1.0],
                [1.0, 1.0, 10.0, 9.0],
                [1.0, 1.0, 9.0, 10.0],
            ]
        )
        source_df = pd.DataFrame(
            {"group": [0, 0, 1, 1], "age": [0, 1, 0, 1]},
            index=range(4),
        )
        hierarchy = HierarchySpec(
            source_groups={0: [0, 1], 1: [2, 3]},
            target_groups={0: [0, 1], 1: [2, 3]},
        )

        spec = CalibrationSpec(
            margins={"age": {0: 0.5, 1: 0.5}},
            tolerance=0.05,
        )

        result = calibrated_match(scores, source_df, spec, hierarchy=hierarchy)

        assert result.group_assignments is not None
        assert len(result.group_assignments) == 2
        assert "structure_aware" in result.method

    def test_to_dataframe(self) -> None:
        scores = np.eye(3) * 10
        source_df = pd.DataFrame({"age": [0, 1, 2]}, index=range(3))
        spec = CalibrationSpec(margins={"age": {0: 0.33, 1: 0.34, 2: 0.33}})

        result = calibrated_match(scores, source_df, spec)
        df = result.to_dataframe()

        assert "source_idx" in df.columns
        assert "target_idx" in df.columns
        assert "weight" in df.columns
        assert len(df) == 3


class TestCalibrationPenalty:
    def test_perfect_calibration(self) -> None:
        df = pd.DataFrame({"age": [0, 0, 1, 1]}, index=range(4))
        spec = CalibrationSpec(margins={"age": {0: 0.5, 1: 0.5}})

        penalty = compute_calibration_penalty([0, 1, 2, 3], df, spec)
        assert penalty < 0.01

    def test_bad_calibration(self) -> None:
        df = pd.DataFrame({"age": [0, 0, 0, 1]}, index=range(4))
        spec = CalibrationSpec(margins={"age": {0: 0.5, 1: 0.5}})

        penalty_all = compute_calibration_penalty([0, 1, 2, 3], df, spec)
        penalty_subset = compute_calibration_penalty([0, 1, 2], df, spec)

        assert penalty_subset > penalty_all

    def test_empty_indices(self) -> None:
        df = pd.DataFrame({"age": [0, 1]})
        spec = CalibrationSpec(margins={"age": {0: 0.5, 1: 0.5}})

        penalty = compute_calibration_penalty([], df, spec)
        assert penalty == float("inf")


@pytest.mark.parametrize("reverse", [False, True])
def test_raking_excludes_zero_target_records(reverse: bool) -> None:
    data = pd.DataFrame({"region": ["north"] + ["south"] * 9})
    targets = [("north", 1.0), ("south", 0.0)]
    if reverse:
        targets.reverse()
    spec = CalibrationSpec(margins={"region": dict(targets)})
    weights, achieved, _ = rake_weights([(i, i) for i in range(10)], data, spec)
    np.testing.assert_array_equal(weights, [10.0] + [0.0] * 9)
    assert achieved == spec.margins


def test_conflicting_zero_targets_raise() -> None:
    data = pd.DataFrame({"x": [0, 1], "y": [1, 0]})
    spec = CalibrationSpec(margins={"x": {0: 1.0, 1: 0.0}, "y": {0: 1.0, 1: 0.0}})
    with pytest.raises(ValueError, match="did not reach"):
        rake_weights([(0, 0), (1, 1)], data, spec)
