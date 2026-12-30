"""Tests for transfer-method metric comparison."""

import numpy as np
import pytest

from colorcast.analysis import comparison
from colorcast.analysis.comparison import _METRIC_DIRECTION, MethodComparison


class TestComputePsnr:
    """Tests for PSNR computation."""

    def test_known_mse_answers(self):
        zeros = np.zeros((4, 4, 3), dtype=np.float32)
        ones = np.ones((4, 4, 3), dtype=np.float32)
        half = np.full((4, 4, 3), 0.5, dtype=np.float32)
        tenth = np.full((4, 4, 3), 0.1, dtype=np.float32)

        assert MethodComparison.compute_psnr(zeros, ones) == pytest.approx(0.0, abs=1e-6)
        assert MethodComparison.compute_psnr(zeros, half) == pytest.approx(
            20.0 * np.log10(2.0), rel=1e-6
        )
        assert MethodComparison.compute_psnr(zeros, tenth) == pytest.approx(20.0, rel=1e-5)

    def test_identical_images_return_positive_infinity(self):
        rng = np.random.default_rng(0)
        img = rng.random((32, 32, 3)).astype(np.float32)
        psnr = MethodComparison.compute_psnr(img, img)
        assert psnr == float("inf")
        assert type(psnr) is float

    def test_constant_images_return_positive_infinity(self):
        img1 = np.full((8, 8, 3), 0.3, dtype=np.float32)
        img2 = np.full((8, 8, 3), 0.3, dtype=np.float32)
        assert MethodComparison.compute_psnr(img1, img2) == float("inf")

    def test_return_type_is_plain_float(self):
        zeros = np.zeros((4, 4, 3), dtype=np.float32)
        ones = np.ones((4, 4, 3), dtype=np.float32)
        assert type(MethodComparison.compute_psnr(zeros, ones)) is float

    def test_shape_mismatch_raises(self):
        img1 = np.zeros((8, 8, 3), dtype=np.float32)
        img2 = np.zeros((4, 4, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            MethodComparison.compute_psnr(img1, img2)


class TestComputeSsim:
    """Tests for SSIM computation."""

    def test_identical_images(self):
        rng = np.random.default_rng(1)
        img = rng.random((32, 32, 3)).astype(np.float32)
        ssim_val = MethodComparison.compute_ssim(img, img)
        assert ssim_val == pytest.approx(1.0, abs=1e-6)
        assert type(ssim_val) is float

    def test_opposite_constant_images_are_near_zero(self):
        img1 = np.zeros((8, 8, 3), dtype=np.float32)
        img2 = np.ones((8, 8, 3), dtype=np.float32)
        ssim_val = MethodComparison.compute_ssim(img1, img2)
        assert ssim_val == pytest.approx(1e-4, abs=5e-4)

    @pytest.mark.parametrize(
        ("shape", "expected_window"),
        [
            ((3, 3, 3), 3),
            ((4, 4, 3), 3),
            ((5, 5, 3), 5),
            ((6, 6, 3), 5),
            ((7, 7, 3), 7),
            ((10, 10, 3), 7),
            ((4, 10, 3), 3),
            ((3, 8, 3), 3),
        ],
    )
    def test_selects_odd_window_from_min_dimension(self, monkeypatch, shape, expected_window):
        calls = []

        def fake_ssim(img1, img2, **kwargs):
            calls.append((img1.shape, img2.shape, kwargs))
            return np.float32(0.75)

        monkeypatch.setattr(comparison, "ssim", fake_ssim)
        image = np.zeros(shape, dtype=np.float32)
        result = MethodComparison.compute_ssim(image, image)

        assert type(result) is float
        assert result == pytest.approx(0.75)
        assert len(calls) == 1
        assert calls[0][0] == shape
        assert calls[0][1] == shape
        assert calls[0][2] == {
            "channel_axis": -1,
            "data_range": 1.0,
            "win_size": expected_window,
        }

    def test_rejects_images_smaller_than_three_pixels(self):
        image = np.zeros((2, 8, 3), dtype=np.float32)
        with pytest.raises(
            ValueError,
            match=r"at least 3x3 pixels; got spatial shape \(2, 8\)",
        ):
            MethodComparison.compute_ssim(image, image)

    @pytest.mark.parametrize(
        "shape",
        [(8, 2, 3), (2, 2, 3), (1, 4, 3), (3, 2, 3)],
    )
    def test_rejects_any_spatial_dimension_below_three(self, shape):
        image = np.zeros(shape, dtype=np.float32)
        with pytest.raises(ValueError, match="at least 3x3"):
            MethodComparison.compute_ssim(image, image)

    def test_shape_mismatch_raises(self):
        img1 = np.zeros((8, 8, 3), dtype=np.float32)
        img2 = np.zeros((4, 8, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            MethodComparison.compute_ssim(img1, img2)


class TestComputeColorDistance:
    """Tests for color distance computation."""

    def test_known_answers(self):
        zeros = np.zeros((4, 4, 3), dtype=np.float32)
        ones = np.ones((4, 4, 3), dtype=np.float32)
        half = np.full((4, 4, 3), 0.5, dtype=np.float32)

        assert MethodComparison.compute_color_distance(zeros, ones) == pytest.approx(
            np.sqrt(3.0), rel=1e-6
        )
        assert MethodComparison.compute_color_distance(zeros, half) == pytest.approx(
            0.5 * np.sqrt(3.0), rel=1e-6
        )

    def test_identical_images_return_zero(self):
        rng = np.random.default_rng(2)
        img = rng.random((32, 32, 3)).astype(np.float32)
        distance = MethodComparison.compute_color_distance(img, img)
        assert distance == pytest.approx(0.0, abs=1e-7)

    def test_return_type_is_plain_float(self):
        rng = np.random.default_rng(3)
        img1 = rng.random((16, 16, 3)).astype(np.float32)
        img2 = rng.random((16, 16, 3)).astype(np.float32)
        assert type(MethodComparison.compute_color_distance(img1, img2)) is float

    def test_shape_mismatch_raises(self):
        img1 = np.zeros((8, 8, 3), dtype=np.float32)
        img2 = np.zeros((4, 4, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            MethodComparison.compute_color_distance(img1, img2)


class TestComputeHistogramDistance:
    """Tests for histogram distance (EMD) computation."""

    @pytest.mark.parametrize(("bins", "expected"), [(2, 1.0), (4, 3.0), (8, 7.0), (256, 255.0)])
    def test_emd_is_in_bin_units_and_scales_with_bins(self, bins, expected):
        img1 = np.zeros((4, 4, 3), dtype=np.float32)
        img2 = np.ones((4, 4, 3), dtype=np.float32)
        distance = MethodComparison.compute_histogram_distance(img1, img2, bins=bins)
        assert distance == pytest.approx(expected, rel=1e-6)
        assert type(distance) is float

    def test_identical_images_return_zero(self):
        rng = np.random.default_rng(4)
        img = rng.random((32, 32, 3)).astype(np.float32)
        distance = MethodComparison.compute_histogram_distance(img, img)
        assert distance == pytest.approx(0.0, abs=1e-7)

    def test_return_type_is_plain_float(self):
        zeros = np.zeros((4, 4, 3), dtype=np.float32)
        ones = np.ones((4, 4, 3), dtype=np.float32)
        assert type(MethodComparison.compute_histogram_distance(zeros, ones)) is float

    def test_empty_channel_does_not_produce_nan(self):
        """Zero-sum histograms must not produce NaN."""
        img1 = np.empty((0, 0, 3), dtype=np.float32)
        img2 = np.empty((0, 0, 3), dtype=np.float32)
        distance = MethodComparison.compute_histogram_distance(img1, img2)
        assert not np.isnan(distance)
        assert distance == pytest.approx(0.0, abs=1e-7)

    def test_shape_mismatch_raises(self):
        img1 = np.zeros((8, 8, 3), dtype=np.float32)
        img2 = np.zeros((8, 4, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            MethodComparison.compute_histogram_distance(img1, img2)


class TestDtypeNormalization:
    """Metric functions must normalize out-of-contract dtypes before computing."""

    @pytest.fixture
    def float_pair(self):
        rng = np.random.default_rng(42)
        return (
            rng.random((50, 50, 3)).astype(np.float32),
            rng.random((50, 50, 3)).astype(np.float32),
        )

    @staticmethod
    def _to_uint8(img):
        return np.round(img * 255).astype(np.uint8)

    def test_psnr_uint8_matches_float(self, float_pair):
        img1, img2 = float_pair
        psnr_float = MethodComparison.compute_psnr(img1, img2)
        psnr_uint8 = MethodComparison.compute_psnr(self._to_uint8(img1), self._to_uint8(img2))
        assert np.isfinite(psnr_uint8)
        assert psnr_uint8 == pytest.approx(psnr_float, rel=1e-2)

    def test_ssim_uint8_matches_float(self, float_pair):
        img1, img2 = float_pair
        ssim_float = MethodComparison.compute_ssim(img1, img2)
        ssim_uint8 = MethodComparison.compute_ssim(self._to_uint8(img1), self._to_uint8(img2))
        assert ssim_uint8 == pytest.approx(ssim_float, rel=1e-2)

    def test_color_distance_uint8_matches_float(self, float_pair):
        img1, img2 = float_pair
        dist_float = MethodComparison.compute_color_distance(img1, img2)
        dist_uint8 = MethodComparison.compute_color_distance(
            self._to_uint8(img1), self._to_uint8(img2)
        )
        assert dist_uint8 == pytest.approx(dist_float, rel=1e-2)

    def test_histogram_distance_uint8_matches_float(self, float_pair):
        img1, img2 = float_pair
        dist_float = MethodComparison.compute_histogram_distance(img1, img2)
        dist_uint8 = MethodComparison.compute_histogram_distance(
            self._to_uint8(img1), self._to_uint8(img2)
        )
        assert dist_uint8 > 0.0
        assert dist_uint8 == pytest.approx(dist_float, rel=2e-2)

    @pytest.mark.parametrize(
        "metric",
        [
            MethodComparison.compute_psnr,
            MethodComparison.compute_ssim,
            MethodComparison.compute_color_distance,
            MethodComparison.compute_histogram_distance,
        ],
        ids=["psnr", "ssim", "color_distance", "histogram_distance"],
    )
    def test_shape_mismatch_raises(self, metric):
        img1 = np.zeros((32, 32, 3), dtype=np.float32)
        img2 = np.zeros((16, 16, 3), dtype=np.float32)

        with pytest.raises(ValueError, match="Shape mismatch"):
            metric(img1, img2)


class TestCompareMethods:
    """Tests for the compare_methods orchestration."""

    @pytest.fixture
    def source(self):
        return np.random.default_rng(7).random((32, 32, 3)).astype(np.float32)

    @pytest.fixture
    def reference(self):
        return np.random.default_rng(8).random((32, 32, 3)).astype(np.float32)

    @pytest.fixture
    def identity_method(self):
        return lambda src, ref: src

    @pytest.fixture
    def failing_method(self):
        def _fail(src, ref):
            raise RuntimeError("test failure")

        return _fail

    def test_baseline_included(self, source, reference, identity_method):
        cm = MethodComparison()
        methods = {"identity": identity_method}
        results = cm.compare_methods(source, reference, methods, include_baseline=True)
        assert set(results) == {"baseline", "identity"}

    def test_baseline_excluded(self, source, reference, identity_method):
        cm = MethodComparison()
        methods = {"identity": identity_method}
        results = cm.compare_methods(source, reference, methods, include_baseline=False)
        assert set(results) == {"identity"}

    def test_baseline_metrics(self, source, reference, identity_method):
        cm = MethodComparison()
        methods = {"identity": identity_method}
        results = cm.compare_methods(source, reference, methods, include_baseline=True)
        baseline = results["baseline"]
        assert baseline["color_distance"] == pytest.approx(0.0, abs=1e-7)
        assert baseline["histogram_distance"] > 0.0
        assert np.isfinite(baseline["psnr"])
        assert np.isfinite(baseline["ssim"])
        assert "_error" not in baseline
        assert "_metric_errors" not in baseline

    def test_all_metrics_are_plain_floats(self, source, reference, identity_method):
        cm = MethodComparison()
        results = cm.compare_methods(source, reference, {"identity": identity_method})
        for name in ("baseline", "identity"):
            for metric in ("psnr", "ssim", "color_distance", "histogram_distance"):
                assert type(results[name][metric]) is float

    def test_all_required_metrics_present(self, source, reference, identity_method):
        cm = MethodComparison()
        methods = {"identity": identity_method}
        results = cm.compare_methods(source, reference, methods)
        for metric in ("psnr", "ssim", "color_distance", "histogram_distance"):
            assert metric in results["identity"]

    def test_ssim_failure_is_isolated_for_small_images(self):
        source = np.zeros((2, 2, 3), dtype=np.float32)
        reference = np.ones((2, 2, 3), dtype=np.float32)
        cm = MethodComparison()
        results = cm.compare_methods(source, reference, {"identity": lambda s, r: s})
        for name in ("baseline", "identity"):
            entry = results[name]
            assert np.isnan(entry["ssim"])
            assert entry["psnr"] == pytest.approx(0.0, abs=1e-6)
            assert entry["color_distance"] == pytest.approx(0.0, abs=1e-6)
            assert entry["histogram_distance"] == pytest.approx(255.0, rel=1e-6)
            assert isinstance(entry["_metric_errors"], str)
            assert entry["_metric_errors"].startswith("ssim:")
            assert "at least 3x3" in entry["_metric_errors"]

    def test_metric_failure_is_isolated_for_baseline_and_methods(
        self, source, reference, identity_method, monkeypatch
    ):
        def fail_psnr(img1, img2):
            raise RuntimeError("psnr failure")

        monkeypatch.setattr(MethodComparison, "compute_psnr", staticmethod(fail_psnr))
        cm = MethodComparison()
        results = cm.compare_methods(source, reference, {"identity": identity_method})
        for name in ("baseline", "identity"):
            entry = results[name]
            assert np.isnan(entry["psnr"])
            assert np.isfinite(entry["ssim"])
            assert entry["color_distance"] == pytest.approx(0.0, abs=1e-6)
            assert entry["histogram_distance"] > 0.0
            assert isinstance(entry["_metric_errors"], str)
            assert "psnr: psnr failure" in entry["_metric_errors"]

    def test_failing_method_returns_nan_and_keeps_other_methods(
        self, source, reference, failing_method, identity_method
    ):
        cm = MethodComparison()
        methods = {"failer": failing_method, "identity": identity_method}
        results = cm.compare_methods(source, reference, methods)
        entry = results["failer"]
        assert np.isnan(entry["psnr"])
        assert np.isnan(entry["ssim"])
        assert np.isnan(entry["color_distance"])
        assert np.isnan(entry["histogram_distance"])
        assert entry["_error"] == "test failure"
        assert np.isfinite(results["identity"]["ssim"])
        assert "baseline" in results

    def test_multiple_methods(self, source, reference, identity_method):
        cm = MethodComparison()
        methods = {
            "method_a": identity_method,
            "method_b": identity_method,
        }
        results = cm.compare_methods(source, reference, methods, include_baseline=True)
        assert set(results) == {"baseline", "method_a", "method_b"}


class TestRankMethods:
    """Tests for the rank_methods function."""

    def test_ascending_ranks_low_to_high(self):
        cm = MethodComparison()
        results = {
            "A": {"psnr": 10.0},
            "B": {"psnr": 20.0},
            "C": {"psnr": 5.0},
        }
        ranking = cm.rank_methods(results, "psnr", ascending=True)
        assert [name for name, _ in ranking] == ["C", "A", "B"]
        assert all(type(value) is float for _, value in ranking)

    def test_descending_ranks_high_to_low(self):
        cm = MethodComparison()
        results = {
            "A": {"psnr": 10.0},
            "B": {"psnr": 20.0},
            "C": {"psnr": 5.0},
        }
        ranking = cm.rank_methods(results, "psnr", ascending=False)
        assert [name for name, _ in ranking] == ["B", "A", "C"]

    def test_auto_infer_direction_psnr(self):
        cm = MethodComparison()
        results = {"A": {"psnr": 10.0}, "B": {"psnr": 20.0}}
        ranking = cm.rank_methods(results, "psnr", ascending=None)
        assert [name for name, _ in ranking] == ["B", "A"]

    def test_auto_infer_direction_color_distance(self):
        cm = MethodComparison()
        results = {"A": {"color_distance": 0.3}, "B": {"color_distance": 0.1}}
        ranking = cm.rank_methods(results, "color_distance", ascending=None)
        assert [name for name, _ in ranking] == ["B", "A"]

    def test_excludes_baseline(self):
        cm = MethodComparison()
        results = {
            "baseline": {"psnr": 999.0},
            "A": {"psnr": 10.0},
            "B": {"psnr": 20.0},
        }
        ranking = cm.rank_methods(results, "psnr", ascending=False)
        assert [name for name, _ in ranking] == ["B", "A"]

    def test_excludes_nan_entries(self):
        cm = MethodComparison()
        results = {
            "A": {"psnr": 10.0},
            "B": {"psnr": float("nan")},
            "C": {"psnr": 5.0},
        }
        ranking = cm.rank_methods(results, "psnr", ascending=False)
        assert [name for name, _ in ranking] == ["A", "C"]

    def test_excludes_identity_only_for_color_distance(self):
        cm = MethodComparison()
        results = {
            "baseline": {
                "color_distance": 0.0,
                "ssim": 1.0,
                "psnr": 99.0,
                "histogram_distance": 0.0,
            },
            "identity": {
                "color_distance": 0.0,
                "ssim": 0.95,
                "psnr": 30.0,
                "histogram_distance": 0.0,
            },
            "real": {
                "color_distance": 0.2,
                "ssim": 0.8,
                "psnr": 25.0,
                "histogram_distance": 0.1,
            },
        }
        color_ranking = cm.rank_methods(results, "color_distance")
        assert [name for name, _ in color_ranking] == ["real"]

    @pytest.mark.parametrize("metric", ["ssim", "psnr", "histogram_distance"])
    def test_retains_identity_for_fidelity_and_distribution_metrics(self, metric):
        cm = MethodComparison()
        results = {
            "baseline": {
                "color_distance": 0.0,
                "ssim": 1.0,
                "psnr": 99.0,
                "histogram_distance": 0.0,
            },
            "identity": {
                "color_distance": 0.0,
                "ssim": 0.95,
                "psnr": 30.0,
                "histogram_distance": 0.0,
            },
            "real": {
                "color_distance": 0.2,
                "ssim": 0.8,
                "psnr": 25.0,
                "histogram_distance": 0.1,
            },
        }
        ranking = cm.rank_methods(results, metric)
        assert [name for name, _ in ranking] == ["identity", "real"]
        assert all(type(value) is float for _, value in ranking)

    def test_safe_access_skips_missing_non_numeric_bool_and_nan(self):
        cm = MethodComparison()
        results = {
            "numeric": {"psnr": 10.0},
            "missing": {},
            "string": {"psnr": "failed"},
            "boolean": {"psnr": True},
            "nan": {"psnr": float("nan")},
        }
        ranking = cm.rank_methods(results, "psnr")
        assert [name for name, _ in ranking] == ["numeric"]

    def test_explicit_ascending_overrides_direction(self):
        cm = MethodComparison()
        results = {"A": {"psnr": 10.0}, "B": {"psnr": 20.0}}
        ranking = cm.rank_methods(results, "psnr", ascending=True)
        assert [name for name, _ in ranking] == ["A", "B"]


class TestGenerateComparisonReport:
    """Tests for report generation."""

    def test_report_contains_known_metric_values(self):
        cm = MethodComparison()
        results = {
            "test_method": {
                "psnr": 20.0,
                "ssim": 0.9,
                "color_distance": 0.1,
                "histogram_distance": 0.05,
            }
        }
        report = cm.generate_comparison_report(results)
        assert "test_method" in report
        assert "20.00" in report
        assert "0.9000" in report
        assert "0.1000" in report
        assert "0.0500" in report
        assert "Rankings" in report

    def test_report_surfaces_failed_method_error(self):
        cm = MethodComparison()
        results = {
            "broken_method": {
                "psnr": float("nan"),
                "ssim": float("nan"),
                "color_distance": float("nan"),
                "histogram_distance": float("nan"),
                "_error": "RuntimeError: kaboom",
            }
        }
        report = cm.generate_comparison_report(results)
        assert "broken_method" in report
        assert "failed: RuntimeError: kaboom" in report

    def test_report_handles_missing_metric_with_specific_error(self):
        cm = MethodComparison()
        results = {
            "partial": {
                "psnr": 20.0,
                "ssim": 0.9,
                "histogram_distance": 0.05,
            }
        }
        report = cm.generate_comparison_report(results)
        assert "partial" in report
        assert "incomplete:" in report
        assert "missing required metric 'color_distance'" in report

    def test_report_handles_non_numeric_metric_with_specific_error(self):
        cm = MethodComparison()
        results = {
            "bad_number": {
                "psnr": 20.0,
                "ssim": "oops",
                "color_distance": 0.1,
                "histogram_distance": 0.05,
            }
        }
        report = cm.generate_comparison_report(results)
        assert "bad_number" in report
        assert "incomplete:" in report
        assert "metric 'ssim' must be numeric" in report

    def test_report_prints_metric_errors(self):
        cm = MethodComparison()
        results = {
            "A": {
                "psnr": 20.0,
                "ssim": float("nan"),
                "color_distance": 0.1,
                "histogram_distance": 0.05,
                "_metric_errors": "ssim: boom",
            }
        }
        report = cm.generate_comparison_report(results)
        assert "metric errors: ssim: boom" in report
        assert "20.00" in report
        assert "0.1000" in report


class TestFindBestMethod:
    """Tests for find_best_method."""

    def test_returns_best_by_ssim(self):
        cm = MethodComparison()
        results = {
            "A": {"ssim": 0.8, "psnr": 30.0},
            "B": {"ssim": 0.9, "psnr": 25.0},
        }
        name, value = cm.find_best_method(results, "ssim")
        assert name == "B"
        assert value == pytest.approx(0.9)

    def test_returns_best_by_color_distance(self):
        cm = MethodComparison()
        results = {
            "A": {"color_distance": 0.3, "psnr": 30.0},
            "B": {"color_distance": 0.1, "psnr": 25.0},
        }
        name, _ = cm.find_best_method(results, "color_distance")
        assert name == "B"

    def test_raises_on_empty_ranking(self):
        cm = MethodComparison()
        results = {"A": {"ssim": float("nan")}}
        with pytest.raises(ValueError, match="No valid results"):
            cm.find_best_method(results, "ssim")

    def test_excludes_baseline(self):
        cm = MethodComparison()
        results = {
            "baseline": {"ssim": 0.99},
            "A": {"ssim": 0.5},
        }
        name, _ = cm.find_best_method(results, "ssim")
        assert name == "A"

    def test_identity_method_excluded_only_for_color_distance(self):
        cm = MethodComparison()
        results = {
            "identity": {"color_distance": 0.0, "ssim": 0.95},
            "real_method": {"color_distance": 0.3, "ssim": 0.80},
        }
        color_name, _ = cm.find_best_method(results, "color_distance")
        assert color_name == "real_method"
        ssim_name, ssim_value = cm.find_best_method(results, "ssim")
        assert ssim_name == "identity"
        assert ssim_value == pytest.approx(0.95)


class TestMetricDirection:
    """Tests for metric direction mapping."""

    def test_psnr_higher_is_better(self):
        assert _METRIC_DIRECTION["psnr"] is True

    def test_ssim_higher_is_better(self):
        assert _METRIC_DIRECTION["ssim"] is True

    def test_color_distance_lower_is_better(self):
        assert _METRIC_DIRECTION["color_distance"] is False

    def test_histogram_distance_lower_is_better(self):
        assert _METRIC_DIRECTION["histogram_distance"] is False
