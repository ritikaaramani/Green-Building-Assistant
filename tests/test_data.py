"""
tests/test_data.py
==================
Unit tests for src.data.load_data and src.data.clean_data.

Run with:
    conda run -n green-building pytest tests/test_data.py -v

All tests here run on small synthetic ENB2012-shaped frames or temp files, so they
need no data. The 15 tests that need the real `dataset-sai/ENB2012_data.xlsx` (whose DVC
object is unreachable, see docs/DVC_STATUS.md) moved to legacy/tests/test_data.py on 2026-11-10.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Make sure the repo root is importable ──────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.load_data import (
    COLUMN_RENAME_MAP,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_energy_efficiency,
    validate_dataframe,
    validation_report,
)
from src.data.clean_data import run_cleaning_pipeline

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def df_minimal_valid():
    """A tiny perfectly-valid ENB2012-shaped DataFrame for fast tests."""
    return pd.DataFrame(
        {
            "relative_compactness": [0.98, 0.74, 0.62],
            "surface_area": [514.5, 612.0, 808.5],
            "wall_area": [294.0, 318.5, 367.5],
            "roof_area": [110.25, 147.0, 220.5],
            "overall_height": [7.0, 5.25, 3.5],
            "orientation": [2, 3, 4],
            "glazing_area": [0.0, 0.1, 0.25],
            "glazing_area_distribution": [0, 1, 3],
            "heating_load": [15.55, 21.33, 10.89],
            "cooling_load": [21.33, 28.11, 14.44],
        }
    )


# ---------------------------------------------------------------------------
# 1. File-loading tests
# ---------------------------------------------------------------------------

class TestLoadEnergyEfficiency:

    def test_load_nonexistent_file_raises(self):
        """Loading a missing file must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="not found"):
            load_energy_efficiency("this/does/not/exist.xlsx")

    def test_load_unsupported_extension_raises(self):
        """Loading an unsupported file type must raise ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
            tmp = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported file extension"):
                load_energy_efficiency(tmp)
        finally:
            os.unlink(tmp)

    def test_load_wrong_schema_raises(self):
        """A CSV with wrong column names must raise ValueError."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as f:
            f.write("col_a,col_b,col_c\n1,2,3\n")
            tmp = f.name
        try:
            with pytest.raises(ValueError, match="Unexpected column layout"):
                load_energy_efficiency(tmp)
        finally:
            os.unlink(tmp)


# ---------------------------------------------------------------------------
# 2. Validation tests
# ---------------------------------------------------------------------------

class TestValidateDataframe:

    def test_valid_frame_passes(self, df_minimal_valid):
        """A clean minimal DataFrame must pass validation."""
        result = validate_dataframe(df_minimal_valid)
        assert result["is_valid"] is True
        assert result["total_missing"] == 0
        assert result["duplicate_rows"] == 0
        assert result["dtype_errors"] == {}
        assert result["range_errors"] == {}

    def test_missing_values_detected(self, df_minimal_valid):
        """Injected NaN must be flagged in the validation report."""
        df = df_minimal_valid.copy()
        df.loc[0, "heating_load"] = np.nan
        result = validate_dataframe(df)
        assert result["total_missing"] == 1
        assert result["missing_per_column"]["heating_load"] == 1
        assert result["is_valid"] is False

    def test_duplicate_rows_detected(self, df_minimal_valid):
        """Appending an exact duplicate row must increment duplicate count."""
        df = pd.concat(
            [df_minimal_valid, df_minimal_valid.iloc[[0]]], ignore_index=True
        )
        result = validate_dataframe(df)
        assert result["duplicate_rows"] == 1

    def test_invalid_orientation_detected(self, df_minimal_valid):
        """Orientation value 99 (not in {2,3,4,5}) must appear in range_errors."""
        df = df_minimal_valid.copy()
        df.loc[0, "orientation"] = 99
        result = validate_dataframe(df)
        assert "orientation" in result["range_errors"]
        assert result["is_valid"] is False

    def test_invalid_glazing_dist_detected(self, df_minimal_valid):
        """Glazing distribution value 9 must appear in range_errors."""
        df = df_minimal_valid.copy()
        df.loc[1, "glazing_area_distribution"] = 9
        result = validate_dataframe(df)
        assert "glazing_area_distribution" in result["range_errors"]
        assert result["is_valid"] is False

    def test_negative_target_detected(self, df_minimal_valid):
        """A negative heating_load must be flagged as a range error."""
        df = df_minimal_valid.copy()
        df.loc[2, "heating_load"] = -5.0
        result = validate_dataframe(df)
        assert "heating_load" in result["range_errors"]
        assert result["is_valid"] is False

    def test_non_numeric_column_detected(self, df_minimal_valid):
        """Casting a numeric column to str must appear in dtype_errors."""
        df = df_minimal_valid.copy()
        df["surface_area"] = df["surface_area"].astype(str)
        result = validate_dataframe(df)
        assert "surface_area" in result["dtype_errors"]
        assert result["is_valid"] is False

    def test_missing_column_raises(self, df_minimal_valid):
        """A DataFrame missing an expected column must raise ValueError."""
        df = df_minimal_valid.drop(columns=["cooling_load"])
        with pytest.raises(ValueError, match="missing expected columns"):
            validate_dataframe(df)


    def test_validation_report_is_string(self, df_minimal_valid):
        """validation_report() must return a non-empty string."""
        report = validation_report(df_minimal_valid)
        assert isinstance(report, str)
        assert len(report) > 0


# ---------------------------------------------------------------------------
# 3. Cleaning-pipeline tests
# ---------------------------------------------------------------------------

class TestCleaningPipeline:

    def test_pipeline_raises_on_missing_raw_file(self, tmp_path):
        """Pipeline must raise FileNotFoundError for a missing raw file."""
        with pytest.raises(FileNotFoundError):
            run_cleaning_pipeline(
                raw_path="no_such_file.xlsx",
                output_path=tmp_path / "clean.csv",
                report_path=tmp_path / "r.txt",
            )
