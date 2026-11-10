"""
legacy/tests/test_data.py
=========================
The 15 ENB2012 tests that need the real `dataset-sai/ENB2012_data.xlsx`, split out of
`tests/test_data.py` on 2026-11-10 (Part 1, branch `part1-model-testing`). The test bodies are
unchanged; the 13 tests that run on synthetic frames stay in `tests/test_data.py`.

Why legacy: the file's DVC object (md5 a708d1e11eb6ffe4cf039e32f0bdbf64) is in no reachable
cache (docs/DVC_STATUS.md), so these tests could only ever skip. See legacy/tests/README.md.

Not collected by the default `pytest` run (testpaths = ["tests"]). Once the file is pulled:
    WANDB_MODE=disabled python -m pytest legacy/tests/test_data.py -v
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]  # legacy/tests/ -> repo root

from src.data.load_data import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    load_energy_efficiency,
    validate_dataframe,
)
from src.data.clean_data import run_cleaning_pipeline  # noqa: E402

XLSX_PATH = REPO_ROOT / "dataset-sai" / "ENB2012_data.xlsx"
CSV_PATH = REPO_ROOT / "dataset-sai" / "ENB2012_data.csv"

_real_data_available = XLSX_PATH.exists()

skip_if_no_data = pytest.mark.skipif(
    not _real_data_available,
    reason=f"Real dataset not found at {XLSX_PATH}",
)


@pytest.fixture(scope="module")
def df_xlsx():
    """Load the ENB2012 Excel file once per test module."""
    return load_energy_efficiency(XLSX_PATH)


@pytest.fixture
def raw_xlsx_path():
    return XLSX_PATH


# ---------------------------------------------------------------------------
# 1. File-loading tests
# ---------------------------------------------------------------------------

class TestLoadEnergyEfficiency:

    @skip_if_no_data
    def test_load_xlsx_returns_dataframe(self, df_xlsx):
        """Loading the Excel file must return a non-empty DataFrame."""
        assert isinstance(df_xlsx, pd.DataFrame)
        assert len(df_xlsx) > 0

    @skip_if_no_data
    def test_xlsx_row_count(self, df_xlsx):
        """ENB2012 must have exactly 768 rows."""
        assert len(df_xlsx) == 768, (
            f"Expected 768 rows, got {len(df_xlsx)}"
        )

    @skip_if_no_data
    def test_xlsx_column_count(self, df_xlsx):
        """ENB2012 must have exactly 10 columns."""
        assert df_xlsx.shape[1] == 10

    @skip_if_no_data
    def test_column_names_renamed_correctly(self, df_xlsx):
        """All X1–X8/Y1/Y2 columns must be renamed to descriptive names."""
        expected = set(FEATURE_COLUMNS + TARGET_COLUMNS)
        assert set(df_xlsx.columns) == expected, (
            f"Column mismatch.\nExpected: {sorted(expected)}\n"
            f"Got     : {sorted(df_xlsx.columns)}"
        )

    @skip_if_no_data
    def test_feature_columns_present(self, df_xlsx):
        """Every feature column must be present."""
        for col in FEATURE_COLUMNS:
            assert col in df_xlsx.columns, f"Feature column missing: {col}"

    @skip_if_no_data
    def test_target_columns_present(self, df_xlsx):
        """Both target columns (heating_load, cooling_load) must be present."""
        for col in TARGET_COLUMNS:
            assert col in df_xlsx.columns, f"Target column missing: {col}"

    @skip_if_no_data
    def test_all_columns_numeric(self, df_xlsx):
        """Every column must be numeric (float or int)."""
        non_numeric = [
            c for c in df_xlsx.columns
            if not pd.api.types.is_numeric_dtype(df_xlsx[c])
        ]
        assert non_numeric == [], (
            f"Non-numeric columns found: {non_numeric}"
        )

    @skip_if_no_data
    def test_csv_load_same_shape(self):
        """ENB2012 CSV must load with the same shape as the Excel version."""
        if not CSV_PATH.exists():
            pytest.skip(f"CSV not found at {CSV_PATH}")
        df_csv = load_energy_efficiency(CSV_PATH)
        assert df_csv.shape[0] == 768
        assert df_csv.shape[1] == 10

    def test_rename_columns_false_keeps_x_names(self):
        """With rename_columns=False the original X1/Y1 names must be kept."""
        if not XLSX_PATH.exists():
            pytest.skip("Real dataset not found")
        df = load_energy_efficiency(XLSX_PATH, rename_columns=False)
        assert "X1" in df.columns
        assert "Y1" in df.columns
        assert "relative_compactness" not in df.columns


# ---------------------------------------------------------------------------
# 2. Validation tests
# ---------------------------------------------------------------------------

class TestValidateDataframe:

    @skip_if_no_data
    def test_real_dataset_passes_validation(self, df_xlsx):
        """The real ENB2012 Excel dataset must pass all validation checks."""
        result = validate_dataframe(df_xlsx)
        assert result["is_valid"] is True, (
            f"Real dataset failed validation:\n"
            f"  missing: {result['total_missing']}\n"
            f"  dtype errors: {result['dtype_errors']}\n"
            f"  range errors: {result['range_errors']}"
        )


# ---------------------------------------------------------------------------
# 3. Cleaning-pipeline tests
# ---------------------------------------------------------------------------

class TestCleaningPipeline:

    @skip_if_no_data
    def test_pipeline_runs_and_produces_output(self, tmp_path):
        """The cleaning pipeline must complete without error."""
        out_csv = tmp_path / "clean.csv"
        rep_txt = tmp_path / "report.txt"
        result = run_cleaning_pipeline(
            raw_path=XLSX_PATH,
            output_path=out_csv,
            report_path=rep_txt,
        )
        assert out_csv.exists(), "Cleaned CSV not written."
        assert rep_txt.exists(), "Cleaning report not written."
        assert "df_clean" in result
        assert "report_text" in result

    @skip_if_no_data
    def test_cleaned_csv_has_correct_columns(self, tmp_path):
        """Cleaned CSV must contain all 10 renamed columns."""
        out_csv = tmp_path / "clean.csv"
        result = run_cleaning_pipeline(
            raw_path=XLSX_PATH,
            output_path=out_csv,
            report_path=tmp_path / "r.txt",
        )
        df_clean = pd.read_csv(out_csv)
        expected = set(FEATURE_COLUMNS + TARGET_COLUMNS)
        assert set(df_clean.columns) == expected

    @skip_if_no_data
    def test_cleaned_csv_has_no_missing_values(self, tmp_path):
        """Cleaned CSV must have zero missing values."""
        out_csv = tmp_path / "clean.csv"
        result = run_cleaning_pipeline(
            raw_path=XLSX_PATH,
            output_path=out_csv,
            report_path=tmp_path / "r.txt",
        )
        df_clean = pd.read_csv(out_csv)
        assert df_clean.isnull().sum().sum() == 0

    @skip_if_no_data
    def test_raw_file_unchanged_after_pipeline(self, tmp_path):
        """The raw Excel file must not be modified by the pipeline."""
        import hashlib

        def md5(p: Path) -> str:
            h = hashlib.md5()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            return h.hexdigest()

        checksum_before = md5(XLSX_PATH)
        run_cleaning_pipeline(
            raw_path=XLSX_PATH,
            output_path=tmp_path / "clean.csv",
            report_path=tmp_path / "r.txt",
        )
        checksum_after = md5(XLSX_PATH)
        assert checksum_before == checksum_after, (
            "Raw file was modified by the cleaning pipeline!"
        )

    @skip_if_no_data
    def test_decisions_list_populated(self, tmp_path):
        """Pipeline must return at least one documented cleaning decision."""
        result = run_cleaning_pipeline(
            raw_path=XLSX_PATH,
            output_path=tmp_path / "clean.csv",
            report_path=tmp_path / "r.txt",
        )
        assert isinstance(result["decisions"], list)
        assert len(result["decisions"]) >= 1
