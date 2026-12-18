import pandas as pd
import pytest

from arintent import data
from arintent.text import normalize


def test_normalize_strips_diacritics_and_tatweel():
    assert normalize("مَرْحَبـــا") == "مرحبا"


def test_normalize_digits_and_spaces():
    assert normalize("  رقم   ١٢٣ ") == "رقم 123"


def test_aggressive_merges_letter_variants():
    assert normalize("أحمد إلى مدرسة", aggressive=True) == "احمد الي مدرسه"
    assert normalize("أحمد") == "أحمد"


def test_load_split_reads_and_cleans(tmp_path):
    pd.DataFrame({"label": [" a ", "b", None], "text": ["x", "y", "z"]}).to_csv(
        tmp_path / "Banking77_Arabized_PAL_test.csv", index=False)
    df = data.load_split(tmp_path, "PAL_test")
    assert df["label"].tolist() == ["a", "b"]


def test_load_split_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(data.DataError, match="download_data"):
        data.load_split(tmp_path, "PAL_test")


def test_load_split_rejects_wrong_columns(tmp_path):
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "Banking77_Arabized_PAL_test.csv", index=False)
    with pytest.raises(data.DataError, match="label"):
        data.load_split(tmp_path, "PAL_test")


def test_label_list_is_sorted_union():
    a = pd.DataFrame({"label": ["b", "a"]})
    b = pd.DataFrame({"label": ["c", "a"]})
    assert data.label_list(a, b) == ["a", "b", "c"]
