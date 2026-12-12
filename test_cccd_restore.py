import pandas as pd

from cleaning import clean_and_standardize


def test_cccd_leading_zeros_are_restored():
    df = pd.DataFrame({"CCCD": ["48093132000", "1234567890", "012345678901", None, "0123"]}).astype("string")
    out, rep = clean_and_standardize(df)
    vals = out["cccd"].dropna().tolist()
    assert vals[:3] == ["048093132000", "001234567890", "012345678901"]
    assert vals[3] == "0123"
    assert rep["standardized"]["cccd"] == "cccd"