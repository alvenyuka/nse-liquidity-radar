"""Unit tests for the price-cleaning rules, on small hand-built frames."""
import pandas as pd

from clean_prices import correct_wrong_years, drop_duplicate_stock_dates, drop_index_codes


def test_drop_index_codes_removes_only_caret_prefixed_codes():
    table = pd.DataFrame({
        "stock_code": ["KCB", "^NASI", "EQTY", "^N20I"],
        "trade_date": pd.to_datetime(["2020-01-01"] * 4),
    })
    kept = drop_index_codes(table)
    assert sorted(kept["stock_code"]) == ["EQTY", "KCB"]


def test_drop_duplicate_stock_dates_keeps_the_first_copy():
    table = pd.DataFrame({
        "stock_code": ["KCB", "KCB", "EQTY"],
        "trade_date": pd.to_datetime(["2017-03-24", "2017-03-24", "2017-03-24"]),
        "close_price": [35.0, 35.0, 32.0],
    })
    deduplicated = drop_duplicate_stock_dates(table)
    assert sorted(deduplicated["stock_code"]) == ["EQTY", "KCB"]


def test_correct_wrong_years_moves_the_date_into_the_year_of_its_file():
    table = pd.DataFrame({
        "stock_code": ["ABSA", "ABSA"],
        "trade_date": pd.to_datetime(["2017-05-08", "2015-05-09"]),
        "intended_year": [2017, 2017],
    })
    corrected = correct_wrong_years(table)
    assert corrected["trade_date"].tolist() == [pd.Timestamp("2017-05-08"), pd.Timestamp("2017-05-09")]


def test_drop_duplicate_stock_dates_is_a_no_op_when_nothing_overlaps():
    table = pd.DataFrame({
        "stock_code": ["KCB", "KCB"],
        "trade_date": pd.to_datetime(["2021-01-04", "2021-01-05"]),
        "intended_year": [2021, 2021],
        "close_price": [50.0, 51.0],
    })
    deduplicated = drop_duplicate_stock_dates(table)
    assert len(deduplicated) == 2
