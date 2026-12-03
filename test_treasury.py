from pathlib import Path
import pytest
from treasury_engine import (
    CurrencyMismatchError,
    ERPAdapterFactory,
    DATA_DIR,
    generate_treasury_datasets,
    run_unit1,
    run_unit2,
    run_unit3,
    run_unit4,
    run_unit5,
)


@pytest.fixture(scope="module")
def setup_data():
    return generate_treasury_datasets(n_days=180, invoices_per_day=20, seed=42, save=True)


def test_all_five_units(setup_data):
    with pytest.raises(CurrencyMismatchError):
        ERPAdapterFactory.create("sap", DATA_DIR / "sap_invoices.csv", strict_currency=True).ingest()

    u1 = run_unit1(strict_demo=True)
    assert u1["subsidiaries_count"] == 15
    assert "expanding_cum_cash_usd" in u1["melted_expanding"].columns

    u2 = run_unit2(u1["merged_invoices"], u1["fx_df"])
    assert len(u2["benchmark_df"]) == 3

    u3 = run_unit3(u1["merged_invoices"], u1["fx_df"])
    assert u3["shares_memory"] is True

    u4 = run_unit4(u1["merged_invoices"], n_paths=1000)
    assert Path(u4["h5_path"]).exists() and Path(u4["memmap_path"]).exists() and Path(u4["plot_path"]).exists()

    u5 = run_unit5(u1["merged_invoices"], epochs=4)
    assert Path(u5["parquet_path"]).exists() and len(u5["forecast_7d_usd"]) == 7
