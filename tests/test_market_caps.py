"""Market caps: what is fetched again, and what is not."""

import pandas as pd

from index_lib.loaders import market_caps as mc


def _caps(tickers, end):
    days = pd.date_range(end=pd.Timestamp(end).normalize(), periods=5, freq="D")
    return pd.DataFrame({t: [1.0, 2.0, 3.0, 4.0, 5.0] for t in tickers}, index=days)


def _recorder(monkeypatch, have_caps, end):
    calls = []

    def fake(tickers, **_):
        calls.append(sorted(tickers))
        found = [t for t in tickers if t in have_caps]
        return _caps(found, end) if found else mc._empty_caps_frame([])

    monkeypatch.setattr(mc, "fetch_market_caps_yahoo", fake)
    return calls


def test_a_fund_without_caps_is_asked_once(tmp_path, monkeypatch):
    today = pd.Timestamp.today().normalize()
    calls = _recorder(monkeypatch, {"AAPL"}, today)
    mc.load_market_caps(["AAPL", "SPY"], data_dir=str(tmp_path))
    mc.load_market_caps(["AAPL", "SPY"], data_dir=str(tmp_path))
    mc.load_market_caps(["AAPL", "SPY"], data_dir=str(tmp_path), refresh=True)
    assert calls == [["AAPL", "SPY"]]


def test_refresh_skips_current_caps_and_updates_stale_ones(tmp_path, monkeypatch):
    today = pd.Timestamp.today().normalize()
    calls = _recorder(monkeypatch, {"AAPL", "MSFT"}, today - pd.Timedelta(days=60))
    mc.load_market_caps(["AAPL", "MSFT"], data_dir=str(tmp_path))
    calls = _recorder(monkeypatch, {"AAPL", "MSFT"}, today)
    mc.load_market_caps(["AAPL", "MSFT"], data_dir=str(tmp_path), refresh=True)
    mc.load_market_caps(["AAPL", "MSFT"], data_dir=str(tmp_path), refresh=True)
    assert calls == [["AAPL", "MSFT"]]


def test_a_fund_is_asked_again_after_the_retry_window(tmp_path, monkeypatch):
    calls = _recorder(monkeypatch, set(), pd.Timestamp.today())
    old = (pd.Timestamp.today() - pd.Timedelta(days=mc.NO_CAPS_RETRY_DAYS + 1)).date()
    mc._write_no_caps(str(tmp_path), {"SPY": str(old)})
    mc.load_market_caps(["SPY"], data_dir=str(tmp_path))
    assert calls == [["SPY"]]


def test_a_failed_request_is_not_remembered_as_no_caps(tmp_path, monkeypatch):
    calls = []

    def fake(tickers, **_):
        calls.append(sorted(tickers))
        out = mc._empty_caps_frame([])
        out.attrs["failed"] = list(tickers)
        return out

    monkeypatch.setattr(mc, "fetch_market_caps_yahoo", fake)
    mc.load_market_caps(["UNH"], data_dir=str(tmp_path))
    mc.load_market_caps(["UNH"], data_dir=str(tmp_path))
    assert calls == [["UNH"], ["UNH"]]
    assert "UNH" not in mc._read_no_caps(str(tmp_path))
