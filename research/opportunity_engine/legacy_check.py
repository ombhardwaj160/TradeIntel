"""Run two known legacy sentinels with their default writable paths redirected."""
from pathlib import Path
import tempfile

import pytest
import src.analysis.forward_paper_trading as old


def main():
    root = Path(__file__).resolve().parent
    import src
    tests = Path(src.__file__).resolve().parent.parent / "tests"
    with tempfile.TemporaryDirectory(dir=root) as workspace:
        path = Path(workspace)
        journal = old.PaperTradingJournal
        store = old.ParquetCandleStore
        # The legacy test constructor touches its defaults before the test
        # installs fixtures. Route both defaults into the disposable area.
        original = old.ForwardPaperTradingEngine.__init__
        def contained(self):
            try:
                old.PaperTradingJournal = lambda: journal(str(path/"empty.db"))
                old.ParquetCandleStore = lambda: store(path/"candles")
                original(self)
            finally:
                old.PaperTradingJournal, old.ParquetCandleStore = journal, store
        old.ForwardPaperTradingEngine.__init__ = contained
        return pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp",str(path/"pytest"),
            str(tests/"test_phase12e_research.py")+"::test_causal_feature_embargo",
            str(tests/"test_phase12f_forward_paper_trading.py")+"::test_adverse_execution_simulation"])


if __name__=="__main__":
    raise SystemExit(main())

