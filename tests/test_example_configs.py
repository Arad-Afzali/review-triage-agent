"""Proves the actual `configs/smoke_stub.json` file - not a synthetic
in-memory config - loads and runs end to end. Writes to tmp_path rather than
the tracked `results/` directory so running the test suite doesn't grow the
repo on every run; a real manual invocation of
`python -m harness.runner configs/smoke_stub.json` (documented in the build
notes) is what actually populates `results/`.
"""

from __future__ import annotations

from pathlib import Path

from harness import runner, store
from harness.report import render_markdown
from harness.scorer import score_stored_run

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "smoke_stub.json"
from paths import GOLD_PATH, SILVER_PATH  # repo layout lives in one place

from tests.conftest import requires_gold


def test_smoke_stub_config_loads_and_resolves_real_paths():
    config = runner.load_config(CONFIG_PATH)
    reviews_path = (CONFIG_PATH.parent / config["reviews_path"]).resolve()
    assert reviews_path == GOLD_PATH.resolve()


@requires_gold
def test_smoke_stub_config_runs_end_to_end_against_real_gold_csv(tmp_path):
    config = runner.load_config(CONFIG_PATH)
    run_dir = runner.run(
        config,
        config_path=CONFIG_PATH,
        results_root=tmp_path / "results",
        run_id="smoke-test",
    )
    rs = store.RunStore(tmp_path / "results", "smoke-test")
    results = rs.load_results()
    assert len(results) == 50  # gold_candidates.csv has 50 rows

    score = score_stored_run(run_dir, GOLD_PATH, SILVER_PATH)
    assert score.n_gold == 50
    assert score.outcomes.n_found == 50

    report_text = render_markdown(score, rs.load_meta())
    assert "smoke-test" in report_text
    assert "product_line" in report_text
