import json

import bondengine
from bondengine.__main__ import main

REQUEST = {
    "term": {"issue_date": "2025-01-15", "maturity_date": "2035-01-15", "coupon_rate": 0.07},
    "settlement": "2026-12-07",
    "clean_price": 98.0,
}


def test_demo_runs_end_to_end_on_the_sample_data(capsys):
    assert main([]) == 0
    output = capsys.readouterr().out
    assert bondengine.__version__ in output
    for section in ("1. Discount curve", "2. Bonds", "3. Yield", "4. Batch", "5. Price elasticity"):
        assert section in output


def test_price_command_prints_json(tmp_path, capsys):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(REQUEST), encoding="utf-8")
    assert main(["price", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["clean"] == 98.0


def test_bad_request_gives_a_message_not_a_traceback(tmp_path, capsys):
    path = tmp_path / "request.json"
    for content in ("not json", "{}", '{"term": 5, "settlement": "2026-01-01", "yield": 1}'):
        path.write_text(content, encoding="utf-8")
        assert main(["price", str(path)]) == 2
        assert capsys.readouterr().err.startswith("error:")
    assert main(["price", str(tmp_path / "missing.json")]) == 2
