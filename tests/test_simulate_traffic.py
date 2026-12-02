"""The traffic simulator must explain a missing API instead of crashing."""
from src.monitoring import simulate_traffic


def test_post_returns_zero_when_nothing_is_listening():
    assert simulate_traffic.post("http://127.0.0.1:1/predict", {"text": "hello there"}) == 0


def test_main_reports_an_unreachable_api(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["simulate_traffic", "--mode", "drift", "--n", "2", "--url", "http://127.0.0.1:1/predict"])
    assert simulate_traffic.main() == 1
    assert "Is the API running" in capsys.readouterr().out
