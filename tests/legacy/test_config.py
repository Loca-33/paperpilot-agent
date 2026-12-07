from paperpilot.config import is_local_development


def test_environment_policy_defaults_to_production(monkeypatch) -> None:
    monkeypatch.delenv("PAPERPILOT_ENV", raising=False)

    assert is_local_development() is False


def test_environment_policy_accepts_explicit_local_values(monkeypatch) -> None:
    for value in ("development", "DEV", "local"):
        monkeypatch.setenv("PAPERPILOT_ENV", value)
        assert is_local_development() is True


def test_environment_policy_rejects_production_value(monkeypatch) -> None:
    monkeypatch.setenv("PAPERPILOT_ENV", "production")

    assert is_local_development() is False
