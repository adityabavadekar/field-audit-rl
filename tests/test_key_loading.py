from fieldaudit.agents.llm_agent import load_local_api_keys


def test_comma_separated_keys(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text('TEST_PROVIDER_KEY="alpha, beta,,alpha"\nTEST_PROVIDER_KEY_2="gamma", "delta"\n')
    monkeypatch.setenv("TEST_PROVIDER_KEY", "first, alpha")
    assert load_local_api_keys(("TEST_PROVIDER_KEY",), path) == [
        "first", "alpha", "beta", "gamma", "delta"
    ]
