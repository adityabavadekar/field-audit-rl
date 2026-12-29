"""Unit tests for daily-vs-RPM rate-limit classification and exact-step eval resume."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fieldaudit import EvalEpisodeSpec, build_primary_suite, suite_fingerprint
from fieldaudit.agents.backends import (
    DailyQuotaError,
    OpenRouterBackend,
    RawCompletion,
    classify_rate_limit,
)
from fieldaudit.agents.context import ContextPolicy

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_llm  # noqa: E402


class _FakeAPIError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        body: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.response = SimpleNamespace(status_code=status_code, headers=headers or {})


def test_classify_rate_limit_openrouter_shared_upstream_rpm() -> None:
    exc = _FakeAPIError(
        "Error code: 429 - Provider returned error",
        status_code=429,
        body={
            "message": "Provider returned error",
            "code": 429,
            "metadata": {
                "raw": "prime-intellect/intellect-4:free is temporarily rate-limited upstream. Please retry shortly.",
                "limit_source": "upstream_provider_shared_pool",
                "retry_after_seconds": 1,
                "headers": {"Retry-After": "1"},
            },
        },
        headers={"retry-after": "1"},
    )
    info = classify_rate_limit(exc)
    assert info.kind == "rpm"
    assert info.shared_upstream is True
    assert info.retry_after_s == pytest.approx(1.0)
    assert "temporarily rate-limited upstream" in info.detail


def test_classify_rate_limit_daily_variants() -> None:
    or_daily = _FakeAPIError(
        "Error code: 429 - Rate limit exceeded: free-models-per-day. Add 10 credits.",
        status_code=429,
    )
    assert classify_rate_limit(or_daily).kind == "daily"

    future_reset_ms = str(int((time.time() + 7200) * 1000))
    or_header_daily = _FakeAPIError(
        "Error code: 429 - Rate limit exceeded",
        status_code=429,
        headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": future_reset_ms},
    )
    info = classify_rate_limit(or_header_daily)
    assert info.kind == "daily"
    assert info.retry_after_s is not None and info.retry_after_s > 6000

    gemini_daily = _FakeAPIError(
        "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        status_code=429,
    )
    assert classify_rate_limit(gemini_daily).kind == "daily"

    gemini_rpm = _FakeAPIError(
        "429 RESOURCE_EXHAUSTED: GenerateRequestsPerMinutePerProjectPerModel-FreeTier. Please retry in 14.5s.",
        status_code=429,
    )
    rpm_info = classify_rate_limit(gemini_rpm)
    assert rpm_info.kind == "rpm"
    assert rpm_info.shared_upstream is False
    assert rpm_info.retry_after_s == pytest.approx(14.5)

    server_err = _FakeAPIError("503 Service Unavailable", status_code=503)
    assert classify_rate_limit(server_err).kind == "none"


def test_openrouter_daily_quota_rotates_and_fails_fast() -> None:
    calls: list[str] = []

    class _FakeCompletions:
        def __init__(self, key: str, outcomes: dict[str, Any]) -> None:
            self._key = key
            self._outcomes = outcomes

        def create(self, **kwargs: Any) -> Any:
            calls.append(self._key)
            outcome = self._outcomes[self._key]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class _FakeClient:
        def __init__(self, key: str, outcomes: dict[str, Any]) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions(key, outcomes))

        def close(self) -> None:
            pass

    def _ok_resp() -> Any:
        msg = SimpleNamespace(content='{"tool": "wait", "seconds": 1}', reasoning=None, tool_calls=None)
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=None,
            completion_tokens_details=None,
            cost=0.0,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage, model="test-model")

    daily_err = _FakeAPIError("Error code: 429 - Rate limit exceeded: free-models-per-day", status_code=429)

    # Case 1: both keys exhausted for the day -> fails fast in exactly 2 calls (no long retry loop).
    backend = OpenRouterBackend(
        "test-model:free",
        ["k_exhausted_1", "k_exhausted_2"],
        enable_free_fallback=False,
        min_call_interval_s=0.0,
    )
    outcomes_all_bad = {"k_exhausted_1": daily_err, "k_exhausted_2": daily_err}
    backend._make_client = lambda k: _FakeClient(k, outcomes_all_bad)  # type: ignore[method-assign]
    backend._client = backend._make_client(backend._keys.current)
    calls.clear()
    with pytest.raises(DailyQuotaError):
        backend.complete("sys", [{"role": "user", "content": "hi"}])
    assert len(calls) == 2

    # Case 2: first key hits daily limit, second key is healthy -> rotates immediately and succeeds.
    backend2 = OpenRouterBackend(
        "test-model:free",
        ["k_bad_daily", "k_good"],
        enable_free_fallback=False,
        min_call_interval_s=0.0,
    )
    first_key = backend2._keys.current
    second_key = "k_good" if first_key == "k_bad_daily" else "k_bad_daily"
    outcomes_mixed = {first_key: daily_err, second_key: _ok_resp()}
    backend2._make_client = lambda k: _FakeClient(k, outcomes_mixed)  # type: ignore[method-assign]
    backend2._client = backend2._make_client(first_key)
    calls.clear()
    comp = backend2.complete("sys", [{"role": "user", "content": "hi"}])
    assert calls == [first_key, second_key]
    assert comp.prompt_tokens == 10


class _ScriptedBackend:
    """Deterministic native-tool fake backend for exact-step resume verification."""

    def __init__(self, actions: list[tuple[str, dict[str, Any]]], *, step_offset: int = 0) -> None:
        self.model = "scripted-test"
        self.cache_mode = "test"
        self._compat = SimpleNamespace(native_tools=True)
        self._actions = list(actions)
        self._step_offset = step_offset
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, system_prompt: str, history: list[dict[str, Any]]) -> RawCompletion:
        idx = len(self.calls)
        g_idx = idx + self._step_offset
        self.calls.append(json.loads(json.dumps(history)))
        name, args = self._actions[idx]
        return RawCompletion(
            text=f"step {g_idx + 1}",
            model=self.model,
            prompt_tokens=100 + g_idx * 10,
            cached_tokens=50,
            output_tokens=20,
            thought_tokens=5,
            total_tokens=125 + g_idx * 10,
            cost_usd=0.001,
            cost_without_cache_usd=0.002,
            cache_savings_usd=0.001,
            tool_call_id=f"call_{g_idx + 1}",
            tool_name=name,
            tool_args=args,
        )

    def close(self) -> None:
        pass


def test_exact_step_resume_matches_uninterrupted_episode() -> None:
    job = build_primary_suite(presets=["nominal"], max_per_preset=1, max_steps=15)[0]
    scripted = [
        ("query_map", {"action": "overview"}),
        ("search_records", {"query": "permit", "top_k": 3}),
        ("wait", {"seconds": 2}),
        ("submit_mission", {"status": "COMPLETE", "summary": "done"}),
    ]

    full_steps: list[dict[str, Any]] = []
    full_backend = _ScriptedBackend(scripted)
    full_rec = eval_llm._run_episode(
        provider="openrouter",
        model="scripted-test",
        job=job,
        context_policy=ContextPolicy(first_trigger_step=35, interval_steps=10, recent=10),
        backend=full_backend,
        on_step=full_steps.append,
    )
    assert len(full_backend.calls) == 4
    assert [s["step"] for s in full_steps] == [1, 2, 3, 4]

    # Resume from step 2: replay steps 1..2 with 0 backend calls, then call LLM for steps 3..4 only.
    resumed_steps: list[dict[str, Any]] = []
    resume_backend = _ScriptedBackend(scripted[2:], step_offset=2)
    resumed_rec = eval_llm._run_episode(
        provider="openrouter",
        model="scripted-test",
        job=job,
        context_policy=ContextPolicy(first_trigger_step=35, interval_steps=10, recent=10),
        resume_steps=full_steps[:2],
        backend=resume_backend,
        on_step=resumed_steps.append,
    )

    assert len(resume_backend.calls) == 2
    assert [s["step"] for s in resumed_steps] == [3, 4]
    assert resumed_rec["steps"] == full_rec["steps"] == 4
    assert resumed_rec["full_reward"] == full_rec["full_reward"]
    assert resumed_rec["battery_left"] == full_rec["battery_left"]
    assert resumed_rec["status"] == full_rec["status"]
    assert resumed_rec["llm"]["turns"] == 4
    assert resumed_rec["llm"]["prompt_tokens"] == full_rec["llm"]["prompt_tokens"]
    # Step 3 prompt seen by the resumed backend has the same message count & memory/status tail as uninterrupted.
    assert len(resume_backend.calls[0]) == len(full_backend.calls[2])
    assert resume_backend.calls[0][-1]["content"] == full_backend.calls[2][-1]["content"]


def test_load_resume_plan_handles_completed_errored_interrupted_and_unstarted(tmp_path: Path) -> None:
    suite_jobs: list[EvalEpisodeSpec] = build_primary_suite(presets=["nominal"], max_per_preset=6, max_steps=55)
    fp = suite_fingerprint(suite_jobs)
    log_path = tmp_path / "eval_test.jsonl"
    rows: list[dict[str, Any]] = [
        {
            "event": "eval_start",
            "suite": "primary",
            "suite_fingerprint": fp,
            "provider": "openrouter",
            "model": "prime-intellect/intellect-4:free",
            "total_episodes": 6,
            "max_steps": 55,
            "compact_step": 35,
            "compact_interval": 10,
            "compact_recent": 10,
            "task": "auto",
        },
        # Seed 10200: completed cleanly -> must be skipped
        {"event": "ep_step", "split": "primary", "preset": "nominal", "seed": 10200, "step": 1, "action": {"tool": "wait", "seconds": 1}},
        {"split": "primary", "preset": "nominal", "seed": 10200, "task_family": "shift_change_hindsight", "steps": 1, "full_reward": 0.5, "core_pass": True},
        # Seed 10201: 3 steps then errored -> must resume at step 3
        {"event": "ep_step", "split": "primary", "preset": "nominal", "seed": 10201, "step": 1, "action": {"tool": "wait", "seconds": 1}},
        {"event": "ep_step", "split": "primary", "preset": "nominal", "seed": 10201, "step": 2, "action": {"tool": "wait", "seconds": 1}},
        {"event": "ep_step", "split": "primary", "preset": "nominal", "seed": 10201, "step": 3, "action": {"tool": "wait", "seconds": 1}},
        {"split": "primary", "preset": "nominal", "seed": 10201, "task_family": "emissivity_cover_trap", "error": "429"},
        # Seed 10202: interrupted at step 2 with NO final record -> must resume at step 2
        {"event": "ep_step", "split": "primary", "preset": "nominal", "seed": 10202, "step": 1, "action": {"tool": "wait", "seconds": 1}},
        {"event": "ep_step", "split": "primary", "preset": "nominal", "seed": 10202, "step": 2, "action": {"tool": "wait", "seconds": 1}},
        # Seeds 10203, 10204, 10205: never started -> must be scheduled at step 0
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ns = argparse.Namespace(
        provider="openrouter",
        model="x",
        suite="primary",
        max_steps=55,
        compact_step=35,
        compact_interval=10,
        compact_recent=10,
        task="auto",
    )
    jobs, resume_steps, prior_results, out_fp, _, _ = eval_llm._load_resume_plan(log_path, ns)
    assert out_fp == fp
    assert [r["seed"] for r in prior_results] == [10200]
    assert [j.seed for j in jobs] == [10201, 10202, 10203, 10204, 10205]
    assert [len(resume_steps[(j.split, j.preset, j.seed)]) for j in jobs] == [3, 2, 0, 0, 0]


def test_nvidia_nim_provider_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from fieldaudit.agents.backends import create_backend, default_model_for_provider
    from fieldaudit.constants import DEFAULT_NVIDIA_MODEL, NVIDIA_BASE_URL, LLMProvider

    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test-placeholder")
    backend = create_backend(
        LLMProvider.NVIDIA,
        None,
        temperature=0.2,
        explicit_cache=False,
        enable_free_fallback=False,
    )
    try:
        assert isinstance(backend, OpenRouterBackend)
        assert backend.model == DEFAULT_NVIDIA_MODEL == default_model_for_provider(LLMProvider.NVIDIA)
        assert backend._base_url == NVIDIA_BASE_URL
        assert backend._pool_name == "nvidia"
        assert backend.cache_mode == "nvidia_nim"
        assert backend._min_interval_s >= 1.5
    finally:
        backend.close()


def test_json_mode_unwraps_parameters_wrapper() -> None:
    from fieldaudit.agents.llm_agent import LLMAgent

    backend = _ScriptedBackend([])
    agent = LLMAgent(provider="openrouter", model="scripted-test", backend=backend)
    for key in ("arguments", "parameters", "params", "args"):
        comp = RawCompletion(
            text=json.dumps({"tool": "scan_thermal", key: {"yaw_deg": 90}}),
            model="scripted-test",
            prompt_tokens=10,
            cached_tokens=0,
            output_tokens=5,
            thought_tokens=0,
            total_tokens=15,
            cost_usd=0.0,
            cost_without_cache_usd=0.0,
            cache_savings_usd=0.0,
        )
        action, _ = agent._record_completion(0, comp)
        assert action == {"tool": "scan_thermal", "yaw_deg": 90}


def test_is_transient_error_matches_openai_timeout() -> None:
    from fieldaudit.agents.backends.resilience import is_transient_error

    assert is_transient_error("Request timed out.") is True
    assert is_transient_error("Connection error.") is True
    assert is_transient_error("504 Gateway Time-out") is True
    assert is_transient_error("irrelevant", TimeoutError("read")) is True
    assert is_transient_error("400 Bad Request") is False


def test_log_finding_and_log_limitation_schemas() -> None:
    from fieldaudit.schemas import LogFindingAction, LogLimitationAction

    f = LogFindingAction(
        asset="VLV-825",
        room="R6",
        fault="gas_leak",
        evidence=["SCAN-003", "RET-005"],
    )
    assert f.tool == "log_finding" and f.asset == "VLV-825" and f.room == "R6"

    lim = LogLimitationAction(
        scope="R7",
        reason="INTERLOCK_BLOCKED",
        subsystem="drive",
    )
    assert lim.tool == "log_limitation" and lim.scope == "R7" and lim.subsystem == "drive"




