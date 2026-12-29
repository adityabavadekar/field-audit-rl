import json
from types import SimpleNamespace

import pytest

from fieldaudit import EnvConfig, FieldAuditEnv
from fieldaudit.agents.context import DEFAULT_POLICY, ContextPolicy, InspectionContext, call_text, stub
from fieldaudit.agents.llm_agent import LLMAgent, RawCompletion, format_agent_obs
from fieldaudit.agents.training import training_pairs
from fieldaudit.tool_contracts import clip_text


@pytest.fixture
def env():
    e = FieldAuditEnv(EnvConfig(task_family="shift_change_hindsight"))
    yield e
    e.close()


def test_batch_threshold_preserves_all_pairs_and_mutable_tail(env):
    obs, _ = env.reset(seed=42)
    ctx = InspectionContext(ContextPolicy(first_trigger_step=3, interval_steps=3, recent=2))
    ctx.observe(obs, format_agent_obs(obs))
    root = ctx.history[0].copy()
    actions = [
        {"tool": "search_records", "query": "permit"},
        {"tool": "read_record", "doc_id": "RET-004"},
        {"tool": "navigate_to", "room": "R90"},
        {"tool": "scan_lidar"},
        {"tool": "capture_and_describe"},
        {"tool": "scan_lidar"},
        {"tool": "wait"},
        {"tool": "scan_thermal"},
        {"tool": "scan_lidar"},
        {"tool": "scan_acoustic"},
        {"tool": "sample_gas"},
    ]
    for step, action in enumerate(actions, 1):
        obs, *_ = env.step(action)
        text = format_agent_obs(obs)
        messages = ctx.observe(obs, text, action)
        assert ctx.last_batch == {3: 1, 6: 3, 9: 3}.get(step, 0)
        assert len(messages) == 1 + 2 * step
        assert messages[0] == root
        assert [m["content"] for m in messages[1::2]] == [call_text(a) for a in actions[:step]]
        joined = "\n".join(m["content"] for m in messages)
        assert joined.count("Memory\n") == joined.count("Status: battery=") == 1
        assert joined.endswith(f"decisions_left={obs.max_steps - step}")
        assert text.rsplit("\nStatus:", 1)[0] in messages[-1]["content"]
        if step == 1:
            ids = [h["doc_id"] for h in obs.last_tool_result["hits"]]
    assert ids and all(k in messages[2]["content"] for k in ids)
    assert "RET-004" in messages[4]["content"] and "35C" in messages[4]["content"]
    assert "UNKNOWN_ROOM" in messages[6]["content"]
    assert "OCR:" in messages[10]["content"] or "SCAN-" in messages[10]["content"]
    assert joined.count("obstacles:") == 1
    assert "failed: navigate_to(room=R90)" in joined
    assert "queries: permit" in joined and "read: RET-004" in joined


def test_capture_stub_positions_and_ocr():
    o = SimpleNamespace(
        last_tool="capture_and_describe",
        last_tool_ok=True,
        last_tool_result={
            "reading_id": "SCAN-003",
            "observation": "description: long\nobjects:\n - valve (left): red; OCR: MV-73?\n - pipe (far right): blue",
        },
    )
    assert stub(o) == "SCAN-003 valve (left); OCR: MV-73?; pipe (far right)"


def test_snapshot_survives_compaction_and_training_reads_exact_input(env, tmp_path):
    class Backend:
        cache_mode = "none"

        def complete(self, system, history):
            self.last_prompt = {"system": system, "messages": history.copy()}
            return RawCompletion(
                "",
                "test",
                1,
                0,
                1,
                0,
                2,
                0,
                0,
                0,
                tool_call_id=str(len(history)),
                tool_name="wait",
                tool_args={"seconds": 1},
                reasoning_text="NEVER REPLAY",
            )

    agent = LLMAgent(
        backend=Backend(),
        context_policy=ContextPolicy(first_trigger_step=3, interval_steps=2, recent=1),
    )
    obs, _ = env.reset(seed=42)
    log = tmp_path / "test.jsonl"
    with log.open("w") as f:
        for _ in range(4):
            action, turn = agent.act(obs)
            print(json.dumps({"event": "turn", "llm": agent.turn_record_dict(turn)}), file=f)
            obs, *_ = env.step(action)
    saved = list(training_pairs(log))
    assert saved == [(turn.prompt_json, turn.action) for turn in agent.turns]
    assert all("NEVER REPLAY" not in prompt for prompt, _ in saved)
    assert "tool_calls" in json.loads(saved[1][0])["messages"][1]
    messages = json.loads(saved[-1][0])["messages"]
    assert messages[1]["content"] == "wait(seconds=1)"
    assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"]
    assert agent.context.cut == 2
    log.write_text('{"event":"ep_step"}\n')
    with pytest.raises(ValueError, match="Missing saved prompt"):
        list(training_pairs(log))


def test_sandbox_updates_status_and_does_not_keep_stale_memory():
    from scripts.agent_sandbox import SandboxSession

    s = SandboxSession()
    try:
        for _ in range(3):
            data = s.step('{"tool":"search_records","query":"permit"}')
        assert data["messages"][-2]["content"] == "search_records(query=permit)"
        assert data["current_obs"].endswith("decisions_left=57")
        assert sum("Memory\n" in m["content"] for m in data["messages"]) == 1
        assert data["context_stats"]["total_context_est_tokens"] > 0
        assert "queries: permit" not in s.reset()["current_obs"]
    finally:
        s.env.close()


def test_read_unread_and_latest_lidar(env):
    ctx = InspectionContext(ContextPolicy(first_trigger_step=2, interval_steps=1, recent=1))
    obs, _ = env.reset(seed=42)
    ctx.observe(obs, format_agent_obs(obs))

    def run(**action):
        obs, *_ = env.step(action)
        return ctx.observe(obs, format_agent_obs(obs), action)

    run(tool="search_records", query="permit")
    first = next(iter(ctx.memory.found))
    messages = run(tool="read_record", doc_id=first)
    assert first in ctx.memory.read
    assert first not in next((l for l in messages[-1]["content"].splitlines() if l.startswith("unread:")), "")
    run(tool="scan_lidar")
    run(tool="scan_lidar")
    messages = run(tool="wait")
    assert "superseded" in messages[6]["content"]
    assert "obstacles:" in messages[8]["content"]
    assert messages[-1]["content"].endswith("decisions_left=55")


def test_native_gemini_request_snapshot(monkeypatch, env):
    from google import genai
    from google.genai import types

    from fieldaudit.agents.backends.gemini import GeminiBackend

    seen = []

    def generate_content(**request):
        seen.append(request)
        part = types.Part.from_function_call(name="wait", args={"seconds": 1})
        part.thought_signature = b"opaque"
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model", parts=[types.Part(thought=True, text="exclude this"), part]
                    )
                )
            ]
        )

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(genai, "Client", lambda **kwargs: fake)
    backend = GeminiBackend("fixture", ["test"])
    monkeypatch.setattr(backend._pacer, "wait_turn", lambda: None)
    agent = LLMAgent("gemini", backend=backend)
    obs, _ = env.reset(seed=42)
    action, _ = agent.act(obs)
    obs, *_ = env.step(action)
    _, turn = agent.act(obs)
    request = json.loads(turn.prompt_json)
    assert "exclude this" not in turn.prompt_json
    assert request["config"]["tools"]
    assert request["contents"] == [c.model_dump(mode="json", exclude_none=True) for c in seen[-1]["contents"]]
    assert request["contents"][1]["parts"][0]["thought_signature"]


def test_compaction_marks_only_clipped_text_and_never_clips_status_room_or_scope():
    from fieldaudit.agents.context import Memory, _clip, _facts

    assert _clip("abcd", 4) == "abcd"
    assert _clip("abcde", 4) == "abcd..."
    assert _facts("Alpha one. Beta two. Gamma three. Delta four. Epsilon five. Zeta six.") == (
        "Alpha one. Beta two. Gamma three. Delta four. Epsilon five. ..."
    )
    assert _facts("Header\n- ERR_A: reset\nFooter") == "... | ERR_A: reset | ..."

    # Permit search must never clip status, room, or scope text.
    obs = SimpleNamespace(
        last_tool="search_records",
        last_tool_ok=True,
        last_tool_result={
            "hits": [
                {
                    "doc_id": "PRM-006",
                    "room_hint": "R6",
                    "title": "Permit MP-214 (ACTIVE): Authorized Maintenance Flush (R6)",
                },
                {
                    "doc_id": "PRM-007",
                    "room_hint": "R1",
                    "title": "Permit MP-846 (EXPIRED): Prior Shift Flush (R1)",
                },
            ]
        },
    )
    out = stub(obs)
    assert "Permit MP-214 (ACTIVE): Authorized Maintenance Flush (R6)" in out
    assert "Permit MP-846 (EXPIRED): Prior Shift Flush (R1)" in out
    assert "..." not in out

    # Long documents still never drop status, room, or scope clauses.
    long_doc = "\n".join(
        [
            "Filler sentence one about routine housekeeping.",
            "Filler sentence two about paint drying.",
            "Filler sentence three about shift coffee.",
            "Filler sentence four about hallway mats.",
            "Filler sentence five about signage spacing.",
            "STATUS: EXPIRED — Scope: Prior Shift Flush covering HX-720 in R1.",
        ]
    )
    facts = _facts(long_doc)
    assert "STATUS: EXPIRED" in facts
    assert "Scope: Prior Shift Flush covering HX-720 in R1." in facts

    # Failure memory never clips status, room, or scope fields.
    mem = Memory()
    fail_obs = SimpleNamespace(
        step=3,
        last_tool="operate_mechanism",
        last_tool_ok=False,
        last_tool_result={"error": "DOOR_LOCKED", "status": "blocked", "room": "R7", "scope": "vault_access"},
        local_exits=[],
    )
    mem.update(fail_obs, {"tool": "operate_mechanism", "entity_id": "DR-177", "setting": "open"})
    failed_key = next(iter(mem.failures))
    assert "status=blocked" in failed_key
    assert "room=R7" in failed_key
    assert "scope=vault_access" in failed_key

    assert clip_text("hello", 5) == "hello"
    assert clip_text("hello world", 8) == "hello..."


def test_default_policy_triggers_at_35_then_every_10_and_preserves_kv_cache_between_triggers():
    assert DEFAULT_POLICY.first_trigger_step == 35
    assert DEFAULT_POLICY.interval_steps == 10
    assert DEFAULT_POLICY.recent == 10

    e = FieldAuditEnv(EnvConfig(task_family="shift_change_hindsight", max_steps=60))
    try:
        obs, _ = e.reset(seed=42)
        ctx = InspectionContext(DEFAULT_POLICY)
        ctx.observe(obs, format_agent_obs(obs))
        trigger_steps: dict[int, int] = {}

        for step in range(1, 57):
            prev_history = [m.copy() for m in ctx.history]
            # Call scan_lidar both before and between compaction triggers to ensure no mid-window mutation.
            action = {"tool": "scan_lidar"} if step in (5, 20, 38, 42, 48) else {"tool": "wait", "seconds": 1}
            obs, *_ = e.step(action)
            messages = ctx.observe(obs, format_agent_obs(obs), action)

            if step < 35:
                # Lazy stub generation: archive stays empty until compaction actually triggers!
                assert len(ctx.archive) == 0

            if ctx.last_batch > 0:
                trigger_steps[step] = ctx.last_batch
            else:
                # Strictly append-only between triggers so the KV cache prefix never mutates.
                assert ctx.history[:-2] == prev_history, f"KV cache prefix mutated at non-trigger step {step}"

            joined = "\n".join(m["content"] for m in messages)
            assert joined.count("Memory\n") == 1
            assert joined.count("Status: battery=") == 1
            tail = messages[-1]["content"]
            mem_idx = tail.rfind("\nMemory\n")
            status_idx = tail.rfind("\nStatus: battery=")
            assert 0 <= mem_idx < status_idx
            assert "pose=" in tail[status_idx:]
            assert tail.endswith(f"decisions_left={obs.max_steps - step}")

        assert trigger_steps == {35: 25, 45: 10, 55: 10}
        assert len(ctx.archive) == 45
    finally:
        e.close()


def test_webui_compaction_exposure_sandbox_and_live_grid():
    from scripts.agent_sandbox import SandboxSession
    from scripts.live_grid import _extract_compaction_meta

    s = SandboxSession()
    try:
        data = s.reset(compact_step=3, compact_interval=2, compact_recent=1)
        assert data["context_stats"]["compaction_count"] == 0
        assert data["context_stats"]["next_compaction_step"] == 3
        for _ in range(3):
            data = s.step('{"tool":"wait","seconds":1}')
        cs = data["context_stats"]
        assert cs["compaction_count"] == 1
        assert cs["compacted_total"] == 2
        assert cs["last_compacted_turns"] == 2
        assert cs["next_compaction_step"] == 5
        assert len(cs["compaction_events"]) == 1
        assert cs["compaction_events"][0]["step"] == 3
        assert data["step_history"][-1]["compacted_turns"] == 2

        prompt_json = json.dumps({"messages": data["messages"]})
        meta = _extract_compaction_meta(
            {
                "compacted_turns": 2,
                "compacted_total": 2,
                "prompt_json": prompt_json,
            }
        )
        assert meta["compacted_turns"] == 2
        assert meta["compacted_total"] == 2
        assert meta["context_messages"] == len(data["messages"])
        assert meta["memory_block"].startswith("Memory\n")
        assert "[turn 1] wait(seconds=1) -> [OK]" in meta["compacted_preview"]
        assert "[turn 2] wait(seconds=1) -> [OK]" in meta["compacted_preview"]
    finally:
        s.env.close()
