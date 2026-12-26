import json
from types import SimpleNamespace

import pytest

from fieldaudit.agents.backends.gemini import GeminiBackend
from fieldaudit.agents.llm_agent import LLMAgent


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("summary", ["", "Summary text. " * 40])
def test_gemini_summary_logging(monkeypatch, native, summary):
    genai = pytest.importorskip("google.genai")
    types = genai.types
    monkeypatch.setattr(genai, "Client", lambda **kwargs: None)
    backend = GeminiBackend("gemini-test", ["test"], use_native_tools=native)
    assert backend._build_config("test").thinking_config.include_thoughts
    action = {"tool": "wait", "seconds": 2}
    parts = [
        types.Part.from_function_call(name="wait", args={"seconds": 2})
        if native else types.Part(text=json.dumps(action))
    ]
    if summary:
        parts.insert(0, types.Part(thought=True, text=summary))
        parts.append(types.Part(thought=True, text="End"))
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )
    monkeypatch.setattr(backend, "complete", lambda *_: backend._parse_response(response, 1))
    agent = LLMAgent("gemini", backend=backend)
    monkeypatch.setattr(agent, "_format_obs", lambda _: "{}")
    command, turn = agent.act(SimpleNamespace(step=0))
    assert json.loads(command) == action
    assert agent.turn_record_dict(turn)["thought"] == (summary + "\nEnd" if summary else "")
    assert "Summary text" not in json.dumps(agent._history)
