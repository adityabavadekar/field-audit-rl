"""Run opening actions per prompt. Run from repo root with python -m scripts.prompt_ab."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from fieldaudit import EnvConfig, FieldAuditEnv
from fieldaudit.agents import llm_agent as llm

OUTPUT = Path("logs/prompt_ab")
MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openrouter": "prime-intellect/intellect-4:free",
    "groq": "openai/gpt-oss-20b",
}


def make_agent(provider, model):
    if provider == "groq":
        keys = llm.load_local_api_keys(("GROQ_API_KEY",))
        if not keys:
            raise RuntimeError("Missing GROQ_API_KEY")
        backend = llm.OpenRouterBackend(
            model, keys, base_url="https://api.groq.com/openai/v1",
            temperature=0, enable_free_fallback=False,
        )
        return llm.LLMAgent(backend=backend)
    return llm.LLMAgent(provider=provider, model=model, temperature=0, enable_free_fallback=False)


def run(provider, arm, *, production=False, steps=3):
    model = MODELS[provider]
    prompt = (llm.SYSTEM_PROMPT if production and arm == "B"
              else Path(__file__).with_name(f"prompt_{arm}.txt").read_text().strip())
    agent = make_agent(provider, model)
    backend = agent._backend
    # Preserve the original A condition for historical comparisons only.
    if arm == "A":
        backend._tool_ref += (
            '\nRespond with ONLY a single valid JSON object matching one tool schema '
            '(no markdown fences), for example:\n{"tool": "scan_lidar"}'
        )
    env = FieldAuditEnv(config=EnvConfig.for_tier(2, max_steps=55))
    try:
        obs, _ = env.reset(seed=42)
        result = dict(provider=provider, model=model, arm=arm, seed=42, tier=2, max_steps=55,
                      temperature=0, task=env.world.task_family, prompt=prompt, steps=[],
                      tool_ref=backend._tool_ref if provider == "gemini" else None)
        # Single-process sequential evaluation. Restore the production prompt after each arm.
        with patch.object(llm, "SYSTEM_PROMPT", prompt):
            for _ in range(steps):
                action, telemetry = agent.act(obs)
                obs, reward, done, truncated, _ = env.step(action)
                step = dict(action=json.loads(action), ok=obs.last_tool_ok, room=obs.pose.room_id,
                            battery=obs.battery, reward=reward, latency_ms=telemetry.latency_ms,
                            model=telemetry.model, error=obs.last_tool_result.get("error"),
                            findings=len(obs.logged_findings), queries_left=obs.doc_queries_remaining)
                result["steps"].append(step)
                print(provider, arm, step, flush=True)
                if done or truncated:
                    break
        (OUTPUT / f"{provider}_{arm}.json").write_text(json.dumps(result, indent=2))
    finally:
        agent.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=MODELS, action="append")
    parser.add_argument("--rerun", action="store_true", help="Replace existing results")
    parser.add_argument("--production", action="store_true", help="Compare historical A with the current system prompt")
    parser.add_argument("--steps", type=int, default=3, help="Opening actions per arm (1-55)")
    args = parser.parse_args()
    if not 1 <= args.steps <= 55:
        parser.error("--steps must be between 1 and 55")
    if args.production:
        OUTPUT = OUTPUT / "production"
    if args.steps != 3:
        OUTPUT = OUTPUT / f"{args.steps}_steps"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    failed = False
    for provider in args.provider or MODELS:
        for arm in "AB":
            if (OUTPUT / f"{provider}_{arm}.json").exists() and not args.rerun:
                continue
            try:
                run(provider, arm, production=args.production, steps=args.steps)
            except Exception as exc:
                failed = True
                print(provider, arm, type(exc).__name__, getattr(exc, "status_code", ""), str(exc) if isinstance(exc, RuntimeError) and str(exc).startswith("Missing ") else "")
                break
    raise SystemExit(int(failed))
