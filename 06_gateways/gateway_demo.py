"""Part A: simulated failures (no API key). Part B: real Gemini models.

Run:  python 06_gateways/gateway_demo.py           # Part A only
      python 06_gateways/gateway_demo.py --live    # + Part B
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from mini_gateway import LLMGateway, ProviderError, Target, gemini_target  # noqa: E402


def flaky_factory(fail_times: int, status: int = 429):
    state = {"calls": 0}

    def call(prompt: str) -> str:
        state["calls"] += 1
        if state["calls"] <= fail_times:
            raise ProviderError("rate limited", status)
        return f"answer to: {prompt}"

    return call


def part_a() -> None:
    print("=== Simulated: retry, fallback, cache ===")
    gw = LLMGateway(
        targets=[Target("primary", flaky_factory(fail_times=99)), Target("backup", lambda p: "backup says hi")],
        sleep=lambda s: print(f"   (sleeping {s}s before retry)"),
    )
    r = gw.complete("hello")
    print(f"1st call -> {r.text!r} via {r.target} after {r.attempts} attempts")
    r = gw.complete("hello")
    print(f"2nd call -> cached={r.cached} (instant, free)")

    gw2 = LLMGateway(targets=[Target("only", flaky_factory(fail_times=2))], sleep=lambda s: None)
    r = gw2.complete("retry me")
    print(f"Retry demo -> succeeded on attempt {r.attempts}")


def part_b() -> None:
    print("\n=== Live: Gemini fallback chain ===")
    gw = LLMGateway(targets=[gemini_target("gemini-3.8-flash"), gemini_target("gemini-3.6-flash")])
    r = gw.complete("Say hello in one short sentence.")
    print(f"{r.text!r} via {r.target} in {r.latency_ms:.0f} ms")


if __name__ == "__main__":
    part_a()
    if "--live" in sys.argv:
        part_b()
