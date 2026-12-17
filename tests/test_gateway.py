import pytest

from mini_gateway import LLMGateway, ProviderError, Target


def flaky(n, status=429):
    s = {"c": 0}

    def call(p):
        s["c"] += 1
        if s["c"] <= n:
            raise ProviderError("x", status)
        return "ok"

    return call, s


def test_retry_then_success_with_backoff():
    sleeps = []
    call, _ = flaky(2)
    gw = LLMGateway([Target("a", call)], sleep=sleeps.append, backoff_base=1)
    r = gw.complete("p")
    assert r.text == "ok" and r.attempts == 3 and sleeps == [1, 2]


def test_fallback_after_retries_exhausted():
    call, s = flaky(99)
    gw = LLMGateway([Target("a", call), Target("b", lambda p: "from b")], sleep=lambda x: None)
    r = gw.complete("p")
    assert r.target == "b" and s["c"] == 3


def test_non_retryable_skips_to_next_target():
    call, s = flaky(99, status=401)
    gw = LLMGateway([Target("a", call), Target("b", lambda p: "b")], sleep=lambda x: None)
    assert gw.complete("p").target == "b" and s["c"] == 1


def test_cache_hit_skips_provider():
    n = {"c": 0}
    gw = LLMGateway([Target("a", lambda p: n.__setitem__("c", n["c"] + 1) or "v")])
    gw.complete("same")
    assert gw.complete("same").cached and n["c"] == 1


def test_all_fail_raises_and_timeout_is_error():
    gw = LLMGateway([Target("a", lambda p: (_ for _ in ()).throw(ProviderError("down", 500)))], max_retries=0, sleep=lambda x: None)
    with pytest.raises(ProviderError):
        gw.complete("p")
    import time
    slow = LLMGateway([Target("s", lambda p: time.sleep(0.5) or "late")], timeout_s=0.05, max_retries=0)
    with pytest.raises(ProviderError):
        slow.complete("p")
