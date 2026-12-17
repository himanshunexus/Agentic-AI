# 06 · LLM Gateways

> **Goal:** stop your app from breaking when a model provider rate-limits you, times out, or goes down — and control cost — by putting **one smart layer** between your app and the models.

## 1. Big picture

```mermaid
flowchart LR
    APP["🧑‍💻 Your app"] --> GW
    subgraph GW["🚪 LLM Gateway"]
        direction TB
        C{"Cache hit?"} -->|"no"| P["Pick target<br/>(fallback order or weighted)"]
        P --> T["Call with timeout"]
        T -->|"429 / 5xx / timeout"| RT["Wait (backoff) + retry"]
        RT -->|"retries used up"| FB["Next target"]
        FB --> T
    end
    C -->|"yes"| APP
    T -->|"success"| APP
    GW --> M1["gemini-3.8-flash"]
    GW --> M2["gemini-3.6-flash"]
    GW --> M3["other providers…"]
```

```
 app ──► [ cache? ]──hit──► answer (free, instant)
            │ miss
            ▼
        [ target 1 ] ──429/5xx/timeout──► wait 0.5s, retry ─► wait 1s, retry ─► give up
            │                                                                     │
          success                                                                 ▼
            ▼                                                              [ target 2 ] …
         answer + log
```

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **Gateway** | A layer that all LLM calls pass through, adding reliability, control and visibility. |
| **Retry** | Try again after a transient failure. |
| **Exponential backoff** | Wait longer after each failure (0.5s, 1s, 2s…) so you don't hammer a struggling service. |
| **Retryable error** | Temporary: `408` timeout, `429` rate limit, `500/502/503/504`. **Not** retryable: `400`, `401`, `403` — retrying can't fix a bad request or key. |
| **Timeout** | Give up on a call that takes too long. |
| **Fallback** | If target A keeps failing, switch to target B (another model or provider). |
| **Load balancing** | Spread requests across targets by weight (e.g. 70/30). |
| **Cache** | Reuse a stored answer for an identical request → faster and free. |
| **Semantic cache** | Cache by *meaning* (embeddings) instead of exact text. |
| **Observability** | Logs/metrics: which model answered, latency, tokens, cost, errors. |
| **Virtual key / secret vault** | The gateway holds provider keys; your app only holds one gateway key. |

## 3. Code breakdown

### `mini_gateway.py` — build it to understand it

```python
RETRYABLE = {408, 429, 500, 502, 503, 504}

class ProviderError(Exception):
    def __init__(self, message, status_code=500): ...
```
Providers fail in different ways. We convert every failure into **one** exception type carrying an HTTP-style `status_code`, so the gateway can decide what to do.

```python
@dataclass
class Target:
    name: str
    call: Callable[[str], str]     # any function: prompt -> text
    weight: float = 1.0
```
A target is just *a name and a function*. That's why the same gateway works for Gemini, a fake test model or another provider.

**The core loop (`complete`)**

```python
for target in self._order():                       # fallback order or weighted pick first
    for retry in range(self.max_retries + 1):
        try:
            text = self._call_with_timeout(target, prompt)
        except ProviderError as err:
            if err.status_code not in RETRYABLE:
                break                              # bad key/request: skip to NEXT target now
            if retry < self.max_retries:
                self.sleep(self.backoff_base * (2 ** retry))   # 0.5, 1.0, 2.0 …
            continue
        ...return response
raise ProviderError("All targets failed...", 503)
```
Read it as: *for each target → try up to 3 times with growing waits → if still failing, move on → if nothing works, raise.*

**Timeout**: the call runs in a worker thread and `future.result(timeout=...)` stops *waiting* after `timeout_s`.

**Cache**: `sha256(prompt)` is the key. A hit returns instantly with `cached=True` and never touches a provider. (Exact-match only; fine for FAQs and repeated evals, wrong for personalised answers.)

**`sleep` is a parameter** so tests run instantly and demos can print "sleeping…". This pattern — injecting time/network — is how you test retry logic.

**`gemini_target(model)`** wraps `common.gemini.ask` and maps SDK exceptions into `ProviderError`.

### `gateway_demo.py`
Part A (no key) simulates a primary that always returns 429 and a healthy backup: you see retries, fallback, and the cache hit. Part B (`--live`) chains two real Gemini models.

### `portkey_demo.py` — the hosted version
**Portkey** is a managed gateway that gives you the same features as configuration instead of code:

```python
CONFIG = {"retry": {"attempts": 3}, "cache": {"mode": "simple"}}
client = Portkey(api_key=os.environ["PORTKEY_API_KEY"], config=CONFIG)
client.chat.completions.create(model=f"@{slug}/gemini-3.6-flash", messages=[...])
```
* `model="@provider-slug/model"` — the slug is the name of the provider you created in Portkey's dashboard (with your Gemini key stored there).
* You also get a dashboard with logs, latency, cost, plus guardrails, budgets and virtual keys.
* Alternatives: **LiteLLM** (open source proxy), Cloudflare AI Gateway, Kong/Envoy AI gateways, OpenRouter.

> Portkey's config schema evolves — confirm `retry`, `cache` and fallback/loadbalance options in their docs before relying on them.

## 4. Run it

```bash
python 06_gateways/gateway_demo.py          # offline simulation
python 06_gateways/gateway_demo.py --live   # real Gemini fallback chain
python 06_gateways/portkey_demo.py          # needs Portkey account (optional)
```

Expected offline output:

```
1st call -> 'backup says hi' via backup after 4 attempts
2nd call -> cached=True (instant, free)
Retry demo -> succeeded on attempt 3
```
(Why 4 attempts? primary failed 3 times — 1 try + 2 retries — then backup succeeded on the 4th.)

## 5. Production notes

* **Never retry non-idempotent actions blindly** (e.g. an LLM call that triggers a payment). LLM *completions* are safe to retry.
* Add **jitter** (a little randomness) to backoff so many clients don't retry in lockstep.
* Put a **budget/rate limit** per user to prevent a bug from burning money.
* Log prompts carefully — they may contain personal data (see module 05).
* Fallback to a model with similar *capability*; a much weaker model may change behaviour.

## 6. Common mistakes

| Symptom | Fix |
|---------|-----|
| Retrying on `401` forever | Only retry transient codes. |
| No timeout | One hung request blocks your whole app. |
| Caching personalised answers | Cache only requests that don't depend on user identity. |
| Fallback model returns different format | Test every target with the same prompts/evals (module 07). |
| Retry storm during an outage | Backoff + jitter + circuit breaker. |

## 7. Interview questions

**Q1. What problems does an LLM gateway solve?**
Reliability (retries, fallbacks, timeouts), cost (caching, budgets, routing), security (central key management, guardrails) and observability (logs, latency, spend) — without changing every service.

**Q2. Which errors should you retry?**
Transient ones: 408, 429, 5xx, network timeouts. Not 4xx client errors like 400/401/403.

**Q3. What is exponential backoff and why add jitter?**
Increasing waits between retries; jitter randomises them so clients don't synchronise and re-overload the service.

**Q4. Fallback vs load balancing?**
Fallback: ordered backups used on failure. Load balancing: distribute traffic by weight even when all are healthy (cost/latency/rate-limit spreading).

**Q5. Exact vs semantic caching?**
Exact: same text → same answer, safe and simple. Semantic: similar meaning → reuse, higher hit rate but risk of wrong reuse; set a strict similarity threshold.

**Q6. How do you test retry logic?**
Inject a fake provider that fails N times and a fake `sleep`; assert attempts and delays.

**Q7. What is a circuit breaker?**
Stop calling a target that is failing consistently for a cooldown period, then probe again, to avoid wasted latency.

## 8. Further reading
* Portkey docs: <https://portkey.ai/docs>
* LiteLLM: <https://docs.litellm.ai>
