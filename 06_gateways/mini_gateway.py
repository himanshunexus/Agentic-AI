"""A tiny LLM gateway in ~120 lines, so you understand what Portkey/LiteLLM do.

   your app -> [ cache? ] -> [ pick target ] -> [ timeout + retry ] -> provider
                                   ^                    |
                                   +---- fallback <-----+  (on repeated failure)
"""
from __future__ import annotations

import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Callable

RETRYABLE = {408, 429, 500, 502, 503, 504}


class ProviderError(Exception):
    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Target:
    name: str
    call: Callable[[str], str]
    weight: float = 1.0


@dataclass
class GatewayResponse:
    text: str
    target: str
    attempts: int
    latency_ms: float
    cached: bool = False


@dataclass
class LLMGateway:
    targets: list[Target]
    mode: str = "fallback"          # "fallback" or "loadbalance"
    max_retries: int = 2            # retries per target (so 3 tries total)
    backoff_base: float = 0.5       # seconds; doubles each retry
    timeout_s: float = 30.0
    use_cache: bool = True
    sleep: Callable[[float], None] = time.sleep
    cache: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)

    def _order(self) -> list[Target]:
        if self.mode == "loadbalance":
            first = random.choices(self.targets, weights=[t.weight for t in self.targets])[0]
            return [first] + [t for t in self.targets if t is not first]
        return list(self.targets)

    def _call_with_timeout(self, target: Target, prompt: str) -> str:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(target.call, prompt)
            try:
                return future.result(timeout=self.timeout_s)
            except FutureTimeout:
                raise ProviderError(f"{target.name} timed out", 408) from None

    def complete(self, prompt: str) -> GatewayResponse:
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if self.use_cache and key in self.cache:
            hit = self.cache[key]
            self.logs.append({"target": hit.target, "cached": True})
            return GatewayResponse(hit.text, hit.target, 0, 0.0, cached=True)

        start = time.perf_counter()
        attempts = 0
        last_error: Exception | None = None
        for target in self._order():
            for retry in range(self.max_retries + 1):
                attempts += 1
                try:
                    text = self._call_with_timeout(target, prompt)
                except ProviderError as err:
                    last_error = err
                    self.logs.append({"target": target.name, "error": str(err), "status": err.status_code})
                    if err.status_code not in RETRYABLE:
                        break                        # e.g. 400/401: retrying will not help -> next target
                    if retry < self.max_retries:
                        self.sleep(self.backoff_base * (2 ** retry))
                    continue
                latency = (time.perf_counter() - start) * 1000
                response = GatewayResponse(text, target.name, attempts, latency)
                self.logs.append({"target": target.name, "ok": True, "attempts": attempts})
                if self.use_cache:
                    self.cache[key] = response
                return response
        raise ProviderError(f"All targets failed. Last error: {last_error}", 503)


def gemini_target(model: str, weight: float = 1.0) -> Target:
    """A real Gemini-backed target (needs GEMINI_API_KEY)."""
    from common.gemini import ask

    def call(prompt: str) -> str:
        try:
            return ask(prompt, model=model)
        except Exception as exc:  # map SDK errors to gateway errors
            status = getattr(exc, "code", None) or getattr(exc, "status_code", None) or 500
            raise ProviderError(str(exc), int(status) if str(status).isdigit() else 500) from exc

    return Target(name=model, call=call, weight=weight)
