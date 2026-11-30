"""Hard caps on live judge calls and estimated spend for one run."""

from __future__ import annotations


class BudgetGuard:
    """Checked before every live (uncached) judge call.

    Cost is only known after a call returns, so with concurrency > 1 a run can
    overshoot ``max_cost_usd`` by the calls already in flight.
    """

    def __init__(self, max_calls: int | None = None, max_cost_usd: float | None = None) -> None:
        if max_calls is not None and max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        if max_cost_usd is not None and max_cost_usd < 0:
            raise ValueError("max_cost_usd must be >= 0")
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self.calls = 0
        self.cost_usd = 0.0
        self.exhausted_reason: str | None = None

    @property
    def exhausted(self) -> bool:
        return self.exhausted_reason is not None

    def try_acquire(self) -> bool:
        """Reserve one call. Returns False once a limit is reached."""
        if self.max_calls is not None and self.calls >= self.max_calls:
            self.exhausted_reason = f"max judge calls ({self.max_calls}) reached"
            return False
        if self.max_cost_usd is not None and self.cost_usd >= self.max_cost_usd:
            self.exhausted_reason = f"max estimated cost (${self.max_cost_usd:g}) reached"
            return False
        self.calls += 1
        return True

    def record_cost(self, cost_usd: float | None) -> None:
        if cost_usd:
            self.cost_usd += cost_usd
