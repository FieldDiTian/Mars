"""
Lightweight behaviour-tree primitives for composing robot skills.

NodeResult carries (status, detail) so every failure has a trace.

Sequence  — all children succeed (short-circuits on first FAILURE).
Fallback  — first child succeeds (short-circuits on first SUCCESS).
Retry     — re-ticks child up to max_attempts on FAILURE.
Action    — leaf node wrapping a zero-arg callable → NodeResult.

No external dependencies.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Callable


class NodeStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"


class NodeResult:
    __slots__ = ("status", "detail")

    def __init__(self, status: NodeStatus, detail: str = ""):
        self.status = status
        self.detail = detail

    @property
    def succeeded(self) -> bool:
        return self.status == NodeStatus.SUCCESS

    @classmethod
    def ok(cls, detail: str = "") -> "NodeResult":
        return cls(NodeStatus.SUCCESS, detail)

    @classmethod
    def fail(cls, detail: str = "") -> "NodeResult":
        return cls(NodeStatus.FAILURE, detail)

    def __repr__(self) -> str:
        return f"NodeResult({self.status.value}, {self.detail!r})"


class BTNode:
    def tick(self) -> NodeResult:
        raise NotImplementedError


class Sequence(BTNode):
    """All children must succeed (AND-node). Short-circuits on first FAILURE."""

    def __init__(self, children: list[BTNode], name: str = "sequence"):
        self._children = children
        self._name = name

    def tick(self) -> NodeResult:
        details: list[str] = []
        for child in self._children:
            r = child.tick()
            if r.detail:
                details.append(r.detail)
            if not r.succeeded:
                return NodeResult.fail(f"{self._name} failed: {' → '.join(details)}")
        return NodeResult.ok(f"{self._name}: {' → '.join(details)}")


class Fallback(BTNode):
    """First child to succeed wins (OR-node). Short-circuits on first SUCCESS."""

    def __init__(self, children: list[BTNode], name: str = "fallback"):
        self._children = children
        self._name = name

    def tick(self) -> NodeResult:
        details: list[str] = []
        for child in self._children:
            r = child.tick()
            if r.detail:
                details.append(r.detail)
            if r.succeeded:
                return NodeResult.ok(f"{self._name}: {' | '.join(details)}")
        return NodeResult.fail(f"{self._name} all failed: {' | '.join(details)}")


class Retry(BTNode):
    """Re-ticks child up to max_attempts times on FAILURE."""

    def __init__(self, child: BTNode, max_attempts: int = 3, delay_s: float = 0.0):
        self._child = child
        self._max = max(1, max_attempts)
        self._delay = delay_s

    def tick(self) -> NodeResult:
        last: NodeResult = NodeResult.fail("no attempts made")
        for i in range(self._max):
            last = self._child.tick()
            if last.succeeded:
                return last
            if self._delay > 0 and i < self._max - 1:
                time.sleep(self._delay)
        return NodeResult.fail(f"failed after {self._max} attempts: {last.detail}")


class Action(BTNode):
    """Leaf node. fn must be a zero-argument callable returning NodeResult."""

    def __init__(self, fn: Callable[[], NodeResult], name: str = "action"):
        self._fn = fn
        self._name = name

    def tick(self) -> NodeResult:
        try:
            return self._fn()
        except Exception as exc:
            return NodeResult.fail(f"{self._name} raised: {exc}")
