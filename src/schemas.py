"""The agent's output format. Pydantic validates it, so a briefing that breaks the rules can't be produced."""
from typing import Literal

from pydantic import BaseModel, Field


class Bullet(BaseModel):
    text: str
    citations: list[str] = Field(min_length=1)          # every bullet cites at least one article id
    label: Literal["supported", "needs_editor"]         # unsupported bullets are never in the final list
    confidence: float | None
    evidence: list[str]
    rewritten: bool = False


class DroppedBullet(BaseModel):                          # removed bullets are listed, not hidden
    text: str
    citations: list[str]
    reason: str


class ToolCall(BaseModel):
    tool: str
    args: dict
    latency_s: float


class Trace(BaseModel):                                  # tool calls, tokens, cost, latency
    tool_calls: list[ToolCall]
    llm_calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_s: float
    model: str


class Briefing(BaseModel):
    request: str
    status: Literal["ok", "partial", "not_covered", "budget_exceeded"]
    coverage_note: str
    bullets: list[Bullet] = Field(max_length=5)          # 3 to 5 bullets; 0 when not covered
    dropped: list[DroppedBullet]
    trace: Trace