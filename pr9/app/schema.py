from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class IntentType(str, Enum):
    RETURN_ITEM = "return_item"
    CANCEL_ORDER = "cancel_order"
    ORDER_STATUS = "order_status"
    OTHER = "other"


class TicketStatus(str, Enum):
    NEW = "new"
    RUNNING = "running"
    NEEDS_CLARIFICATION = "needs_clarification"
    WAITING_OPERATOR = "waiting_operator"
    RESOLVED = "resolved"
    REJECTED = "rejected"
    FAILED_LIMITS = "failed_limits"


class StepActor(str, Enum):
    MODEL = "model"
    TOOL = "tool"
    CODE = "code"
    HUMAN = "human"


class ParsedRequest(BaseModel):
    intent: IntentType
    order_id: str | None = Field(default=None, description="ID замовлення, якщо вказано")
    reason: str | None = Field(default=None, description="Причина повернення/скасування")
    confidence: float = Field(ge=0.0, le=1.0)
    missing_fields: list[str] = Field(default_factory=list)


class ProposedAction(BaseModel):
    action_type: Literal["cancel_order", "create_return"]
    order_id: str
    customer_id: str
    reason: str
    idempotency_key: str


class LimitsConfig(BaseModel):
    max_steps: int = 12
    max_auto_seconds: float = 20.0
    max_tokens: int = 6000


class LimitsUsage(BaseModel):
    steps_used: int = 0
    auto_seconds_used: float = 0.0
    tokens_used: int = 0


class StepLogEntry(BaseModel):
    step_name: str
    actor: StepActor
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    status: Literal["ok", "error", "skipped", "waiting"]
    duration_ms: float
    tokens_delta: int = 0


class ClientReplyDraft(BaseModel):
    reply_text: str
    referenced_order_id: str | None = None
    referenced_status: str | None = None


class TicketRecord(BaseModel):
    ticket_id: str
    customer_id: str
    message: str
    mode: Literal["workflow", "agent"] = "workflow"
    status: TicketStatus = TicketStatus.NEW
    parsed: ParsedRequest | None = None
    order_snapshot: dict[str, Any] | None = None
    proposed_action: ProposedAction | None = None
    operator_comment: str | None = None
    mutation_applied: bool = False
    mutation_result: dict[str, Any] | None = None
    client_reply: str | None = None
    clarification_question: str | None = None
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    usage: LimitsUsage = Field(default_factory=LimitsUsage)
    steps: list[StepLogEntry] = Field(default_factory=list)
    created_at: str
    updated_at: str