from __future__ import annotations

import time
import uuid

from .llm import LLMClient
from .schema import StepActor, StepLogEntry, TicketRecord, TicketStatus
from .state import StateStore, utc_now_iso
from .tools import ShopTools


class PR8AgentRunner:
    """Адаптер агента з ПР8 для обробки того самого набору звернень."""

    def __init__(self, store: StateStore, tools: ShopTools, llm: LLMClient) -> None:
        self.store = store
        self.tools = tools
        self.llm = llm

    def run(self, customer_id: str, message: str) -> TicketRecord:
        t0 = time.perf_counter()
        record = TicketRecord(
            ticket_id=f"agt_{uuid.uuid4().hex[:10]}",
            customer_id=customer_id,
            message=message,
            mode="agent",
            status=TicketStatus.RUNNING,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
        )
        parsed, tokens = self.llm.parse_request(message)
        record.parsed = parsed
        record.usage.tokens_used += tokens
        record.steps.append(
            StepLogEntry(
                step_name="agent_think_and_act",
                actor=StepActor.MODEL,
                input_summary={"message": message},
                output_summary=parsed.model_dump(),
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                tokens_delta=tokens,
            )
        )

        if parsed.order_id:
            snap = self.tools.get_order_safe(customer_id, parsed.order_id)
            record.order_snapshot = snap
            record.steps.append(
                StepLogEntry(
                    step_name="agent_tool_call",
                    actor=StepActor.TOOL,
                    input_summary={"order_id": parsed.order_id},
                    output_summary={"status": snap.get("status")},
                    status="ok",
                    duration_ms=5.0,
                )
            )

        draft, r_tokens = self.llm.draft_reply(
            message=message,
            intent=parsed.intent,
            order_snapshot=record.order_snapshot,
            mutation_result=None,
            operator_comment=None,
            status_label="agent_resolved",
        )
        record.usage.tokens_used += r_tokens
        record.client_reply = draft.reply_text
        record.status = TicketStatus.RESOLVED
        record.usage.steps_used = len(record.steps)
        record.usage.auto_seconds_used = round(time.perf_counter() - t0, 3)
        self.store.save_ticket(record)
        return record