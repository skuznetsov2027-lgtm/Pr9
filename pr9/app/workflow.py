from __future__ import annotations

import time
import uuid
from typing import Any

from .llm import LLMClient
from .schema import (
    IntentType,
    LimitsConfig,
    ProposedAction,
    StepActor,
    StepLogEntry,
    TicketRecord,
    TicketStatus,
)
from .state import StateStore, utc_now_iso
from .tools import ShopTools, call_step_tool


class WorkflowRunner:
    """Послідовність кроків задає код; модель виконує лише дозволені кроки."""

    def __init__(self, store: StateStore, tools: ShopTools, llm: LLMClient) -> None:
        self.store = store
        self.tools = tools
        self.llm = llm

    def start_ticket(
        self,
        customer_id: str,
        message: str,
        limits: LimitsConfig | None = None,
    ) -> TicketRecord:
        record = TicketRecord(
            ticket_id=f"tkt_{uuid.uuid4().hex[:10]}",
            customer_id=customer_id,
            message=message,
            mode="workflow",
            status=TicketStatus.RUNNING,
            limits=limits or LimitsConfig(),
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
        )
        self.store.save_ticket(record)
        return self._run_auto_phase(record)

    def submit_clarification(self, ticket_id: str, clarification_text: str) -> TicketRecord:
        record = self._require_ticket(ticket_id)
        record.message = f"{record.message}\nУточнення клієнта: {clarification_text}"
        record.clarification_question = None
        record.status = TicketStatus.RUNNING
        self._append_step(
            record,
            step_name="clarification_received",
            actor=StepActor.HUMAN,
            input_summary={"clarification": clarification_text},
            output_summary={"status": "resumed"},
            status="ok",
            duration_ms=0.0,
        )
        self.store.save_ticket(record)
        return self._run_auto_phase(record)

    def operator_decide(
        self,
        ticket_id: str,
        approve: bool,
        comment: str | None = None,
    ) -> TicketRecord:
        record = self._require_ticket(ticket_id)
        if record.status != TicketStatus.WAITING_OPERATOR or not record.proposed_action:
            raise ValueError("Звернення не очікує підтвердження оператора")

        t0 = time.perf_counter()
        record.operator_comment = comment

        if not approve:
            self._append_step(
                record,
                step_name="operator_review",
                actor=StepActor.HUMAN,
                input_summary={"action": record.proposed_action.model_dump()},
                output_summary={"approved": False, "comment": comment},
                status="ok",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
            record.status = TicketStatus.REJECTED
            self._finalize_reply(record)
            self.store.save_ticket(record)
            return record

        self._append_step(
            record,
            step_name="operator_review",
            actor=StepActor.HUMAN,
            input_summary={"action": record.proposed_action.model_dump()},
            output_summary={"approved": True, "comment": comment},
            status="ok",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

        # Виконання мутації рівно один раз (ідемпотентний ключ у SQLite)
        action = record.proposed_action
        t_mut = time.perf_counter()
        existing = self.store.get_mutation_result(action.idempotency_key)
        if existing is not None:
            record.mutation_applied = True
            record.mutation_result = existing
            self._append_step(
                record,
                step_name="execute_mutation",
                actor=StepActor.CODE,
                input_summary={"idempotency_key": action.idempotency_key},
                output_summary={"deduplicated": True, "result": existing},
                status="skipped",
                duration_ms=(time.perf_counter() - t_mut) * 1000,
            )
        else:
            tool_name = "cancel_order" if action.action_type == "cancel_order" else "create_return"
            result = call_step_tool(
                self.tools,
                step_name="execute_mutation",
                tool_name=tool_name,
                kwargs={
                    "customer_id": action.customer_id,
                    "order_id": action.order_id,
                    "reason": action.reason,
                },
            )
            newly_applied, persisted = self.store.record_mutation_once(
                action.idempotency_key, record.ticket_id, result
            )
            record.mutation_applied = True
            record.mutation_result = persisted
            self._append_step(
                record,
                step_name="execute_mutation",
                actor=StepActor.TOOL,
                input_summary={"tool": tool_name, "order_id": action.order_id},
                output_summary={"newly_applied": newly_applied, "result": persisted},
                status="ok",
                duration_ms=(time.perf_counter() - t_mut) * 1000,
            )

        # Оновлюємо знімок замовлення після зміни
        snap = call_step_tool(
            self.tools,
            step_name="fetch_order",
            tool_name="get_order_safe",
            kwargs={"customer_id": record.customer_id, "order_id": action.order_id},
        )
        record.order_snapshot = snap
        record.status = TicketStatus.RESOLVED
        self._finalize_reply(record)
        self.store.save_ticket(record)
        return record

    def _run_auto_phase(self, record: TicketRecord) -> TicketRecord:
        phase_start = time.perf_counter()
        record.status = TicketStatus.RUNNING

        # 1. Парсинг моделлю + валідація кодом
        t0 = time.perf_counter()
        if not self._check_limits(record, phase_start):
            self.store.save_ticket(record)
            return record

        parsed, tokens = self.llm.parse_request(record.message)
        record.usage.tokens_used += tokens
        self._append_step(
            record,
            step_name="parse",
            actor=StepActor.MODEL,
            input_summary={"message_len": len(record.message)},
            output_summary=parsed.model_dump(),
            status="ok",
            duration_ms=(time.perf_counter() - t0) * 1000,
            tokens_delta=tokens,
        )
        record.parsed = parsed

        # Перевірка результату кодом
        if parsed.intent == IntentType.OTHER or parsed.confidence < 0.6:
            record.status = TicketStatus.NEEDS_CLARIFICATION
            record.clarification_question = (
                "Уточніть, будь ласка, номер замовлення та що саме потрібно зробити "
                "(перевірити статус, скасувати або оформити повернення)."
            )
            self._finalize_reply(record)
            self.store.save_ticket(record)
            return record

        if not parsed.order_id:
            record.status = TicketStatus.NEEDS_CLARIFICATION
            record.clarification_question = "Вкажіть, будь ласка, номер замовлення."
            self._finalize_reply(record)
            self.store.save_ticket(record)
            return record

        # 2. Отримання даних магазину інструментом (перевірка власника й відбір полів у ПР8)
        t1 = time.perf_counter()
        if not self._check_limits(record, phase_start):
            self.store.save_ticket(record)
            return record

        try:
            order_snap = call_step_tool(
                self.tools,
                step_name="fetch_order",
                tool_name="get_order_safe",
                kwargs={"customer_id": record.customer_id, "order_id": parsed.order_id},
            )
        except Exception as exc:
            self._append_step(
                record,
                step_name="fetch_order",
                actor=StepActor.TOOL,
                input_summary={"order_id": parsed.order_id},
                output_summary={"error": str(exc)},
                status="error",
                duration_ms=(time.perf_counter() - t1) * 1000,
            )
            record.status = TicketStatus.NEEDS_CLARIFICATION
            record.clarification_question = (
                "Не вдалося знайти замовлення у вашому кабінеті. Перевірте номер замовлення."
            )
            self._finalize_reply(record)
            self.store.save_ticket(record)
            return record

        record.order_snapshot = order_snap
        self._append_step(
            record,
            step_name="fetch_order",
            actor=StepActor.TOOL,
            input_summary={"order_id": parsed.order_id},
            output_summary={"status": order_snap.get("status"), "order_id": order_snap.get("order_id")},
            status="ok",
            duration_ms=(time.perf_counter() - t1) * 1000,
        )

        # 3. Гілкування коду
        if parsed.intent == IntentType.ORDER_STATUS:
            record.status = TicketStatus.RESOLVED
            self._finalize_reply(record)
            self.store.save_ticket(record)
            return record

        action_type = (
            "cancel_order" if parsed.intent == IntentType.CANCEL_ORDER else "create_return"
        )
        record.proposed_action = ProposedAction(
            action_type=action_type,
            order_id=parsed.order_id,
            customer_id=record.customer_id,
            reason=parsed.reason or "Запит клієнта",
            idempotency_key=f"{record.ticket_id}:{action_type}:{parsed.order_id}",
        )
        record.status = TicketStatus.WAITING_OPERATOR
        self._append_step(
            record,
            step_name="prepare_action",
            actor=StepActor.CODE,
            input_summary={"intent": parsed.intent.value},
            output_summary={"proposed_action": record.proposed_action.model_dump(), "awaiting": "operator"},
            status="waiting",
            duration_ms=0.1,
        )
        record.usage.auto_seconds_used += time.perf_counter() - phase_start
        self.store.save_ticket(record)
        return record

    def _finalize_reply(self, record: TicketRecord) -> None:
        t0 = time.perf_counter()
        draft, tokens = self.llm.draft_reply(
            message=record.message,
            intent=record.parsed.intent if record.parsed else IntentType.OTHER,
            order_snapshot=record.order_snapshot,
            mutation_result=record.mutation_result,
            operator_comment=record.operator_comment,
            status_label=record.status.value,
        )
        record.usage.tokens_used += tokens

        # Анти-галюцинаційна перевірка кодом перед завершенням
        snap = record.order_snapshot or {}
        expected_id = snap.get("order_id")
        expected_status = snap.get("status")
        valid = True
        if expected_id and expected_id not in draft.reply_text:
            valid = False
        if expected_status and expected_status not in draft.reply_text:
            valid = False

        if not valid:
            record.client_reply = (
                f"Звернення #{record.ticket_id} має статус '{record.status.value}'. "
                + (f"Замовлення {expected_id}, статус: {expected_status}." if expected_id else "")
            )
            check_status: str = "error"
        else:
            record.client_reply = draft.reply_text
            check_status = "ok"

        self._append_step(
            record,
            step_name="draft_reply_and_verify",
            actor=StepActor.CODE if check_status == "error" else StepActor.MODEL,
            input_summary={"expected_order_id": expected_id, "expected_status": expected_status},
            output_summary={"verified": valid, "reply_len": len(record.client_reply or "")},
            status=check_status,  # type: ignore[arg-type]
            duration_ms=(time.perf_counter() - t0) * 1000,
            tokens_delta=tokens,
        )

    def _check_limits(self, record: TicketRecord, phase_start: float) -> bool:
        elapsed = record.usage.auto_seconds_used + (time.perf_counter() - phase_start)
        if record.usage.steps_used >= record.limits.max_steps:
            record.status = TicketStatus.FAILED_LIMITS
            return False
        if elapsed > record.limits.max_auto_seconds:
            record.usage.auto_seconds_used = elapsed
            record.status = TicketStatus.FAILED_LIMITS
            return False
        if record.usage.tokens_used >= record.limits.max_tokens:
            record.status = TicketStatus.FAILED_LIMITS
            return False
        return True

    @staticmethod
    def _append_step(
        record: TicketRecord,
        *,
        step_name: str,
        actor: StepActor,
        input_summary: dict[str, Any],
        output_summary: dict[str, Any],
        status: str,
        duration_ms: float,
        tokens_delta: int = 0,
    ) -> None:
        record.usage.steps_used += 1
        record.steps.append(
            StepLogEntry(
                step_name=step_name,
                actor=actor,
                input_summary=input_summary,
                output_summary=output_summary,
                status=status,  # type: ignore[arg-type]
                duration_ms=round(duration_ms, 2),
                tokens_delta=tokens_delta,
            )
        )

    def _require_ticket(self, ticket_id: str) -> TicketRecord:
        record = self.store.get_ticket(ticket_id)
        if not record:
            raise KeyError(f"Звернення {ticket_id} не знайдено")
        return record