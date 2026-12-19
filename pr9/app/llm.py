from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from .schema import ClientReplyDraft, IntentType, ParsedRequest


@dataclass
class LLMResult:
    data: dict[str, Any]
    tokens_used: int


class LLMClient:
    """Модуль моделі. Не знає про сервіс магазину та стани workflow."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("PR9_MODEL", "gemini-2.5-flash")
        self.api_key = os.getenv("GEMINI_API_KEY", "")

    def parse_request(self, message: str) -> tuple[ParsedRequest, int]:
        # Замініть на виклик вашого SDK з response_schema=ParsedRequest
        if not self.api_key:
            parsed, tokens = self._heuristic_parse(message)
            return parsed, tokens
        raise NotImplementedError("Підключіть ваш SDK виклик зі structured output")

    def draft_reply(
        self,
        *,
        message: str,
        intent: IntentType,
        order_snapshot: dict[str, Any] | None,
        mutation_result: dict[str, Any] | None,
        operator_comment: str | None,
        status_label: str,
    ) -> tuple[ClientReplyDraft, int]:
        order_id = (order_snapshot or {}).get("order_id")
        order_status = (order_snapshot or {}).get("status")
        if not self.api_key:
            parts = [f"Статус звернення: {status_label}."]
            if order_id:
                parts.append(f"Замовлення #{order_id} (поточний статус: {order_status}).")
            if mutation_result:
                parts.append(f"Результат операції: {json.dumps(mutation_result, ensure_ascii=False)}.")
            if operator_comment:
                parts.append(f"Коментар оператора: {operator_comment}.")
            draft = ClientReplyDraft(
                reply_text=" ".join(parts),
                referenced_order_id=order_id,
                referenced_status=order_status,
            )
            return draft, 120
        raise NotImplementedError("Підключіть ваш SDK виклик для генерації відповіді")

    @staticmethod
    def _heuristic_parse(message: str) -> tuple[ParsedRequest, int]:
        text = message.lower()
        m_order = re.search(r"(?:№|#|\bзамовлення\s*)([A-Za-z0-9_-]{3,})", message, re.I)
        order_id = m_order.group(1) if m_order else None

        if any(k in text for k in ("поверн", "return", "брак")):
            intent = IntentType.RETURN_ITEM
        elif any(k in text for k in ("скасув", "cancel", "відмін")):
            intent = IntentType.CANCEL_ORDER
        elif any(k in text for k in ("де посилка", "статус", "трек", "коли достав")):
            intent = IntentType.ORDER_STATUS
        else:
            intent = IntentType.OTHER

        missing = ["order_id"] if (intent != IntentType.OTHER and not order_id) else []
        confidence = 0.85 if intent != IntentType.OTHER and order_id else 0.45
        return (
            ParsedRequest(
                intent=intent,
                order_id=order_id,
                reason=message[:200] if intent in (IntentType.RETURN_ITEM, IntentType.CANCEL_ORDER) else None,
                confidence=confidence,
                missing_fields=missing,
            ),
            90,
        )