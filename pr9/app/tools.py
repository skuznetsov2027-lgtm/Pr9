from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolAccessDenied(PermissionError):
    pass


@dataclass(frozen=True)
class ShopTools:
    """Інструменти магазину (адаптер до shop/service.py з ПР8). Не знає про API моделі."""

    get_order_fn: Callable[[str, str], dict[str, Any]]
    cancel_order_fn: Callable[[str, str, str], dict[str, Any]]
    create_return_fn: Callable[[str, str, str], dict[str, Any]]

    def get_order_safe(self, customer_id: str, order_id: str) -> dict[str, Any]:
        raw = self.get_order_fn(customer_id, order_id)
        # Відбір лише безпечних полів (власник уже перевірено сервісом ПР8)
        return {
            "order_id": raw.get("id") or raw.get("order_id"),
            "customer_id": customer_id,
            "status": raw.get("status"),
            "tracking_number": raw.get("tracking_number"),
            "total": raw.get("total"),
            "items": raw.get("items", []),
        }

    def cancel_order(self, customer_id: str, order_id: str, reason: str) -> dict[str, Any]:
        return self.cancel_order_fn(customer_id, order_id, reason)

    def create_return(self, customer_id: str, order_id: str, reason: str) -> dict[str, Any]:
        return self.create_return_fn(customer_id, order_id, reason)


# Явний список дозволених інструментів для кожного кроку workflow
STEP_TOOL_ALLOWLIST: dict[str, set[str]] = {
    "parse": set(),
    "fetch_order": {"get_order_safe"},
    "prepare_action": set(),
    "execute_mutation": {"cancel_order", "create_return"},
    "draft_reply": set(),
}


def call_step_tool(
    tools: ShopTools,
    step_name: str,
    tool_name: str,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    allowed = STEP_TOOL_ALLOWLIST.get(step_name, set())
    if tool_name not in allowed:
        raise ToolAccessDenied(f"Інструмент '{tool_name}' заборонено на кроці '{step_name}'")
    fn = getattr(tools, tool_name)
    return fn(**kwargs)