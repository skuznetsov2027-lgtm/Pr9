from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from .assistant import PR8AgentRunner
from .llm import LLMClient
from .schema import LimitsConfig
from .state import StateStore
from .tools import ShopTools
from .workflow import WorkflowRunner

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

store = StateStore(db_path=BASE_DIR.parent / "data" / "pr9_state.db")
llm = LLMClient()

# Підключіть реальні методи з shop/service.py
def _stub_get_order(customer_id: str, order_id: str) -> dict:
    return {"id": order_id, "customer_id": customer_id, "status": "created", "tracking_number": "TTN123", "items": []}

def _stub_cancel(customer_id: str, order_id: str, reason: str) -> dict:
    return {"order_id": order_id, "status": "cancelled", "reason": reason}

def _stub_return(customer_id: str, order_id: str, reason: str) -> dict:
    return {"order_id": order_id, "status": "return_requested", "reason": reason}

tools = ShopTools(
    get_order_fn=_stub_get_order,
    cancel_order_fn=_stub_cancel,
    create_return_fn=_stub_return,
)

workflow = WorkflowRunner(store=store, tools=tools, llm=llm)
agent = PR8AgentRunner(store=store, tools=tools, llm=llm)

app = FastAPI(title="Сузір'я — ПР9 Workflow vs Agent")


class CreateTicketRequest(BaseModel):
    customer_id: str
    message: str
    mode: Literal["workflow", "agent"] = "workflow"
    limits: LimitsConfig | None = None


class ClarificationRequest(BaseModel):
    text: str


class OperatorDecisionRequest(BaseModel):
    approve: bool
    comment: str | None = None


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/api/tickets")
def list_tickets():
    return [t.model_dump() for t in store.list_tickets()]


@app.post("/api/tickets")
def create_ticket(req: CreateTicketRequest):
    if req.mode == "agent":
        rec = agent.run(req.customer_id, req.message)
    else:
        rec = workflow.start_ticket(req.customer_id, req.message, limits=req.limits)
    return rec.model_dump()


@app.post("/api/tickets/{ticket_id}/clarify")
def clarify(ticket_id: str, req: ClarificationRequest):
    try:
        return workflow.submit_clarification(ticket_id, req.text).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/tickets/{ticket_id}/decision")
def operator_decision(ticket_id: str, req: OperatorDecisionRequest):
    try:
        return workflow.operator_decide(ticket_id, approve=req.approve, comment=req.comment).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))