# prompts/schemas/supervisor_schema.py
from pydantic import BaseModel
from typing import Optional, Literal


class SupervisorResponse(BaseModel):
    response: str
    type: Literal["direct", "route", "error"]
    target_agent: Optional[str] = None
    confidence: float
