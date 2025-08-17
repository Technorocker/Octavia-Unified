from pydantic import BaseModel, Field
from typing import Optional, Literal


class HomeAgentResponse(BaseModel):
    action: Literal["lights", "temperature", "security", "status"]
    device: str
    command: str
    parameters: Optional[dict] = None
    success: bool
    message: str
