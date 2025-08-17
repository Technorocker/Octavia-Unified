from pydantic import BaseModel, Field
from typing import Optional, Literal


class MediaAgentResponse(BaseModel):
    action: Literal["play", "pause", "stop", "volume", "search"]
    platform: Optional[Literal["spotify", "youtube", "local"]] = None
    content: Optional[str] = None
    volume_level: Optional[int] = Field(default=None, ge=0, le=100)
    success: bool
    message: str
