from typing import List

from pydantic import (  # Clave para conversión automática de la respuesta del LLM a un objeto pydantic
    BaseModel,
    Field,
)


class Source(BaseModel):
    """Scheema for  a source used by the model."""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for the response from the agent with anser and sources."""

    answer: str = Field(description="The agent'sresponse to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate  the answer"
    )
