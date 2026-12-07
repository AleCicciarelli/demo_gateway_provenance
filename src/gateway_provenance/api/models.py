"""Request schemas shared by the gateway HTTP routes."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = None
    stream: Optional[bool] = False
    dataset: Optional[str] = None
    input_type: str = "auto"
    model_config = ConfigDict(extra="allow")

class ProvenanceExplainRequest(BaseModel):
    question: str
    answer_json: str
    model: Optional[str] = None
    temperature: Optional[float] = 0.0
    dataset: Optional[str] = None

class UiPlanRequest(BaseModel):
    question: str = ""
    sql: Optional[str] = None
    dataset: Optional[str] = None
    input_type: str = "auto"

class UiLeafPipelineOptions(BaseModel):
    pushdown: bool = False
    iterative: bool = False

class UiRunRequest(BaseModel):
    unavailable_tables: List[str] = Field(default_factory=list)
    semantic_matching: bool = False
    question: str
    sql: str
    plan: Dict[str, Any]
    leaf_pipeline_choices: Dict[str, str] = Field(default_factory=dict)
    leaf_pipeline_options: Dict[str, UiLeafPipelineOptions] = Field(default_factory=dict)
    temperature: Optional[float] = 0.0
    dataset: Optional[str] = None
