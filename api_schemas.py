"""Pydantic models for FastAPI request/response schemas."""
from typing import List, Optional, Dict, Any, Literal
from uuid import uuid4
from pydantic import BaseModel, Field, field_validator


class AnswerRequest(BaseModel):
    """Request schema for POST /api/answers."""
    question: str = Field(..., min_length=1, max_length=1000)
    language: Literal["English", "Hindi"] = "English"
    detail: Literal["brief", "detailed"] = "brief"
    provider: Literal["local", "groq"] = "local"

    @field_validator("question")
    @classmethod
    def trim_question(cls, v: str) -> str:
        """Trim whitespace from question."""
        return v.strip()


class Citation(BaseModel):
    """Citation with enriched text and stable keys."""
    index: int
    citation_key: str
    chunk_id: str
    slug: str
    scheme: str
    section: str
    level: Optional[str] = None
    state: Optional[str] = None
    url: str
    retrieved: str
    score: float
    text: str


class ResolvedQuestionResponse(BaseModel):
    """Resolved question metadata."""
    question_type: str
    slug: Optional[str] = None
    candidate_slugs: List[str] = Field(default_factory=list)
    matched_tags: Dict[str, List[str]] = Field(default_factory=dict)
    raw_match: Optional[Any] = None


class DiscoveredSchemeResponse(BaseModel):
    """Single scheme from a discovery answer."""
    slug: str
    name: str
    level: Optional[str] = None
    state: Optional[str] = None
    score: float
    sections: List[str] = Field(default_factory=list)
    url: str
    retrieved: str
    citation_numbers: List[int] = Field(default_factory=list)
    passages: List[Dict[str, Any]] = Field(default_factory=list)


class DiscoveryMetadata(BaseModel):
    """Discovery metadata from DiscoveryResult."""
    eligible_scheme_count: int
    scope_source: str
    truncated: bool


class AnswerBody(BaseModel):
    """Body of successful answer response."""
    text: str
    answer_mode: str
    abstained: bool = False
    abstain_reason: Optional[str] = None
    best_score: float
    retrieved_chunks: int
    provider: str
    language: str
    resolved_question: Optional[ResolvedQuestionResponse] = None
    citations: List[Citation] = Field(default_factory=list)
    discovered_schemes: Optional[List[DiscoveredSchemeResponse]] = None
    discovery: Optional[DiscoveryMetadata] = None


class AnswerResponse(BaseModel):
    """Successful response schema for POST /api/answers."""
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    answer: AnswerBody


class ErrorResponse(BaseModel):
    """Error response schema."""
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    error: Dict[str, Any]


class HealthResponse(BaseModel):
    """Response schema for GET /api/health."""
    status: str
    provider_status: Dict[str, bool]
    details: Optional[Dict[str, Any]] = None


class CapabilitiesResponse(BaseModel):
    """Response schema for GET /api/capabilities."""
    languages: List[str]
    details: List[str] = Field(default_factory=lambda: ["brief", "detailed"])
    providers: Dict[str, bool]
    default_provider: str
    question_limit: int = 1000


# Error code definitions per the plan
ERROR_CODES = {
    "invalid_request": {
        "http_status": 422,
        "message": "The request was invalid or improperly formatted.",
        "retryable": False,
    },
    "provider_unavailable": {
        "http_status": 503,
        "message": "The requested provider is not available.",
        "retryable": False,
    },
    "model_unavailable": {
        "http_status": 503,
        "message": "The LLM model is unavailable.",
        "retryable": True,
    },
    "index_unavailable": {
        "http_status": 503,
        "message": "The document index is unavailable.",
        "retryable": False,
    },
    "stale_artifacts": {
        "http_status": 503,
        "message": "The index artifacts are stale. Rebuild the index.",
        "retryable": False,
    },
    "generation_failed": {
        "http_status": 500,
        "message": "Answer generation failed.",
        "retryable": True,
    },
    "timeout": {
        "http_status": 504,
        "message": "The request timed out.",
        "retryable": True,
    },
    "internal_error": {
        "http_status": 500,
        "message": "An unexpected error occurred.",
        "retryable": False,
    },
}


def make_error_response(code: str, message: Optional[str] = None, request_id: Optional[str] = None) -> tuple[ErrorResponse, int]:
    """Create a standardized error response with safe messages."""
    from uuid import uuid4

    error_info = ERROR_CODES.get(code, ERROR_CODES["internal_error"])
    response = ErrorResponse(
        request_id=request_id or str(uuid4()),
        error={
            "code": code,
            "message": message or error_info["message"],
            "retryable": error_info["retryable"],
        },
    )
    return response, error_info["http_status"]
