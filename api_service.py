"""FastAPI service layer for the RAG assistant."""
import os
import asyncio
from typing import Dict, Optional, Set
from pathlib import Path

import yaml

from answer import AnswerGenerator, AnswerResult
from api_schemas import (
    AnswerRequest,
    AnswerResponse,
    AnswerBody,
    Citation,
    HealthResponse,
    CapabilitiesResponse,
    ResolvedQuestionResponse,
    DiscoveredSchemeResponse,
    DiscoveryMetadata,
)


def get_config_path() -> str:
    """Get the config path, respecting the working directory."""
    return "config.yaml"


def is_groq_available() -> bool:
    """Check if Groq provider is available (API key configured)."""
    return bool(os.getenv("GROQ_API_KEY"))


def get_default_provider(config_path: str = "config.yaml") -> str:
    """Get the default provider from config."""
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config.get("default_provider", "local")
    except Exception:
        return "local"


class ApplicationError(Exception):
    """Exception raised for application-level errors with safe messages."""
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class AnswerApplication:
    """Typed service wrapping AnswerGenerator with provider management."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self._generators: Dict[str, AnswerGenerator] = {}
        self._generator_locks: Dict[str, asyncio.Lock] = {}
        self._available_providers: Optional[Set[str]] = None

    @property
    def available_providers(self) -> Set[str]:
        """Compute available providers based on config and environment."""
        if self._available_providers is not None:
            return self._available_providers

        providers = {"local"}
        if is_groq_available():
            providers.add("groq")

        self._available_providers = providers
        return providers

    def get_generator_lock(self, provider: str) -> asyncio.Lock:
        """Get or create a lock for a provider's generator."""
        if provider not in self._generator_locks:
            self._generator_locks[provider] = asyncio.Lock()
        return self._generator_locks[provider]

    def initialize_generator(self, provider: str) -> AnswerGenerator:
        """Initialize and cache an AnswerGenerator for the provider."""
        if provider not in self.available_providers:
            raise ApplicationError(
                "provider_unavailable",
                f"The '{provider}' provider is not available. Check your configuration.",
            )

        if provider not in self._generators:
            try:
                self._generators[provider] = AnswerGenerator(
                    provider_name=provider,
                    config_path=self.config_path,
                )
            except FileNotFoundError as exc:
                raise ApplicationError(
                    "index_unavailable",
                    "The document index or configuration file is missing.",
                )
            except Exception as exc:
                error_msg = str(exc).lower()
                if "ollama" in error_msg or "model" in error_msg or "llm" in error_msg:
                    raise ApplicationError(
                        "model_unavailable",
                        f"The {provider} model is unavailable. Ensure Ollama is running." if provider == "local"
                        else f"The {provider} service is unavailable.",
                    )
                raise ApplicationError(
                    "internal_error",
                    "Failed to initialize the answer generator.",
                )

        return self._generators[provider]

    def health(self) -> HealthResponse:
        """Return process and artifact readiness without loading models."""
        provider_status = {
            provider: provider in self.available_providers
            for provider in ["local", "groq"]
        }
        details = {
            f"{provider}_initialized": provider in self._generators
            for provider in self.available_providers
        }
        try:
            with open(self.config_path, "r") as stream:
                config = yaml.safe_load(stream) or {}
            index_config = config.get("index", {})
            index_path = Path(index_config.get("index_path", ""))
            chunks_path = Path(index_config.get("chunks_path", ""))
            details["index_files_present"] = bool(
                index_path.is_file() and chunks_path.is_file()
            )
        except Exception:
            details["index_files_present"] = False

        ready = provider_status["local"] and details["index_files_present"]
        return HealthResponse(
            status="healthy" if ready else "degraded",
            provider_status=provider_status,
            details=details,
        )

    def capabilities(self) -> CapabilitiesResponse:
        """Return supported languages, providers, and defaults."""
        default_provider = get_default_provider(self.config_path)

        return CapabilitiesResponse(
            languages=["English", "Hindi"],
            details=["brief", "detailed"],
            providers={
                "local": True,
                "groq": "groq" in self.available_providers,
            },
            default_provider=default_provider if default_provider in self.available_providers else "local",
            question_limit=1000,
        )

    async def answer(self, request: AnswerRequest) -> AnswerResult:
        """Generate an answer with the configured provider."""
        # Trim and validate question
        question = request.question.strip()
        if not question:
            raise ApplicationError(
                "invalid_request",
                "Question cannot be empty.",
            )

        # Validate provider availability
        if request.provider not in self.available_providers:
            raise ApplicationError(
                "provider_unavailable",
                f"The '{request.provider}' provider is not available.",
            )

        lock = self.get_generator_lock(request.provider)

        async with lock:
            generator = self.initialize_generator(request.provider)

            try:
                # Run synchronous generate() in a thread to avoid blocking the event loop
                result = await asyncio.to_thread(
                    generator.generate,
                    question,
                    request.language,
                    request.detail,
                )
                return result
            except ApplicationError:
                raise
            except FileNotFoundError:
                raise ApplicationError(
                    "index_unavailable",
                    "The document index or configuration file is missing.",
                )
            except ValueError as exc:
                message = str(exc).lower()
                if any(
                    marker in message
                    for marker in ("mismatch", "stale", "fingerprint", "artifact")
                ):
                    raise ApplicationError(
                        "stale_artifacts",
                        "The index artifacts do not match the current configuration.",
                    )
                raise ApplicationError(
                    "generation_failed",
                    "Failed to generate an answer. Please try again.",
                )
            except Exception as exc:
                error_msg = str(exc).lower()
                if "timeout" in error_msg:
                    raise ApplicationError("timeout", "The request timed out.")
                if "model" in error_msg or "ollama" in error_msg or "connection" in error_msg:
                    raise ApplicationError(
                        "model_unavailable",
                        f"The {request.provider} model is unavailable." if request.provider == "local"
                        else f"The {request.provider} service is unavailable.",
                    )
                raise ApplicationError(
                    "generation_failed",
                    "Failed to generate an answer. Please try again.",
                )

    def format_response(self, request: AnswerRequest, result: AnswerResult) -> AnswerResponse:
        """Format an AnswerResult into an AnswerResponse."""
        # Format citations
        citations = [
            Citation(
                index=cite["index"],
                citation_key=cite.get("citation_key", cite.get("chunk_id", f"{cite['slug']}::{cite['index']}")),
                chunk_id=cite.get("chunk_id", f"{cite['slug']}::{cite['index']}"),
                slug=cite.get("slug", ""),
                scheme=cite.get("scheme", ""),
                section=cite.get("section", ""),
                level=cite.get("level"),
                state=cite.get("state"),
                url=cite.get("url", ""),
                retrieved=cite.get("retrieved", ""),
                score=cite.get("score", 0.0),
                text=cite.get("text", ""),
            )
            for cite in result.citations
        ]

        # Format resolved question
        resolved_question = None
        if result.resolved_question:
            resolved_question = ResolvedQuestionResponse(
                question_type=result.resolved_question.question_type.value if hasattr(result.resolved_question.question_type, "value") else str(result.resolved_question.question_type),
                slug=result.resolved_question.slug,
                candidate_slugs=list(result.resolved_question.candidate_slugs or []),
                matched_tags=result.resolved_question.matched_tags or {},
                raw_match=result.resolved_question.raw_match,
            )

        # Format discovered schemes
        discovered_schemes = None
        if result.discovered_schemes is not None:
            discovered_schemes = []
            for scheme in result.discovered_schemes:
                scheme_citations = [
                    c for c in result.citations if c.get("slug") == scheme.slug
                ]
                citation_numbers = [c["index"] for c in scheme_citations]
                passages = []
                for passage in getattr(scheme, "passages", []):
                    chunk_id = passage.get("id") or passage.get("chunk_id")
                    if not chunk_id:
                        continue
                    cit_nums = [
                        c["index"] for c in scheme_citations
                        if c.get("chunk_id") == chunk_id
                    ]
                    if cit_nums:
                        passages.append({
                            "chunk_id": chunk_id,
                            "citation_numbers": cit_nums,
                        })
                if not passages:
                    passages = [
                        {
                            "chunk_id": c.get("chunk_id", ""),
                            "citation_numbers": [c["index"]],
                        }
                        for c in scheme_citations
                    ]

                discovered_schemes.append(
                    DiscoveredSchemeResponse(
                        slug=scheme.slug,
                        name=scheme.scheme,
                        level=scheme.level,
                        state=scheme.state,
                        score=scheme.score,
                        sections=list(scheme.sections) if hasattr(scheme, "sections") else [],
                        url=scheme.url,
                        retrieved=str(scheme.retrieved) if hasattr(scheme, "retrieved") else "",
                        citation_numbers=citation_numbers,
                        passages=passages,
                    )
                )

        # Format discovery metadata
        discovery = None
        if hasattr(result, "discovery_metadata") and result.discovery_metadata:
            discovery = DiscoveryMetadata(
                eligible_scheme_count=result.discovery_metadata.get("eligible_scheme_count", 0),
                scope_source=result.discovery_metadata.get("scope_source", "global"),
                truncated=result.discovery_metadata.get("truncated", False),
            )

        return AnswerResponse(
            question=request.question.strip(),
            answer=AnswerBody(
                text=result.answer,
                answer_mode=result.answer_mode,
                abstained=result.abstained,
                abstain_reason=result.abstain_reason,
                best_score=result.best_score,
                retrieved_chunks=result.retrieved_chunks,
                provider=result.provider,
                language=result.language,
                resolved_question=resolved_question,
                citations=citations,
                discovered_schemes=discovered_schemes,
                discovery=discovery,
            ),
        )
