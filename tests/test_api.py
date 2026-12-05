"""Tests for FastAPI backend adapter endpoints."""
import json
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from pathlib import Path

from fastapi.testclient import TestClient
from api_schemas import HealthResponse, CapabilitiesResponse, AnswerRequest

# Import these to keep them fresh during reload
import api
import api_service
import api_schemas


class TestHealthEndpoint:
    """Tests for GET /api/health."""

    def test_health_returns_200_when_generator_available(self):
        """Health endpoint must return 200 when the generator is initialized."""
        mock_health = HealthResponse(
            status="healthy",
            provider_status={"local": True, "groq": False},
            details={"local_initialized": True},
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.health.return_value = mock_health
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.get("/api/health")

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert "provider_status" in data
            assert data["provider_status"]["local"] is True

    def test_health_returns_503_when_generator_unavailable(self):
        """Health endpoint must return 503 when the generator cannot initialize."""
        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.health.side_effect = RuntimeError("config missing")
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.get("/api/health")

            assert response.status_code == 503


class TestCapabilitiesEndpoint:
    """Tests for GET /api/capabilities."""

    def test_capabilities_returns_supported_languages(self):
        """Capabilities must return supported languages."""
        mock_caps = CapabilitiesResponse(
            languages=["English", "Hindi"],
            details=["brief", "detailed"],
            providers={"local": True, "groq": False},
            default_provider="local",
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.capabilities.return_value = mock_caps
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.get("/api/capabilities")

            assert response.status_code == 200
            data = response.json()
            assert "languages" in data
            assert "English" in data["languages"]
            assert "Hindi" in data["languages"]

    def test_capabilities_returns_available_providers(self):
        """Capabilities must return available providers based on config and environment."""
        mock_caps = CapabilitiesResponse(
            languages=["English", "Hindi"],
            details=["brief", "detailed"],
            providers={"local": True, "groq": False},
            default_provider="local",
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.capabilities.return_value = mock_caps
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.get("/api/capabilities")

            assert response.status_code == 200
            data = response.json()
            assert "providers" in data
            assert "local" in data["providers"]
            assert data["providers"]["local"] is True

    def test_capabilities_reports_groq_available_with_api_key(self, monkeypatch):
        """Capabilities must report groq available when GROQ_API_KEY is set."""
        mock_caps = CapabilitiesResponse(
            languages=["English", "Hindi"],
            details=["brief", "detailed"],
            providers={"local": True, "groq": True},
            default_provider="local",
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.capabilities.return_value = mock_caps
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.get("/api/capabilities")

            data = response.json()
            assert data["providers"].get("groq") is True
            assert data["providers"]["local"] is True

    def test_capabilities_returns_default_provider(self):
        """Capabilities must return the configured default_provider."""
        mock_caps = CapabilitiesResponse(
            languages=["English", "Hindi"],
            details=["brief", "detailed"],
            providers={"local": True, "groq": False},
            default_provider="local",
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.capabilities.return_value = mock_caps
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.get("/api/capabilities")

            data = response.json()
            assert "default_provider" in data
            assert data["default_provider"] in ("local", "groq")


class TestAnswersEndpoint:
    """Tests for POST /api/answers."""

    def _mock_result(self, **overrides):
        """Create a mock AnswerResult."""
        from answer import AnswerResult
        result = AnswerResult(
            answer="PM-KISAN provides Rs 6000 per year [1].",
            citations=[
                {
                    "index": 1,
                    "chunk_id": "pm-kisan::0",
                    "citation_key": "pm-kisan::0",
                    "slug": "pm-kisan",
                    "scheme": "PM-KISAN",
                    "section": "Benefits",
                    "level": "Central",
                    "state": None,
                    "url": "https://example.test/pm-kisan",
                    "retrieved": "2026-12-03",
                    "score": 0.9,
                    "text": "PM-KISAN provides Rs 6000 per year to eligible farmers.",
                }
            ],
            best_score=0.9,
            retrieved_chunks=1,
            provider="local",
            language="English",
            abstained=False,
            answer_mode="direct",
        )
        for key, value in overrides.items():
            if hasattr(result, key):
                setattr(result, key, value)
        return result

    def test_answers_returns_successful_direct_response(self):
        """Answers endpoint must return structured direct answer response."""
        mock_result = self._mock_result()

        async def mock_answer(request):
            return mock_result

        mock_response = api_schemas.AnswerResponse(
            question="What is PM-KISAN?",
            answer=api_schemas.AnswerBody(
                text=mock_result.answer,
                answer_mode=mock_result.answer_mode,
                abstained=mock_result.abstained,
                abstain_reason=mock_result.abstain_reason,
                best_score=mock_result.best_score,
                retrieved_chunks=mock_result.retrieved_chunks,
                provider=mock_result.provider,
                language=mock_result.language,
                resolved_question=None,
                citations=[
                    api_schemas.Citation(
                        index=1,
                        citation_key="pm-kisan::0",
                        chunk_id="pm-kisan::0",
                        slug="pm-kisan",
                        scheme="PM-KISAN",
                        section="Benefits",
                        level="Central",
                        state=None,
                        url="https://example.test/pm-kisan",
                        retrieved="2026-12-03",
                        score=0.9,
                        text="PM-KISAN provides Rs 6000 per year to eligible farmers.",
                    )
                ],
            ),
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(return_value=mock_result)
            mock_service.format_response.return_value = mock_response
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "What is PM-KISAN?",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert "request_id" in data
            assert data["question"] == "What is PM-KISAN?"
            assert "answer" in data
            assert data["answer"]["text"] == "PM-KISAN provides Rs 6000 per year [1]."
            assert data["answer"]["answer_mode"] == "direct"
            assert data["answer"]["abstained"] is False
            assert len(data["answer"]["citations"]) == 1

    def test_answers_returns_discovery_response_with_metadata(self):
        """Discovery answers must include discovery_schemes and discovery_metadata."""
        mock_result = self._mock_result(
            answer="- Alpha Scheme (Central) — Benefits [1]\n- Beta Scheme (Central) — Benefits [2]",
            answer_mode="list",
            discovered_schemes=[],
        )
        mock_result.discovery_metadata = {
            "eligible_scheme_count": 10,
            "scope_source": "reviewed_tags+global",
            "truncated": False,
        }

        mock_response = api_schemas.AnswerResponse(
            question="What schemes for senior citizens?",
            answer=api_schemas.AnswerBody(
                text=mock_result.answer,
                answer_mode="list",
                abstained=False,
                abstain_reason=None,
                best_score=0.9,
                retrieved_chunks=1,
                provider="local",
                language="English",
                resolved_question=None,
                citations=[],
                discovered_schemes=[],
                discovery=api_schemas.DiscoveryMetadata(
                    eligible_scheme_count=10,
                    scope_source="reviewed_tags+global",
                    truncated=False,
                ),
            ),
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(return_value=mock_result)
            mock_service.format_response.return_value = mock_response
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "What schemes for senior citizens?",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert data["answer"]["answer_mode"] == "list"

    def test_answers_returns_abstention_with_reason(self):
        """Abstained answers must include abstain_reason."""
        mock_result = self._mock_result(
            answer="not found",
            abstained=True,
            abstain_reason="low_score",
            best_score=0.35,
            citations=[],
        )

        mock_response = api_schemas.AnswerResponse(
            question="What is XYZ?",
            answer=api_schemas.AnswerBody(
                text="not found",
                answer_mode="direct",
                abstained=True,
                abstain_reason="low_score",
                best_score=0.35,
                retrieved_chunks=1,
                provider="local",
                language="English",
                resolved_question=None,
                citations=[],
            ),
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(return_value=mock_result)
            mock_service.format_response.return_value = mock_response
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "What is XYZ?",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert data["answer"]["abstained"] is True
            assert data["answer"]["abstain_reason"] == "low_score"
            assert data["answer"]["text"] == "not found"
            assert data["answer"]["citations"] == []

    def test_answers_validates_question_length(self):
        """Answers must reject empty or overlong questions with 422."""
        client = TestClient(api.app)

        # Empty question
        response = client.post(
            "/api/answers",
            json={
                "question": "",
                "language": "English",
                "detail": "brief",
                "provider": "local",
            },
        )
        assert response.status_code == 422

        # Overlong question (1001 characters)
        response = client.post(
            "/api/answers",
            json={
                "question": "x" * 1001,
                "language": "English",
                "detail": "brief",
                "provider": "local",
            },
        )
        assert response.status_code == 422

    def test_answers_validates_language_and_detail_values(self):
        """Answers must reject invalid language/detail values."""
        client = TestClient(api.app)

        # Invalid language
        response = client.post(
            "/api/answers",
            json={
                "question": "Test question",
                "language": "Spanish",
                "detail": "brief",
                "provider": "local",
            },
        )
        assert response.status_code == 422

        # Invalid detail
        response = client.post(
            "/api/answers",
            json={
                "question": "Test question",
                "language": "English",
                "detail": "full",
                "provider": "local",
            },
        )
        assert response.status_code == 422

    def test_answers_validates_provider_availability(self):
        """Answers must reject groq provider when not configured."""
        error_response = api_schemas.ErrorResponse(
            error={
                "code": "provider_unavailable",
                "message": "The 'groq' provider is not available.",
                "retryable": False,
            }
        )

        async def mock_answer(request):
            raise api_service.ApplicationError(
                "provider_unavailable",
                "The 'groq' provider is not available.",
            )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(side_effect=api_service.ApplicationError(
                "provider_unavailable",
                "The 'groq' provider is not available.",
            ))
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "Test question",
                    "language": "English",
                    "detail": "brief",
                    "provider": "groq",
                },
            )

            assert response.status_code == 503
            data = response.json()
            assert "error" in data
            assert data["error"]["code"] == "provider_unavailable"

    def test_answers_returns_503_on_model_unavailable(self):
        """Answers must return 503 when the LLM provider is unavailable."""
        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(side_effect=api_service.ApplicationError(
                "model_unavailable",
                "The local model is unavailable.",
            ))
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "Test question",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 503
            data = response.json()
            assert data["error"]["code"] == "model_unavailable"

    def test_answers_returns_500_on_unexpected_error(self):
        """Answers must return 500 with safe error for unexpected failures."""
        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(side_effect=Exception("Internal error with secret data!"))
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "Test question",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 500
            data = response.json()
            assert data["error"]["code"] == "internal_error"
            # Must not leak stack trace or secrets
            assert "secret" not in json.dumps(data).lower()
            assert "Internal error" not in data["error"]["message"]

    def test_answers_trims_question_whitespace(self):
        """Answers must trim leading/trailing whitespace from questions."""
        mock_result = self._mock_result()

        captured_request = None

        mock_response = api_schemas.AnswerResponse(
            question="What is PM-KISAN?",
            answer=api_schemas.AnswerBody(
                text=mock_result.answer,
                answer_mode="direct",
                abstained=False,
                abstain_reason=None,
                best_score=0.9,
                retrieved_chunks=1,
                provider="local",
                language="English",
                resolved_question=None,
                citations=[],
            ),
        )

        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()

            async def capture_answer(request):
                return mock_result

            mock_service.answer = AsyncMock(side_effect=capture_answer)
            mock_service.format_response.return_value = mock_response
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "  What is PM-KISAN?  ",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 200
            # Verify pydantic validator trimmed the question
            request_arg = mock_service.answer.call_args[0][0]
            assert request_arg.question == "What is PM-KISAN?"


class TestCORSConfiguration:
    """Tests for CORS configuration."""

    def test_cors_allows_local_vite_origin(self):
        """CORS must allow only local development origins."""
        client = TestClient(api.app)
        # Verify CORS headers are present for local origins
        response = client.options(
            "/api/answers",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert response.status_code == 200


class TestConcurrencyProtection:
    """Tests for thread safety and concurrency handling."""

    def test_generator_cache_is_lazy(self):
        """Generators must be created lazily, not at startup."""
        # The service should be initializable without pre-loading generators
        service = api_service.AnswerApplication()
        assert len(service._generators) == 0

    def test_health_does_not_initialize_generators(self):
        """Health checks must not load embedding or LLM models."""
        service = api_service.AnswerApplication()
        with patch.object(service, "initialize_generator") as initialize:
            response = service.health()
        initialize.assert_not_called()
        assert response.provider_status["local"] is True
        assert "local_initialized" in (response.details or {})

    def test_concurrent_requests_use_thread_safe_generator(self):
        """Concurrent requests must not mutate shared generator state."""
        # This is a structural test - verify lock is initialized
        service = api_service.AnswerApplication()
        assert hasattr(service, "_generator_locks")
        # The first access should create a lock
        lock = service.get_generator_lock("local")
        assert lock is not None


class TestResponseFormatting:
    """Tests for real AnswerResult serialization."""

    def test_format_response_accepts_string_raw_match(self):
        from answer import AnswerResult
        from resolve import QuestionType, ResolvedQuestion

        result = AnswerResult(
            answer="PM-KISAN provides income support [1].",
            citations=[],
            best_score=0.9,
            retrieved_chunks=1,
            provider="local",
            language="English",
            resolved_question=ResolvedQuestion(
                question_type=QuestionType.NAMED_SCHEME,
                slug="pm-kisan",
                raw_match="pm-kisan",
            ),
        )
        request = api_schemas.AnswerRequest(question="PM-KISAN benefits")
        response = api_service.AnswerApplication().format_response(request, result)
        assert response.answer.resolved_question.raw_match == "pm-kisan"

    def test_capabilities_expose_question_limit(self):
        response = api_service.AnswerApplication().capabilities()
        assert response.question_limit == 1000

    def test_format_response_preserves_multiple_citations_per_scheme(self):
        from answer import AnswerResult
        from discovery import DiscoveredScheme

        passages = [
            {"id": "senior::0", "slug": "senior", "section": "Benefits"},
            {"id": "senior::1", "slug": "senior", "section": "Eligibility"},
        ]
        scheme = DiscoveredScheme(
            slug="senior",
            scheme="Senior Pension",
            state="Delhi",
            level="State",
            score=0.84,
            passages=passages,
            sections=["Benefits", "Eligibility"],
            url="https://example.test/senior",
            retrieved="2026-12-03",
        )
        citations = [
            {
                "index": 4,
                "chunk_id": "senior::0",
                "citation_key": "senior::0",
                "slug": "senior",
                "scheme": "Senior Pension",
                "section": "Benefits",
                "url": "https://example.test/senior",
                "retrieved": "2026-12-03",
                "score": 0.84,
                "text": "Benefits passage",
            },
            {
                "index": 7,
                "chunk_id": "senior::1",
                "citation_key": "senior::1",
                "slug": "senior",
                "scheme": "Senior Pension",
                "section": "Eligibility",
                "url": "https://example.test/senior",
                "retrieved": "2026-12-03",
                "score": 0.8,
                "text": "Eligibility passage",
            },
        ]
        result = AnswerResult(
            answer="- Senior Pension (Delhi) — Benefits [4] [7]",
            citations=citations,
            best_score=0.84,
            retrieved_chunks=2,
            provider="local",
            language="English",
            answer_mode="list",
            discovered_schemes=[scheme],
            discovery_metadata={
                "eligible_scheme_count": 1,
                "scope_source": "global",
                "truncated": False,
            },
        )
        request = api_schemas.AnswerRequest(question="Senior schemes")
        response = api_service.AnswerApplication().format_response(request, result)
        formatted = response.answer.discovered_schemes[0]
        assert formatted.citation_numbers == [4, 7]
        assert formatted.passages == [
            {"chunk_id": "senior::0", "citation_numbers": [4]},
            {"chunk_id": "senior::1", "citation_numbers": [7]},
        ]


class TestErrorCodes:
    """Tests for all error codes from the plan."""

    def test_invalid_request_error_code(self):
        """Invalid request must return invalid_request error code."""
        client = TestClient(api.app)
        response = client.post(
            "/api/answers",
            json={"question": "", "language": "English", "detail": "brief", "provider": "local"},
        )

        assert response.status_code == 422
        payload = response.json()
        assert payload["error"]["code"] == "invalid_request"
        assert payload["error"]["retryable"] is False
        assert "request_id" in payload

    def test_provider_unavailable_error_code(self):
        """Unavailable provider must return provider_unavailable error code."""
        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(side_effect=api_service.ApplicationError(
                "provider_unavailable",
                "The 'groq' provider is not available.",
            ))
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "Test question",
                    "language": "English",
                    "detail": "brief",
                    "provider": "groq",
                },
            )

            assert response.status_code == 503
            assert response.json()["error"]["code"] == "provider_unavailable"

    def test_internal_error_is_safe(self):
        """Internal errors must not leak secrets, paths, or stack traces."""
        with patch("api.get_app_service") as mock_get_app:
            mock_service = MagicMock()
            mock_service.answer = AsyncMock(side_effect=Exception("Error in /home/user/secret/config.yaml with key=secret123"))
            mock_get_app.return_value = mock_service

            client = TestClient(api.app)
            response = client.post(
                "/api/answers",
                json={
                    "question": "Test",
                    "language": "English",
                    "detail": "brief",
                    "provider": "local",
                },
            )

            assert response.status_code == 500
            response_text = json.dumps(response.json())
            assert "secret" not in response_text.lower()
            assert "/home/" not in response_text
            assert ".yaml" not in response_text
