"""FastAPI application for the RAG Assistant backend."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from api_schemas import (
    AnswerRequest,
    AnswerResponse,
    HealthResponse,
    CapabilitiesResponse,
    ErrorResponse,
    make_error_response,
)
from api_service import AnswerApplication, ApplicationError

logger = logging.getLogger(__name__)


# Global application service instance
_app: AnswerApplication | None = None


def get_app_service() -> AnswerApplication:
    """Get or create the application service instance."""
    global _app
    if _app is None:
        _app = AnswerApplication()
    return _app


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup: initialize app service (lazy - does not load generators)
    logger.info("Starting RAG Assistant API")
    service = get_app_service()
    app.state.service = service

    yield

    # Shutdown
    logger.info("Shutting down RAG Assistant API")


app = FastAPI(
    title="RAG Assistant API",
    description="API for government scheme question answering",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration for local development only
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def health():
    """
    Return process readiness and dependency status.

    Returns:
        Health check status with provider availability.
    """
    try:
        service = get_app_service()
        return service.health()
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "provider_status": {},
                "error": "Service initialization failed",
            },
        )


@app.get("/api/capabilities", response_model=CapabilitiesResponse)
async def capabilities():
    """
    Return supported languages, providers, and configuration.

    Returns:
        Supported languages, detail levels, and available providers.
    """
    try:
        service = get_app_service()
        return service.capabilities()
    except Exception as exc:
        logger.error(f"Capabilities check failed: {exc}")
        error_resp, status = make_error_response("internal_error")
        return JSONResponse(
            status_code=status,
            content=error_resp.model_dump(),
        )


@app.post("/api/answers", response_model=AnswerResponse)
@app.post("/api/answers/")
async def create_answer(request: AnswerRequest):
    """
    Generate an answer for a question.

    Args:
        request: The answer request with question, language, detail level, and provider.

    Returns:
        Structured answer response with text, citations, and metadata.

    Raises:
        422: Invalid request (empty/overlong question, invalid language/detail/provider)
        503: Provider or model unavailable
        504: Request timeout
        500: Internal error
    """
    try:
        service = get_app_service()
        result = await service.answer(request)
        return service.format_response(request, result)
    except ApplicationError as exc:
        logger.error(f"Application error: {exc.code} - {exc.message}")
        error_resp, status = make_error_response(exc.code, exc.message)
        return JSONResponse(
            status_code=status,
            content=error_resp.model_dump(),
        )
    except Exception as exc:
        logger.error(f"Unexpected error generating answer: {exc}")
        # Never leak stack traces or secrets
        error_resp, status = make_error_response("internal_error")
        return JSONResponse(
            status_code=status,
            content=error_resp.model_dump(),
        )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Return validation failures in the same safe shape as other API errors."""
    error_resp, status = make_error_response(
        "invalid_request",
        "Check the question, language, detail, and provider values.",
    )
    return JSONResponse(
        status_code=status,
        content=error_resp.model_dump(),
    )


@app.exception_handler(ApplicationError)
async def application_error_handler(request: Request, exc: ApplicationError):
    """Handle ApplicationError with safe error responses."""
    error_resp, status = make_error_response(exc.code, exc.message)
    return JSONResponse(
        status_code=status,
        content=error_resp.model_dump(),
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions with safe error responses."""
    logger.error(f"Unexpected exception: {exc}")
    error_resp, status = make_error_response("internal_error")
    return JSONResponse(
        status_code=status,
        content=error_resp.model_dump(),
    )


# Register the SPA only after every API route and exception handler.
FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"


def _missing_frontend_response() -> HTMLResponse:
    """Give local users a build action without exposing filesystem paths."""
    return HTMLResponse(
        status_code=503,
        content=(
            "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<title>Frontend build needed</title>"
            "<main><h1>The React frontend is not built</h1>"
            "<p>From the project folder, run <code>python start_frontend.py --build</code>, "
            "or run <code>cd frontend; npm ci; npm run build</code> and restart the server.</p>"
            "<p>The API remains available under <code>/api</code>. "
            "You can also use the Streamlit fallback: <code>streamlit run app.py</code>.</p></main></html>"
        ),
    )


def _frontend_index() -> Path | None:
    index = FRONTEND_DIST / "index.html"
    return index if index.is_file() else None


@app.get("/", include_in_schema=False)
async def frontend_index():
    """Serve the built application, with a useful local build message otherwise."""
    index = _frontend_index()
    if index is None:
        return _missing_frontend_response()
    return FileResponse(index)


@app.get("/{spa_path:path}", include_in_schema=False)
async def frontend_spa(spa_path: str, request: Request):
    """Serve static files and deep links without swallowing API endpoints."""
    if request.url.path == "/api" or request.url.path.startswith("/api/"):
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    index = _frontend_index()
    if index is None:
        return _missing_frontend_response()

    # Resolve beneath the fixed build directory; do not turn this into arbitrary file access.
    dist = FRONTEND_DIST.resolve()
    candidate = (dist / spa_path).resolve()
    if candidate.is_relative_to(dist) and candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(index)
