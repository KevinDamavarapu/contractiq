import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from app.api.dependencies import get_answer_service
from app.api.routes import ask, health
from app.core.config import get_settings
from app.core.log_setup import configure_logging, request_id_var
from app.generation.llm import GenerationError

logger = logging.getLogger(__name__)
settings = get_settings()
configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the models before the first request, so that no user has to wait for them."""
    start = time.perf_counter()
    get_answer_service()
    logger.info("pipeline_load_seconds=%.2f", time.perf_counter() - start)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Evidence-grounded question answering over legal contracts.",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(ask.router)


@app.middleware("http")
async def log_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give the request an ID, and log one line when it is finished."""
    request_id = uuid.uuid4().hex
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    status = 500  # stays 500 if the endpoint crashes
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        logger.info(
            "method=%s path=%r status=%d seconds=%.2f",
            request.method,
            request.url.path,
            status,
            time.perf_counter() - start,
        )
        request_id_var.reset(token)


@app.exception_handler(GenerationError)
def handle_generation_error(request: Request, exc: GenerationError) -> JSONResponse:
    """Log the details, but tell the client only that the LLM step failed."""
    logger.error("Answer generation failed: %s", exc)
    return JSONResponse(
        status_code=502, content={"detail": "The language model did not return a usable answer."}
    )
