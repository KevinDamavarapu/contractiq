import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import ask, health
from app.core.config import get_settings
from app.generation.llm import GenerationError

logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Evidence-grounded question answering over legal contracts.",
)

app.include_router(health.router)
app.include_router(ask.router)


@app.exception_handler(GenerationError)
def handle_generation_error(request: Request, exc: GenerationError) -> JSONResponse:
    """Log the details, but tell the client only that the LLM step failed."""
    logger.error("Answer generation failed: %s", exc)
    return JSONResponse(
        status_code=502, content={"detail": "The language model did not return a usable answer."}
    )
