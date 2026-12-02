"""POST /api/chatbot: placeholder until the LLM orchestration (G3)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Form
from fastapi.responses import JSONResponse

from heliosearch_api.presentation.http.errors import error_response

router = APIRouter()


@router.post("/api/chatbot", response_model=None)
def api_chatbot(prompt: Annotated[str, Form()] = "") -> JSONResponse:
    return error_response(501, "the assistant comes with the LLM orchestration (G3)")
