"""API keys."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .common import _api_keys_page

router = APIRouter()


@router.get("/api-keys", response_class=HTMLResponse)
def api_keys(request: Request):
    return _api_keys_page(request)
