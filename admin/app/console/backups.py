"""Backups (platform admins)."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import cache
from .common import _backup_status, page, redirect

router = APIRouter()


@router.get("/backups", response_class=HTMLResponse)
def backups_page(request: Request):
    from .. import backup
    return page(request, "backups.html", rows=backup.backups(), last=_backup_status(),
                keep=backup.KEEP, at=backup.AT)


@router.post("/backups/run")
def backups_run(request: Request):
    from .. import backup
    try:
        cache.r.set(backup.REQUEST_KEY, request.session.get("user") or "console", ex=3600)
    except Exception as exc:
        return redirect("/backups", err=f"Couldn't reach Redis to request a backup: {exc}")
    return redirect("/backups", msg="Backup requested. The backup service starts it within 15 seconds; "
                                    "refresh this page to see it.")
