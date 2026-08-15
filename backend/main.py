"""FastAPI application entry point.

Start the server:
    python -m uvicorn backend.main:app --reload
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import rounds, scoring, heatmaps, bot, feedback

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"
FRONTEND_FL_DIR = ROOT_DIR / "frontend_fl"

app = FastAPI(title="Pineapple Matrix", version="0.2.0")

# Static file mounts (served before routes so /static/* resolves correctly)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/fl/static", StaticFiles(directory=str(FRONTEND_FL_DIR)), name="fl_static")

# Domain routers
app.include_router(rounds.router)
app.include_router(scoring.router)
app.include_router(heatmaps.router)
app.include_router(bot.router)
app.include_router(feedback.router)


# ---------------------------------------------------------------------------
# HTML page routes
# ---------------------------------------------------------------------------

@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/fl/")
def fantasy_land_index() -> FileResponse:
    return FileResponse(FRONTEND_FL_DIR / "index.html")


@app.get("/botvsbot")
def bot_vs_bot_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "bot_vs_bot.html")
