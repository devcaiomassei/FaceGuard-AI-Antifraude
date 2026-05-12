from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="API antifraude facial com LGPD, embeddings, realtime, batch e chat operacional.",
    )
    app.include_router(router, prefix=settings.api_prefix)
    web_dir = Path(__file__).parent / "web"
    app.mount("/web", StaticFiles(directory=web_dir), name="web")

    @app.get("/", include_in_schema=False)
    async def web_index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    return app


app = create_app()
