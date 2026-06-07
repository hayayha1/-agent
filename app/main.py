"""FastAPI 应用入口。

负责：创建应用、装配运行时、注册路由、统一异常处理、CORS。
启动：uvicorn app.main:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.api.middleware import RateLimitMiddleware
from app.rag.observability.metrics import render_metrics

STATIC_DIR = Path(__file__).parent / "static"

from app.api.router import api_router
from app.bootstrap import build_runtime
from app.config import get_settings
from app.utils.errors import AppError
from app.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    # 启动时装配运行时组件并挂载到 app.state
    app.state.runtime = build_runtime()
    yield
    logger.info("应用关闭。")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="数字藏品（NFT/数字艺术品）App 智能问答 Agent，支持文本/语音/图片多模态、RAG 与 Function Calling。",
        lifespan=lifespan,
        swagger_ui_parameters={"persistAuthorization": True},
        openapi_tags=[],
    )
    # 在 Swagger UI 顶部显示 Authorize 按钮，填一次全局生效
    from fastapi.openapi.utils import get_openapi

    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        schema.setdefault("components", {})
        schema["components"]["securitySchemes"] = {
            "BearerAuth": {"type": "http", "scheme": "bearer"}
        }
        for path in schema.get("paths", {}).values():
            for op in path.values():
                op["security"] = [{"BearerAuth": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]

    # CORS：前端跨域调用
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # RAG 接口治理：按租户限流
    app.add_middleware(RateLimitMiddleware)

    # 统一业务异常处理
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        logger.warning("业务异常 [%s] %s", exc.code, exc.message)
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    # 兜底异常处理
    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        logger.exception("未处理异常")
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "服务内部错误"}},
        )

    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint() -> Response:
        data, content_type = render_metrics()
        return Response(content=data, media_type=content_type)

    @app.get("/", tags=["root"], summary="根路径")
    def root() -> dict:
        return {
            "app": settings.app_name,
            "docs": "/docs",
            "webapp": "/app/",
            "api_prefix": settings.api_prefix,
        }

    # 托管交互式前端页面（同源，避免跨域）：访问 /app/
    if STATIC_DIR.exists():
        app.mount("/app", StaticFiles(directory=str(STATIC_DIR), html=True), name="webapp")

    return app


app = create_app()
