"""FastAPI 依赖：从 app.state 取出运行时组件。"""
from __future__ import annotations

from fastapi import Request

from app.agent.core import Agent
from app.bootstrap import Runtime


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_agent(request: Request) -> Agent:
    return request.app.state.runtime.agent
