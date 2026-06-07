"""统一业务异常定义。

所有异常继承 AppError，携带 HTTP 状态码与错误码，
由 main.py 中的全局异常处理器统一转换为标准 JSON 响应。
"""
from __future__ import annotations


class AppError(Exception):
    """业务异常基类。"""

    status_code: int = 400
    code: str = "app_error"

    def __init__(self, message: str, *, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code

    def to_dict(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


class AuthError(AppError):
    """认证失败（缺少或非法令牌）。"""

    status_code = 401
    code = "auth_error"


class PermissionDeniedError(AppError):
    """权限不足。"""

    status_code = 403
    code = "permission_denied"


class NotFoundError(AppError):
    """资源不存在。"""

    status_code = 404
    code = "not_found"


class ContentSafetyError(AppError):
    """内容安全校验未通过。"""

    status_code = 400
    code = "content_blocked"


class ToolExecutionError(AppError):
    """工具执行异常。"""

    status_code = 500
    code = "tool_error"


class ExternalServiceError(AppError):
    """外部服务（第三方 API / LLM）调用异常。"""

    status_code = 502
    code = "external_service_error"
