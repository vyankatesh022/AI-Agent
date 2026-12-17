"""Security headers middleware enforcing defensive HTTP response headers."""

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Enforces standard defensive HTTP response security headers."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        response = await call_next(request)

        # Prevent MIME type sniffing
        response.headers["X-Content-Type-Options"] = "nosniff"

        # Clickjacking defense
        response.headers["X-Frame-Options"] = "DENY"

        # Referrer disclosure control
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        # Restrict hardware / browser features (allow microphone on same origin only after consent)
        response.headers["Permissions-Policy"] = (
            "geolocation=(), microphone=(self), camera=()"
        )

        # Standard Content Security Policy supporting local Swagger docs & frontend assets
        csp = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob: https://fastapi.tiangolo.com; "
            "media-src 'self' data: blob:; "
            "connect-src 'self'; "
            "frame-ancestors 'none';"
        )
        response.headers["Content-Security-Policy"] = csp

        return response
