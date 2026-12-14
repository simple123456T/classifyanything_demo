"""Standardized enterprise exception hierarchy and HTTP status mapping."""

from __future__ import annotations

from typing import Any


class ClassifyError(Exception):
    """Base application exception with machine-readable error code."""

    status_code: int = 500
    error_code: str = "ERR_INTERNAL"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.detail = detail or {}


class ValidationError(ClassifyError):
    status_code = 400
    error_code = "ERR_VALIDATION"


class AuthenticationError(ClassifyError):
    status_code = 401
    error_code = "ERR_UNAUTHORIZED"


class NotFoundError(ClassifyError):
    status_code = 404
    error_code = "ERR_NOT_FOUND"


class TaxonomyNotFoundError(NotFoundError):
    error_code = "ERR_TAXONOMY_NOT_FOUND"


class CategoryNotFoundError(NotFoundError):
    error_code = "ERR_CATEGORY_NOT_FOUND"


class InvalidImageError(ClassifyError):
    status_code = 422
    error_code = "ERR_INVALID_IMAGE"


class ImageTooLargeError(ClassifyError):
    status_code = 413
    error_code = "ERR_IMAGE_TOO_LARGE"


class SSRFBlockedError(ClassifyError):
    status_code = 403
    error_code = "ERR_SSRF_BLOCKED"


class ImageFetchError(ClassifyError):
    status_code = 502
    error_code = "ERR_IMAGE_FETCH_FAILED"


class ImageFetchTimeoutError(ClassifyError):
    status_code = 504
    error_code = "ERR_IMAGE_FETCH_TIMEOUT"


class ServiceOverloadedError(ClassifyError):
    status_code = 429
    error_code = "ERR_SERVICE_OVERLOADED"


class ModelNotReadyError(ClassifyError):
    status_code = 503
    error_code = "ERR_MODEL_NOT_READY"
