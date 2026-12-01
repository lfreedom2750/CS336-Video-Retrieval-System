"""Domain errors. Presentation maps them to HTTP codes (spec 5.3)."""

from __future__ import annotations


class DomainError(Exception):
    """Base class for errors the domain and application layers raise on purpose."""


class InvalidIdError(DomainError, ValueError):
    """An identifier does not follow ADR-003."""


class InvalidQueryError(DomainError, ValueError):
    """A search request breaks a domain rule (HTTP 400)."""


class FrameNotFoundError(DomainError, LookupError):
    """A keyframe or video is not in the catalogue (HTTP 404)."""


class GatewayError(DomainError):
    """An external service failed or timed out. Adapters raise it at their boundary (HTTP 502).

    `service` names the dependency (for logs and `warnings`); the message never carries
    SDK text, URLs or credentials.
    """

    def __init__(self, service: str, error_type: str) -> None:
        super().__init__(f"{service} failed ({error_type})")
        self.service = service
        self.error_type = error_type
