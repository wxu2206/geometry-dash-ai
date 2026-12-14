"""Observe-only, bounded live-screen capture interfaces."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from geometry_dash_ai.capture.models import CapturedFrame, CaptureRegion, validate_image
from geometry_dash_ai.capture.source import (
    BufferMetrics,
    CaptureUnavailable,
    FrameSource,
    LatestFrameBuffer,
)
from geometry_dash_ai.capture.synthetic import SyntheticFrameSource

if TYPE_CHECKING:
    from geometry_dash_ai.capture.mss_source import MssFrameSource
    from geometry_dash_ai.capture.portal import (
        KdeScreenCastPortal,
        PipeWirePortalFrameSource,
        PortalCancelled,
        PortalDenied,
        PortalGrant,
        PortalStream,
        parse_portal_response,
        parse_portal_streams,
    )

_PORTAL_EXPORTS = frozenset(
    {
        "KdeScreenCastPortal",
        "PipeWirePortalFrameSource",
        "PortalCancelled",
        "PortalDenied",
        "PortalGrant",
        "PortalStream",
        "parse_portal_response",
        "parse_portal_streams",
    }
)


def __getattr__(name: str) -> Any:
    """Import desktop backends only when explicitly requested."""
    if name == "MssFrameSource":
        module = ".mss_source"
    elif name in _PORTAL_EXPORTS:
        module = ".portal"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "BufferMetrics",
    "CapturedFrame",
    "CaptureRegion",
    "CaptureUnavailable",
    "FrameSource",
    "LatestFrameBuffer",
    "MssFrameSource",
    "KdeScreenCastPortal",
    "PipeWirePortalFrameSource",
    "PortalCancelled",
    "PortalDenied",
    "PortalGrant",
    "PortalStream",
    "SyntheticFrameSource",
    "validate_image",
    "parse_portal_response",
    "parse_portal_streams",
]
