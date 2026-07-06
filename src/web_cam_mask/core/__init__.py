"""Public surface of web_cam_mask.core: frame types, capture sources, and output sinks.

cli and gui both build on this package and differ only as renderers; detection,
recognition, masking, and pipeline orchestration are added in later tasks.
"""

from web_cam_mask.core.capture import (
    CameraOpenFailed,
    CameraOpenResult,
    CameraSource,
    EndOfStream,
    FrameRead,
    FrameReady,
    FrameSource,
    ReadFailed,
    SyntheticSource,
    open_camera,
    read_frame,
    release_source,
)
from web_cam_mask.core.frames import (
    BgrFrame,
    FpsMeter,
    FpsSummary,
    RgbaFrame,
    bgr_to_rgba,
    synthetic_rgba_frame,
)
from web_cam_mask.core.sink import (
    FrameSink,
    SinkCreateResult,
    SyphonSink,
    UnsupportedPlatform,
    create_sink,
)

__all__ = [
    "BgrFrame",
    "CameraOpenFailed",
    "CameraOpenResult",
    "CameraSource",
    "EndOfStream",
    "FpsMeter",
    "FpsSummary",
    "FrameRead",
    "FrameReady",
    "FrameSink",
    "FrameSource",
    "ReadFailed",
    "RgbaFrame",
    "SinkCreateResult",
    "SyntheticSource",
    "SyphonSink",
    "UnsupportedPlatform",
    "bgr_to_rgba",
    "create_sink",
    "open_camera",
    "read_frame",
    "release_source",
    "synthetic_rgba_frame",
]
