"""Public surface of web_cam_mask.core: frame types, capture sources, detection, and sinks.

cli and gui both build on this package and differ only as renderers; recognition
and pipeline orchestration are added in later tasks.
"""

from web_cam_mask.core.capture import (
    CameraOpenFailed,
    CameraOpenResult,
    CameraSource,
    EndOfStream,
    FrameRead,
    FrameReadBgr,
    FrameReady,
    FrameReadyBgr,
    FrameSource,
    ReadFailed,
    SyntheticSource,
    WebcamInfo,
    WebcamInfoNamed,
    WebcamInfoProbed,
    format_webcam_line,
    list_webcams,
    open_camera,
    read_frame,
    read_frame_bgr,
    release_source,
)
from web_cam_mask.core.detection import (
    PersonSegmenter,
    combine_person_masks,
    dilate_mask,
)
from web_cam_mask.core.frames import (
    BgrFrame,
    FpsMeter,
    FpsSummary,
    RgbaFrame,
    bgr_to_rgba,
    synthetic_rgba_frame,
)
from web_cam_mask.core.pipeline import (
    CaptureEnded,
    CaptureFailed,
    PipelineConfig,
    SegmenterLike,
    run_pipeline,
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
    "CaptureEnded",
    "CaptureFailed",
    "EndOfStream",
    "FpsMeter",
    "FpsSummary",
    "FrameRead",
    "FrameReadBgr",
    "FrameReady",
    "FrameReadyBgr",
    "FrameSink",
    "FrameSource",
    "PersonSegmenter",
    "PipelineConfig",
    "ReadFailed",
    "RgbaFrame",
    "SegmenterLike",
    "SinkCreateResult",
    "SyntheticSource",
    "SyphonSink",
    "UnsupportedPlatform",
    "WebcamInfo",
    "WebcamInfoNamed",
    "WebcamInfoProbed",
    "bgr_to_rgba",
    "combine_person_masks",
    "create_sink",
    "dilate_mask",
    "format_webcam_line",
    "list_webcams",
    "open_camera",
    "read_frame",
    "read_frame_bgr",
    "release_source",
    "run_pipeline",
    "synthetic_rgba_frame",
]
