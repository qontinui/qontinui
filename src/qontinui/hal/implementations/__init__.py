"""HAL implementation modules."""

import sys
from contextlib import redirect_stdout

# Input controller implementations (standalone keyboard and mouse)
# pynput connects to the display when imported, and python-xlib prints a warning
# without credentials for it. Our stdout may carry a command's report.
with redirect_stdout(sys.stderr):
    from .keyboard_operations import KeyboardOperations
    from .mouse_operations import MouseOperations

# Screen capture implementations
from .mss_capture import MSSScreenCapture

# Pattern matcher implementations
from .opencv_matcher import OpenCVMatcher


def __getattr__(name: str):  # noqa: N807
    """Lazy import for optional heavy dependencies (EasyOCR)."""
    if name == "EasyOCREngine":
        from .easyocr_engine import EasyOCREngine

        globals()["EasyOCREngine"] = EasyOCREngine
        return EasyOCREngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MSSScreenCapture",
    "OpenCVMatcher",
    "EasyOCREngine",
    "KeyboardOperations",
    "MouseOperations",
]
