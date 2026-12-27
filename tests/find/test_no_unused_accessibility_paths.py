"""The cascade finds pictures; accessibility targets go through AccessibilitySession.

The cascade's accessibility backends could be reached only by passing it an
accessibility capture, which no caller did.
"""

from __future__ import annotations

import inspect

from qontinui.find.backends.cascade import CascadeDetector
from qontinui.find.find_executor import FindExecutor


def test_cascade_has_no_accessibility_backends():
    names = [backend.name for backend in CascadeDetector().backends]
    assert "template" in names
    assert [name for name in names if "accessibility" in name] == []
    for factory in (CascadeDetector, FindExecutor.with_cascade):
        assert "accessibility_capture" not in inspect.signature(factory).parameters
