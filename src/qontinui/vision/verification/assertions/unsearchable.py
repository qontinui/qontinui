"""Report a search that could not run as a result instead of raising."""

import time
from collections.abc import Awaitable, Callable
from functools import wraps

from qontinui_schemas.common import utc_now
from qontinui_schemas.testing.assertions import AssertionResult, AssertionStatus

from qontinui.exceptions import OCRError
from qontinui.vision.verification.errors import UnsearchableTemplateError


def report_unsearchable[**P](
    assertion: Callable[P, Awaitable[AssertionResult]],
) -> Callable[P, Awaitable[AssertionResult]]:
    """Turn UnsearchableTemplateError and OCRError into an ERROR result."""

    @wraps(assertion)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> AssertionResult:
        started_at = utc_now()
        start = time.monotonic()
        try:
            return await assertion(*args, **kwargs)
        except (UnsearchableTemplateError, OCRError) as e:
            return AssertionResult(
                assertion_id=assertion.__name__,
                assertion_method=assertion.__name__,
                status=AssertionStatus.ERROR,
                started_at=started_at,
                completed_at=utc_now(),
                error_message=str(e),
                duration_ms=int((time.monotonic() - start) * 1000),
            )

    return wrapper
