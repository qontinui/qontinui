"""Action.execute converts the result of a pure action."""

from qontinui.actions import Action
from qontinui.actions.pure import ActionResult as PureResult


def test_the_error_of_a_pure_action_survives():
    result = Action().execute(lambda: PureResult(success=False, error="no such key"))

    assert not result.is_success
    assert result.output_text == "no such key"
