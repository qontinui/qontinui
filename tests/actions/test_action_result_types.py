"""A result holds the movements and records that the model defines."""

from typing import get_type_hints

from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.model.action import ActionRecord
from qontinui.model.element import Movement


def test_the_builder_takes_the_types_of_the_model():
    assert get_type_hints(ActionResultBuilder.add_movement)["movement"] is Movement
    hints = get_type_hints(ActionResultBuilder.add_execution_record)
    assert hints["record"] is ActionRecord


def test_movements_and_records_are_in_the_result():
    movement, record = Movement.from_coordinates(1, 2, 4, 6), ActionRecord()
    builder = ActionResultBuilder().add_movement(movement).add_execution_record(record)

    result: ActionResult = builder.build()

    assert result.movements == (movement,)
    assert result.movements[0].distance == 5
    assert result.execution_history == (record,)
