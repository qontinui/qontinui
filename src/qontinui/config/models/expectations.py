"""What a workflow is expected to do, as the web app stores it."""

from typing import Any, get_args

from pydantic import BaseModel, model_validator
from qontinui_schemas.config.models.expectations import (
    ActionDefaults,
    GlobalExpectations,
    SuccessCriteria,
)
from qontinui_schemas.config.models.expectations import (
    ActionExpectations as SchemaActionExpectations,
)
from qontinui_schemas.config.models.expectations import (
    WorkflowExpectations as SchemaWorkflowExpectations,
)

CRITERIA: dict[str, type[BaseModel]] = {
    model.model_fields["type"].default: model for model in get_args(SuccessCriteria)
}
"""The model of each type of success criterion."""


def _refuse_unknown_keys(place: str, data: Any, model: type[BaseModel]) -> None:
    if not isinstance(data, dict):
        return  # The model itself tells what is wrong
    known = set(model.model_fields) | {f.alias for f in model.model_fields.values()}
    if unknown := sorted(str(key) for key in data if key not in known):
        raise ValueError(f"{place} has unknown settings: {', '.join(unknown)}")


class ActionExpectations(SchemaActionExpectations):
    """The expectations of one action.

    Its checkpoint name is one that the success criterion of the workflow can ask for, as
    it can for the name of the action. Every name can be in snake_case or in camelCase. A
    setting that this model does not know is refused, because nothing would check it.
    """

    @model_validator(mode="before")
    @classmethod
    def _refuse_the_unknown(cls, data: Any) -> Any:
        _refuse_unknown_keys("expectations", data, cls)
        return data


class WorkflowExpectations(SchemaWorkflowExpectations):
    """The expectations of a workflow.

    Every name can be in snake_case, as the web app stores it, or in camelCase. A
    setting that this model does not know is refused, because nothing would check it.
    """

    @model_validator(mode="before")
    @classmethod
    def _refuse_the_unknown(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        _refuse_unknown_keys("expectations", data, cls)
        _refuse_unknown_keys(
            "expectations.global",
            data.get("global", data.get("global_")),
            GlobalExpectations,
        )
        _refuse_unknown_keys(
            "expectations.action_defaults",
            data.get("action_defaults", data.get("actionDefaults")),
            ActionDefaults,
        )
        for key in ("success_criteria", "successCriteria"):
            criterion = data.get(key)
            if isinstance(criterion, dict):
                kind = criterion.get("type")
                model = CRITERIA.get(kind) if isinstance(kind, str) else None
                if model is None:
                    raise ValueError(
                        f"there is no success criterion of the type {kind!r}, only "
                        + ", ".join(CRITERIA)
                    )
                _refuse_unknown_keys(f"success criterion '{kind}'", criterion, model)
                # By its type, so that only this model says what is wrong with it
                data = {**data, key: model.model_validate(criterion)}
        return data
