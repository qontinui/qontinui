"""The execution and recognition settings that the web app exports take effect."""

import logging
from typing import Any

import pytest
from pydantic import ValidationError

from qontinui.config import Action
from qontinui.json_executor.config_parser import ConfigParser, QontinuiConfig


def parse(**config: Any) -> QontinuiConfig:
    return ConfigParser().parse_config(
        {"version": "2.0.0", "metadata": {}, "workflows": [], **config}
    )


EXPORTED = {
    "execution": {
        "defaultTimeout": 1234,
        "defaultRetryCount": 7,
        "actionDelay": 55,
        "failureStrategy": "continue",
        "executionMode": "Mock",
        "headless": True,
        "resolution": {"width": 1, "height": 1},
    },
    "recognition": {
        "defaultThreshold": 0.66,
        "searchAlgorithm": "feature_matching",
        "multiScaleSearch": False,
        "colorSpace": "hsv",
        "edgeDetection": True,
        "ocrEnabled": True,
    },
}


def test_every_exported_setting_is_taken_over():
    config = parse(settings=EXPORTED)

    assert config.execution_settings.model_dump() == {
        "default_timeout": 1234,
        "default_retry_count": 7,
        "action_delay": 55,
        "failure_strategy": "continue",
        "execution_mode": "mock",
        "headless": True,
    }
    assert config.recognition_settings.model_dump() == {
        "default_threshold": 0.66,
        "search_algorithm": "feature_matching",
        "multi_scale_search": False,
        "color_space": "hsv",
        "edge_detection": True,
        "ocr_enabled": True,
    }


@pytest.mark.parametrize(
    "explicit", [{"failure_strategy": "stop"}, {"failureStrategy": "stop"}]
)
def test_an_explicit_setting_wins_over_the_exported_one_alone(explicit: dict[str, Any]):
    config = parse(settings=EXPORTED, execution_settings=explicit)

    assert config.execution_settings.failure_strategy == "stop"
    assert config.execution_settings.action_delay == 55


def test_only_what_the_file_has_counts_as_set():
    config = parse(
        settings={"recognition": {"colorSpace": "rgb", "defaultThreshold": None}},
        execution_settings={"action_delay": 1},
    )

    assert config.recognition_settings.model_fields_set == {"color_space"}
    assert config.execution_settings.model_fields_set == {"action_delay"}
    assert parse().recognition_settings.model_fields_set == set()


@pytest.mark.parametrize(
    "section, setting, field",
    [
        ("execution", "failureStrategy", "failure_strategy"),
        ("recognition", "searchAlgorithm", "search_algorithm"),
        ("recognition", "colorSpace", "color_space"),
    ],
)
def test_an_unknown_choice_is_refused(section: str, setting: str, field: str):
    with pytest.raises(ValidationError, match=field):
        parse(settings={section: {setting: "nonsense"}})
    with pytest.raises(ValidationError, match=setting):
        parse(**{f"{section}_settings": {setting: "nonsense"}})


@pytest.mark.parametrize(
    "strategy, warned", [("retry", True), ("pause", True), ("stop", False)]
)
def test_a_strategy_that_acts_as_stop_says_so(
    caplog: pytest.LogCaptureFixture, strategy: str, warned: bool
):
    with caplog.at_level(logging.WARNING):
        parse(settings={"execution": {"failureStrategy": strategy}})
    assert (f'"{strategy}" acts as "stop"' in caplog.text) is warned


def test_an_action_s_settings_can_stand_beside_its_config():
    beside = {"timeout": 5, "retryCount": 2, "continueOnError": True}
    action = Action.model_validate(
        {
            "id": "a",
            "type": "WAIT",
            "config": {},
            **beside,
            "execution": {"retry_count": 9},
        }
    )

    assert action.execution is not None
    assert action.execution.model_dump(exclude_none=True) == {
        "timeout": 5,
        "retry_count": 9,
        "continue_on_error": True,
    }
