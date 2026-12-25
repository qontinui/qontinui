"""Keyboard action executor for the command pattern refactoring.

This module handles all keyboard-related actions: KEY_DOWN, KEY_UP, KEY_PRESS, and TYPE.
"""

import logging
import time
from typing import Any, TypeVar, cast

from ..config.schema import (
    Action,
    KeyDownActionConfig,
    KeyPressActionConfig,
    KeyUpActionConfig,
    TypeActionConfig,
)
from ..exceptions import ActionExecutionError
from .base import ActionExecutorBase
from .registry import register_executor

logger = logging.getLogger(__name__)

KeyConfigT = TypeVar(
    "KeyConfigT",
    bound=KeyDownActionConfig | KeyUpActionConfig | KeyPressActionConfig,
)

#: The modifier key names the HAL keyboard knows, for releaseModifiersFirst.
MODIFIER_KEY_NAMES = frozenset(
    f"{name}{side}"
    for name in ("alt", "option", "shift", "ctrl", "win")
    for side in ("", "left", "right")
) | {"control", "cmd", "command"}


@register_executor
class KeyboardActionExecutor(ActionExecutorBase):
    """Executor for keyboard actions.

    Handles:
        - KEY_DOWN: Press and hold key(s), with optional modifiers
        - KEY_UP: Release key(s)
        - KEY_PRESS: Press and release key(s), with optional modifiers and timing
        - TYPE: Type text string with optional variable resolution

    Example:
        context = ExecutionContext(...)
        executor = KeyboardActionExecutor(context)

        # Press and hold Ctrl
        action = Action(type="KEY_DOWN", config={"keys": ["ctrl"]})
        executor.execute(action, KeyDownActionConfig(keys=["ctrl"]))

        # Type text
        action = Action(type="TYPE", config={"text": "Hello World"})
        executor.execute(action, TypeActionConfig(text="Hello World"))
    """

    def get_supported_action_types(self) -> list[str]:
        """Get list of keyboard action types this executor handles.

        Returns:
            List containing: KEY_DOWN, KEY_UP, KEY_PRESS, TYPE
        """
        return ["KEY_DOWN", "KEY_UP", "KEY_PRESS", "TYPE"]

    async def execute(self, action: Action, typed_config: Any) -> bool:
        """Execute a keyboard action with validated configuration.

        Args:
            action: Pydantic Action model with type, config, etc.
            typed_config: Type-specific validated configuration object

        Returns:
            True if action succeeded, False otherwise

        Raises:
            ActionExecutionError: If action execution fails critically
        """
        action_type = action.type

        try:
            if action_type == "KEY_DOWN":
                return self._execute_key_down(action, typed_config)
            elif action_type == "KEY_UP":
                return self._execute_key_up(action, typed_config)
            elif action_type == "KEY_PRESS":
                return self._execute_key_press(action, typed_config)
            elif action_type == "TYPE":
                return await self._execute_type(action, typed_config)
            else:
                raise ActionExecutionError(
                    action_type=action_type,
                    reason=f"Unsupported action type: {action_type}",
                )

        except ActionExecutionError:
            # Re-raise our own exceptions
            raise
        except Exception as e:
            logger.error(
                f"Unexpected error executing {action_type}: {e}", exc_info=True
            )
            raise ActionExecutionError(
                action_type=action_type,
                reason=f"Unexpected error: {e}",
            ) from e

    def _execute_key_down(
        self, action: Action, typed_config: KeyDownActionConfig | None
    ) -> bool:
        """Execute KEY_DOWN action - press and hold key(s).

        Presses the modifiers, then the keys, in the order given. They remain
        pressed until KEY_UP is called; KEY_UP has no modifiers of its own, so
        a modifier held here is released by naming it in KEY_UP's keys. Names
        are used as given, unlike KEY_PRESS's letters, so that KEY_UP releases
        the same key: name a letter in lower case to hold it with a modifier.

        If a press fails, everything this action put down is released.

        Args:
            action: Action model
            typed_config: Validated KeyDownActionConfig

        Returns:
            True if every key was pressed, False if a press failed

        Raises:
            ActionExecutionError: If no key is given
        """
        config = self._key_config(action, typed_config, KeyDownActionConfig)
        modifiers = config.modifiers or []
        details = {"keys": config.keys, "modifiers": modifiers}

        held: list[str] = []
        pressed = False
        try:
            try:
                for key in [*modifiers, *config.keys]:
                    self._hold(key, held)
                pressed = True
            finally:
                if not pressed:
                    self._release_in_reverse(held)
        except Exception as e:
            logger.error(f"Failed to press down {details}: {e}")
            self._emit_action_failure(action, str(e), details)
            return False

        logger.info(f"Pressed down {details}")
        self._emit_action_success(action, details)
        return True

    def _execute_key_up(
        self, action: Action, typed_config: KeyUpActionConfig | None
    ) -> bool:
        """Execute KEY_UP action - release key(s).

        Releases the keys in the order given, or with releaseModifiersFirst the
        modifiers among them before the rest. A key that fails to release does
        not stop the others from being released.

        Args:
            action: Action model
            typed_config: Validated KeyUpActionConfig

        Returns:
            True if every key was released, False if a release failed

        Raises:
            ActionExecutionError: If no key is given
        """
        config = self._key_config(action, typed_config, KeyUpActionConfig)
        keys = config.keys
        if config.release_modifiers_first:
            keys = sorted(keys, key=lambda k: k.lower() not in MODIFIER_KEY_NAMES)
        details = {"keys": keys}

        error = self._release_all(keys)
        if error is not None:
            logger.error(f"Failed to release {details}: {error}")
            self._emit_action_failure(action, str(error), details)
            return False

        logger.info(f"Released {details}")
        self._emit_action_success(action, details)
        return True

    def _execute_key_press(
        self, action: Action, typed_config: KeyPressActionConfig | None
    ) -> bool:
        """Execute KEY_PRESS action - press and release key(s).

        Holds the modifiers down while each key in turn is pressed, held for
        holdDuration and released, with pauseBetweenKeys between one key and
        the next (both in milliseconds). Whatever fails, no key is left down.

        Args:
            action: Action model
            typed_config: Validated KeyPressActionConfig

        Returns:
            True if every key was pressed and released, False otherwise

        Raises:
            ActionExecutionError: If no key is given, or a duration is negative
        """
        config = self._key_config(action, typed_config, KeyPressActionConfig)
        modifiers = config.modifiers or []
        hold_ms = config.hold_duration or 0
        pause_ms = config.pause_between_keys or 0
        if hold_ms < 0 or pause_ms < 0:
            raise ActionExecutionError(
                action_type=action.type,
                reason="holdDuration and pauseBetweenKeys must not be negative",
            )

        keys = config.keys
        if modifiers:
            # With a modifier a letter names its key: Ctrl with "S" is ctrl+s.
            # On Windows pynput sends a capital as a character, not as a key.
            keys = [k.lower() if len(k) == 1 and k.isascii() else k for k in keys]
        details = {"keys": keys, "modifiers": modifiers}

        held: list[str] = []
        try:
            try:
                for modifier in modifiers:
                    self._hold(modifier, held)
                for index, key in enumerate(keys):
                    if index > 0 and pause_ms:
                        self.context.time.wait(pause_ms / 1000.0)
                    if hold_ms:
                        self._hold(key, held)
                        self.context.time.wait(hold_ms / 1000.0)
                        self._require(self.context.keyboard.up(key), "release", key)
                        held.pop()
                    else:
                        self._require(self.context.keyboard.press(key), "press", key)
            finally:
                release_error = self._release_in_reverse(held)
            if release_error is not None:
                raise release_error
        except Exception as e:
            logger.error(f"Failed to press {details}: {e}")
            self._emit_action_failure(action, str(e), details)
            return False

        logger.info(f"Pressed and released {details}")
        self._emit_action_success(action, details)
        return True

    def _key_config(
        self, action: Action, typed_config: KeyConfigT | None, model: type[KeyConfigT]
    ) -> KeyConfigT:
        """Get the action's key configuration, refusing one that names no key.

        Falls back to action.config, where a single 'key' may stand for 'keys',
        when there is no typed configuration or it has no keys.

        Raises:
            ActionExecutionError: If there are no keys, or a key name is empty
        """
        if typed_config is not None and typed_config.keys:
            config = typed_config
        else:
            raw = dict(action.config)
            if not raw.get("keys"):
                raw["keys"] = [raw["key"]] if raw.get("key") else []
            config = cast(KeyConfigT, model.model_validate(raw))

        names = [*config.keys, *(getattr(config, "modifiers", None) or [])]
        if not config.keys or not all(names):
            reason = (
                "An empty key name was given"
                if config.keys
                else "Missing required parameter 'keys'"
            )
            logger.error(f"{action.type}: {reason}")
            raise ActionExecutionError(action_type=action.type, reason=reason)
        return config

    def _hold(self, key: str, held: list[str]) -> None:
        """Press ``key`` down, noting it in ``held`` before the press.

        A press that raises may have reached the system first, so the caller
        has to release that key too.
        """
        held.append(key)
        self._require(self.context.keyboard.down(key), "press", key)

    def _release_in_reverse(self, held: list[str]) -> Exception | None:
        """Release ``held``, last pressed first. Returns the first error."""
        return self._release_all(held[::-1])

    def _release_all(self, keys: list[str]) -> Exception | None:
        """Release every key, whichever of them fail. Returns the first error.

        An interrupt during one release is raised once every key was attempted.
        """
        first_error: Exception | None = None
        interrupt: BaseException | None = None
        for key in keys:
            try:
                self._require(self.context.keyboard.up(key), "release", key)
            except Exception as e:
                logger.warning(f"Releasing key '{key}' failed: {e}")
                first_error = first_error or e
            except BaseException as e:
                interrupt = e
        if interrupt is not None:
            raise interrupt
        return first_error

    @staticmethod
    def _require(ok: bool, operation: str, key: str) -> None:
        """Raise if the keyboard reported that ``operation`` did not succeed."""
        if not ok:
            raise RuntimeError(f"The keyboard did not {operation} '{key}'")

    async def _execute_type(
        self, action: Action, typed_config: TypeActionConfig | None
    ) -> bool:
        """Execute TYPE action with variable resolution and state string lookup.

        Supports:
        - Direct text: {"text": "Hello World"}
        - Variable resolution: Variables from context are automatically resolved
        - State strings: {"textSource": {"stateId": "...", "stringIds": [...]}}

        Args:
            action: Action model
            typed_config: Validated TypeActionConfig

        Returns:
            True if text was typed successfully

        Raises:
            ActionExecutionError: If no text source provided
        """
        logger.debug("Executing TYPE action")

        if not typed_config:
            error_msg = "TYPE action requires valid TypeActionConfig"
            logger.error(error_msg)
            raise ActionExecutionError(
                action_type="TYPE",
                reason="Missing or invalid configuration",
            )

        text = ""

        # Get text directly or from text_source
        if typed_config.text:
            text = typed_config.text
            logger.debug(f"Using direct text: '{text}'")

        elif typed_config.text_source:
            # Get text from state string
            state_id = typed_config.text_source.state_id
            string_ids = typed_config.text_source.string_ids

            logger.debug(
                f"Looking for state string: state_id={state_id}, string_ids={string_ids}"
            )

            if state_id and string_ids:
                # Access state_map through context.config
                state_map = getattr(self.context.config, "state_map", {})

                if state_id in state_map:
                    state = state_map[state_id]
                    state_strings = getattr(state, "state_strings", [])
                    logger.debug(
                        f"State strings in '{state_id}': {[(s.id, s.value) for s in state_strings]}"
                    )

                    # Find the string in the state
                    for state_string in state_strings:
                        if state_string.id in string_ids:
                            text = state_string.value
                            logger.debug(f"Found matching string: '{text}'")
                            break

                    if not text:
                        error_msg = f"No matching string found for IDs: {string_ids}"
                        logger.error(error_msg)
                        self._emit_action_failure(action, error_msg)
                        return False
                else:
                    error_msg = f"State '{state_id}' not found"
                    logger.error(error_msg)
                    self._emit_action_failure(action, error_msg)
                    return False
            else:
                error_msg = "text_source requires both state_id and string_ids"
                logger.error(error_msg)
                self._emit_action_failure(action, error_msg)
                return False

        # Resolve variables in text if variable context is available
        if text and self.context.variable_context:
            try:
                # Variables in the format ${varName} are automatically resolved
                # by the variable context if the text contains them
                import re

                var_pattern = r"\$\{([^}]+)\}"
                matches = re.findall(var_pattern, text)

                for var_name in matches:
                    var_value = self.context.variable_context.get(var_name)
                    if var_value is not None:
                        text = text.replace(f"${{{var_name}}}", str(var_value))
                        logger.debug(f"Resolved variable '{var_name}' to '{var_value}'")
                    else:
                        logger.warning(f"Variable '{var_name}' not found in context")

            except Exception as e:
                logger.warning(f"Error resolving variables: {e}")
                # Continue with unresolved text

        # Try accessibility-pattern type first when the last FIND came from an
        # accessibility backend (metadata contains a 'ref').
        if (
            text
            and self.context.hal_container is not None
            and self.context.last_action_result is not None
        ):
            from .accessibility_action import try_accessibility_type

            a11y_result = await try_accessibility_type(
                self.context.last_action_result,
                self.context.hal_container,
                text,
            )
            if a11y_result.handled:
                if a11y_result.wait_after_s > 0:
                    import asyncio as _asyncio

                    await _asyncio.sleep(a11y_result.wait_after_s)
                if a11y_result.success:
                    if typed_config.press_enter:
                        logger.info("Pressing Enter key after accessibility type...")
                        self.context.keyboard.press("enter")

                    from ..reporting.events import EventType, emit_event

                    emit_event(
                        EventType.TEXT_TYPED,
                        {
                            "text": text,
                            "character_count": len(text),
                            "timestamp": time.time(),
                            "length": len(text),
                            "action_id": action.id if action.id else "unknown",
                            "success": True,
                        },
                    )
                    self._emit_action_success(
                        action, {"text": text, "length": len(text)}
                    )
                else:
                    self._emit_action_failure(
                        action, "accessibility type failed", {"text": text}
                    )
                return a11y_result.success

        # Type the text if we have it
        if text:
            try:
                self.context.keyboard.type(text)
                logger.info(f"Successfully typed: '{text}'")

                # Press Enter after typing if configured
                if typed_config.press_enter:
                    logger.info("Pressing Enter key after typing...")
                    self.context.keyboard.press("enter")
                    logger.info("Pressed Enter key")

                # Emit TEXT_TYPED event for runner/frontend
                from ..reporting.events import EventType, emit_event

                emit_event(
                    EventType.TEXT_TYPED,
                    {
                        "text": text,
                        "character_count": len(text),
                        "timestamp": time.time(),
                        "length": len(text),
                        "action_id": action.id if action.id else "unknown",
                        "success": True,
                    },
                )

                self._emit_action_success(action, {"text": text, "length": len(text)})
                return True

            except Exception as e:
                logger.error(f"Failed to type text '{text}': {e}")
                self._emit_action_failure(action, str(e), {"text": text})
                return False

        error_msg = "TYPE action failed - no text to type"
        logger.error(error_msg)
        self._emit_action_failure(action, error_msg)
        return False
