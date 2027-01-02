"""Parser for Qontinui JSON configuration files."""

import base64
import hashlib
import json
import logging
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    field_validator,
    model_validator,
)
from qontinui_schemas.config.models import Category

from ..config.find_any_image import find_any_image_as_find
from ..config.models.nesting import ActionIndex
from ..config.schema import Workflow
from ..scheduling.schedule_config import ScheduleConfig
from .constants import DEFAULT_SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {"png", "jpg", "jpeg", "bmp", "gif", "webp", "tif", "tiff"}


class ImageAsset(BaseModel):
    """Represents an image asset from the configuration with storage and verification.

    ImageAsset stores image data in base64 format from the configuration file and
    provides utilities for saving to disk and verifying data integrity. Image assets
    are created from StateImage patterns and used throughout the automation system
    for visual recognition.

    The image data lifecycle:
    1. Images captured in Qontinui Web (screenshot tool or upload)
    2. Encoded as base64 and stored in JSON configuration
    3. Loaded as ImageAsset objects during configuration parsing
    4. Saved to temporary files for OpenCV template matching
    5. Cached for efficient reuse during automation execution

    Attributes:
        id: Unique identifier for this image asset.
        name: Filename including extension (e.g., "login_button.png").
        data: Base64-encoded image data string.
        format: Image format (e.g., "png", "jpg", "bmp").
        width: Image width in pixels.
        height: Image height in pixels.
        hash: SHA256 hash of the image data for integrity verification.
        file_path: Path to the saved image file on disk (set after save_to_file).

    Example:
        >>> image = ImageAsset(
        ...     id="img_001",
        ...     name="button.png",
        ...     data="iVBORw0KGgoAAAANSUhEUgAA...",
        ...     format="png",
        ...     width=100,
        ...     height=50,
        ...     hash="a3f5d..."
        ... )
        >>> image.save_to_file(Path("/tmp/qontinui_images"))
        >>> image.verify_hash()  # True if data is intact

    Note:
        - Images are automatically saved to temporary directory during execution
        - Hash verification ensures images weren't corrupted during transfer
        - Base64 encoding increases JSON file size by ~33%

    See Also:
        :class:`StateImage`: References ImageAssets for state identification
        :class:`Pattern`: Contains image data that becomes ImageAssets
    """

    id: str
    name: str
    data: str  # base64 encoded
    format: str = "png"
    width: int = 0
    height: int = 0
    hash: str = ""

    model_config = {"populate_by_name": True}

    _file_path: str | None = PrivateAttr(default=None)

    @property
    def file_path(self) -> str | None:
        """The file that save_to_file() wrote. A configuration cannot name one."""
        return self._file_path

    def save_to_file(self, directory: Path) -> str:
        """Save base64 image data to a file on disk.

        The file is named by a hash of the image ID: names are not unique, and
        neither they nor IDs are safe path parts. file_path gives it from then on.

        Args:
            directory: Target directory path where image should be saved.

        Returns:
            str: Full path to the saved image file.

        Example:
            >>> image.save_to_file(Path("/tmp/qontinui_images"))
            '/tmp/qontinui_images/9f86d081....png'
        """
        image_data = base64.b64decode(self.data)
        suffix = self.format.lower()
        if suffix not in _IMAGE_SUFFIXES:
            suffix = "png"
        stem = hashlib.sha256(self.id.encode()).hexdigest()
        file_path = directory / f"{stem}.{suffix}"
        file_path.write_bytes(image_data)
        self._file_path = str(file_path)
        return self._file_path

    def verify_hash(self) -> bool:
        """Verify image data integrity using SHA256 hash.

        Calculates SHA256 hash of the current image data and compares it against
        the stored hash. Used to detect corruption during file transfer or storage.

        Returns:
            bool: True if calculated hash matches stored hash, False otherwise.

        Example:
            >>> if not image.verify_hash():
            ...     print("Image data corrupted!")
        """
        calculated_hash = hashlib.sha256(self.data.encode()).hexdigest()
        return calculated_hash == self.hash


class SearchRegion(BaseModel):
    """Rectangular region that limits image search area.

    SearchRegion defines a rectangular area on screen where image template matching
    should be performed. Using search regions significantly improves performance and
    accuracy by limiting searches to relevant screen areas and preventing false matches
    in other parts of the screen.

    Search regions are especially useful for:
    - Focusing on specific UI sections (sidebars, toolbars, content areas)
    - Avoiding ambiguous matches when similar elements appear multiple times
    - Improving performance by reducing search area
    - Handling multi-monitor setups by restricting to specific monitors

    Attributes:
        id: Unique identifier for this search region.
        name: Human-readable name (e.g., "left_sidebar", "toolbar_region").
        x: X coordinate of top-left corner in pixels, see the note.
        y: Y coordinate of top-left corner in pixels, see the note.
        width: Region width in pixels.
        height: Region height in pixels.

    Example:
        >>> sidebar_region = SearchRegion(
        ...     id="sidebar_01",
        ...     name="Left Sidebar",
        ...     x=0,
        ...     y=0,
        ...     width=250,
        ...     height=1080
        ... )
        >>> # Use in StateImage to limit where button can be found
        >>> button_image = StateImage(
        ...     id="save_btn",
        ...     name="Save Button",
        ...     patterns=[pattern],
        ...     search_regions=[sidebar_region]
        ... )

    Note:
        - Coordinates are relative to the first monitor of the StateImage the region
          belongs to, and absolute screen positions if it names none
        - A region with a reference_image_id is the rectangle where the StateImage with
          that ID is found, and its own x, y, width and height mean nothing. If that
          one is not on screen, is linked back to this one or does not exist, the
          region has no place. The search then cannot tell that the image is absent
        - Region must be within screen bounds
        - Empty search_regions list means search entire screen
        - Multiple search regions can be defined per image

    See Also:
        :class:`StateImage`: Uses SearchRegions to limit image matching
        :class:`Pattern`: Can also have search_regions for pattern-specific limits
        :class:`StateRegion`: Similar concept but at state level
    """

    id: str
    name: str
    x: int
    y: int
    width: int
    height: int
    reference_image_id: str | None = Field(default=None, alias="referenceImageId")

    model_config = {"populate_by_name": True}


class Pattern(BaseModel):
    """Image pattern with optional mask for template matching.

    Pattern represents a single image template used for visual recognition. Each
    StateImage can contain multiple patterns representing different variations of
    the same UI element (e.g., button in light/dark theme, different languages,
    hover states).

    Patterns support optional masks that define which pixels should be considered
    during template matching. Masks enable matching on partial images or ignoring
    dynamic content within an otherwise static element.

    Template Matching Process:
    1. Pattern image is compared against screen regions using OpenCV
    2. If mask is provided, only non-transparent mask pixels are compared
    3. Similarity score (0.0-1.0) is calculated based on pixel correlation
    4. Match succeeds if score exceeds the pattern's similarity, or without one
       the StateImage's threshold

    Design Decision - Optional Mask Field:
    ----------------------------------------
    The mask field is Optional[str] in the config schema but becomes required
    (np.ndarray) in the runtime Pattern model (model/element/pattern.py). This is
    an intentional design choice:

    RATIONALE:
    - Config files are user-facing; most patterns don't need masks (98% use case)
    - Including full white masks for every pattern would add 1-2KB × pattern_count
    - A project with 50 patterns would bloat by 50-100KB with redundant data
    - Clear semantics: no mask = match entire image, explicit mask = selective matching

    IMPLEMENTATION:
    - VisionActionExecutor creates full masks (np.ones) at runtime when mask=None
    - TemplateMatcher handles both masked and unmasked matching transparently
    - Runtime Pattern model always has a mask (required field), simplifying logic

    This approach keeps configs lean while ensuring uniform runtime behavior.
    See: action_executors/vision.py::_build_pattern_from_config()

    Attributes:
        id: Unique identifier for this pattern.
        name: Human-readable name (e.g., "button_normal", "button_hover").
        image_id: Reference to an ImageAsset ID in the config.images array.
        similarity: Minimum similarity (0.0-1.0) for navigation and FIND_STATE to see
            this pattern. When None, the StateImage's threshold applies.
        mask: Optional base64-encoded mask image. White pixels (255) indicate areas
            to match, black pixels (0) are ignored. Useful for matching partial elements
            or ignoring dynamic text within buttons. When None, the entire image is matched.
        search_regions: List of SearchRegion objects limiting where to search for this pattern.
        fixed: If True, pattern represents a fixed screen element that doesn't move.
            Enables optimizations for static UI elements.

    Example:
        >>> # Pattern for button without mask (matches entire image)
        >>> button_pattern = Pattern(
        ...     id="login_btn_pattern",
        ...     name="Login Button",
        ...     image_id="img_login_button"
        ... )
        >>>
        >>> # Pattern with mask to ignore button text
        >>> dynamic_button = Pattern(
        ...     id="btn_with_text",
        ...     name="Button (ignore text)",
        ...     image_id="img_dynamic_button",
        ...     mask="data:image/png;base64,iVBORw0KGgo..."  # Mask out text area
        ... )

    Note:
        - Multiple patterns per StateImage enable matching across themes/resolutions
        - Masks must match pattern dimensions
        - Smaller patterns (cropped to essential features) perform better
        - PNG format recommended for lossless quality

    See Also:
        :class:`StateImage`: Container for patterns used in state identification
        :class:`SearchRegion`: Limits where patterns are searched
        :class:`ImageAsset`: Processed pattern data saved to disk
    """

    id: str = ""
    name: str = ""
    image_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("imageId", "image"),
        serialization_alias="imageId",
    )  # Reference to image in images array
    similarity: float | None = None  # Overrides the StateImage's threshold
    mask: str | None = None  # Optional mask data (None = match entire image)
    search_regions: list[SearchRegion] = Field(
        default_factory=list, alias="searchRegions"
    )
    fixed: bool = False

    model_config = {"populate_by_name": True}


class MatchSettingsConfig(BaseModel):
    """Per-target cascade detection settings (JSON config representation).

    Maps to ``MatchSettings`` from ``find.backends.cascade`` at runtime.

    Example JSON::

        {
            "matchSettings": {
                "preferredBackend": "feature",
                "minConfidence": 0.7,
                "maxBackends": 3
            }
        }
    """

    preferred_backend: str | None = Field(default=None, alias="preferredBackend")
    min_confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, alias="minConfidence"
    )
    max_backends: int = Field(default=5, alias="maxBackends")
    search_region: list[int] | None = Field(default=None, alias="searchRegion")

    model_config = {"populate_by_name": True}

    def to_match_settings(self) -> Any:
        """Convert to runtime MatchSettings object."""
        from ..find.backends.cascade import MatchSettings

        region = None
        if self.search_region and len(self.search_region) == 4:
            region = (
                self.search_region[0],
                self.search_region[1],
                self.search_region[2],
                self.search_region[3],
            )

        return MatchSettings(
            preferred_backend=self.preferred_backend,
            min_confidence=self.min_confidence,
            max_backends=self.max_backends,
            search_region=region,
        )


class StateImage(BaseModel):
    """Image reference for state identification and visual recognition.

    StateImage represents a visual element used to identify when a state is active
    or to locate targets for actions. Images are matched using template matching
    with configurable similarity thresholds.

    State identification works by checking if all required StateImages are visible
    on screen. Optional images (required=False) can be present but aren't necessary
    for state activation.

    Attributes:
        id: Unique identifier for this state image.
        name: Human-readable name (e.g., "login_button", "dialog_title").
        patterns: List of Pattern objects containing actual image data and masks.
            Multiple patterns allow matching different variations of the same element.
        threshold: Similarity threshold for template matching (0.0-1.0).
            Higher values require closer matches. None if not set: the project's
            similarity is used then.
        required: If True, this image must be visible for the state to be considered active.
            If False, image is optional and used only when explicitly targeted by actions.
        shared: If True, this image can appear in multiple states (e.g., common toolbar).
            Shared images alone don't uniquely identify a state.
        source: Source description for this image (e.g., "login_screen_v2.1").
        search_regions: List of SearchRegion objects defining where to look for this image.
            If empty, searches the entire screen.

    Example:
        >>> login_button = StateImage(
        ...     id="login_btn",
        ...     name="Login Button",
        ...     patterns=[button_pattern],
        ...     threshold=0.9,
        ...     required=True
        ... )

    Note:
        - At least one pattern is required
        - Threshold values typically range from 0.7 (fuzzy) to 0.95 (exact)
        - Multiple patterns enable matching across different themes or resolutions

    See Also:
        :class:`Pattern`: Actual image data within a StateImage
        :class:`SearchRegion`: Defines where to search for an image
        :class:`State`: Container for StateImages used in state identification
    """

    id: str = ""
    name: str = ""
    patterns: list[Pattern] = Field(default_factory=list)
    threshold: float | None = None
    required: bool = True
    shared: bool = False
    source: str = ""
    search_regions: list[SearchRegion] = Field(
        default_factory=list, alias="searchRegions"
    )
    monitors: list[int] = Field(default_factory=list)

    # Cascade detection overrides (optional)
    match_settings: MatchSettingsConfig | None = Field(
        default=None, alias="matchSettings"
    )

    model_config = {"populate_by_name": True}


class PositionInImage(BaseModel):
    """Point of an image, as fractions of its size from the top left corner.

    A file gives both fractions, or none for the centre.
    """

    percent_w: float = Field(default=0.5, ge=0.0, le=1.0, alias="percentW")
    percent_h: float = Field(default=0.5, ge=0.0, le=1.0, alias="percentH")

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _refuse_half(self) -> Self:
        if len(self.model_fields_set) == 1:
            raise ValueError("percentW and percentH are only valid together")
        return self


class StatePlace(BaseModel):
    """What a region and a location of a state have in common.

    Attributes:
        id: Unique identifier.
        name: Human-readable name.
        fixed: If True, the place is where it was drawn, whatever else is set.
        reference_image_id: StateImage that the place is linked to. It is then where that
            image is found, and not where it was drawn.
        position: Which point of the linked image the place is at, the centre by default.
        offset_x: Pixels from there to the right, for a linked place.
        offset_y: Pixels from there down, for a linked place.
        monitors: Monitors the place is on. Its coordinates are relative to the first;
            without one they are absolute.
    """

    id: str = ""
    name: str = ""
    fixed: bool = False
    reference_image_id: str | None = Field(default=None, alias="referenceImageId")
    position: PositionInImage | None = None
    offset_x: int = Field(default=0, alias="offsetX")
    offset_y: int = Field(default=0, alias="offsetY")
    monitors: list[int] | None = None

    model_config = {"populate_by_name": True}


class StateRegion(StatePlace):
    """Rectangular region associated with a state for search or interaction.

    StateRegions define rectangular areas within a state that have special meaning,
    such as search regions for limiting image searches or interaction regions for
    targeting actions.

    One that is linked to an image has the position and size of the image that is found.

    Attributes:
        bounds: Dictionary with keys 'x', 'y', 'width', 'height' defining the rectangle.
            A file may also give the four keys beside the others, without 'bounds'.
        is_search_region: If True, this region can be used to limit image search areas.
        is_interaction_region: If True, this region defines an area for user interactions.

    Example:
        >>> sidebar_region = StateRegion(
        ...     id="sidebar",
        ...     name="Left Sidebar",
        ...     bounds={"x": 0, "y": 0, "width": 200, "height": 1080},
        ...     is_search_region=True
        ... )
    """

    bounds: dict[str, int] = Field(default_factory=dict)  # {x, y, width, height}
    is_search_region: bool = Field(default=False, alias="isSearchRegion")
    is_interaction_region: bool = Field(default=False, alias="isInteractionRegion")

    @model_validator(mode="before")
    @classmethod
    def _collect_bounds(cls, data: Any) -> Any:
        sides = ("x", "y", "width", "height")
        if isinstance(data, dict) and not data.get("bounds"):
            return {**data, "bounds": {k: data[k] for k in sides if k in data}}
        return data


class StateLocation(StatePlace):
    """Specific point location associated with a state.

    StateLocations represent precise points within a state that can be used as
    click targets, anchors for relative positioning, or verification points.

    Attributes:
        x: X coordinate of the location.
        y: Y coordinate of the location.
        anchor: If True, this location serves as a reference point for relative positioning.
        percent_w: Horizontal part of position, for a file that gives it beside the others.
        percent_h: Vertical part of it. A file gives both or none.

    Example:
        >>> button_location = StateLocation(
        ...     id="submit_btn",
        ...     name="Submit Button",
        ...     x=400,
        ...     y=500,
        ...     fixed=True
        ... )
    """

    x: int = 0
    y: int = 0
    anchor: bool = False
    percent_w: float | None = Field(default=None, ge=0.0, le=1.0, alias="percentW")
    percent_h: float | None = Field(default=None, ge=0.0, le=1.0, alias="percentH")

    @model_validator(mode="after")
    def _collect_position(self) -> Self:
        if self.percent_w is None and self.percent_h is None:
            return self
        if self.percent_w is None or self.percent_h is None:
            raise ValueError("percentW and percentH are only valid together")
        if self.position is None:
            self.position = PositionInImage(
                percent_w=self.percent_w, percent_h=self.percent_h
            )
        return self


class StateString(BaseModel):
    """Text string associated with a state for identification or input.

    StateStrings can serve multiple purposes: identifying states through text verification,
    providing input values for forms, or validating expected text content.

    Attributes:
        id: Unique identifier for this string.
        name: Human-readable name (e.g., "username_field", "welcome_message").
        value: The actual text value.
        identifier: If True, this string helps identify when the state is active.
        input_text: If True, this string should be typed into an input field.
        expected_text: If True, this string is expected to appear in the state.
        regex: If True, value is interpreted as a regular expression pattern.
        monitors: Monitors the text appears on (0-based), or None if not configured.

    Example:
        >>> welcome_msg = StateString(
        ...     id="welcome",
        ...     name="Welcome Message",
        ...     value="Welcome back",
        ...     expected_text=True
        ... )
    """

    id: str = ""
    name: str = ""
    value: str = ""
    identifier: bool = False
    input_text: bool = Field(default=False, alias="inputText")
    expected_text: bool = Field(default=False, alias="expectedText")
    regex: bool = Field(default=False, alias="regexPattern")
    monitors: list[int] | None = None

    model_config = {"populate_by_name": True}


class State(BaseModel):
    """Represents a state in the automation state machine.

    A State represents a distinct screen, dialog, or condition in your application.
    States are identified by visual elements (images) and can contain regions,
    locations, and strings for interaction and verification.

    In model-based automation, states form the nodes of a state machine graph.
    The automation system navigates between states using transitions and identifies
    the current state by matching identifying images on screen.

    Attributes:
        id: Unique identifier for the state.
        name: Human-readable name (e.g., "Login Screen", "Dashboard").
        description: Detailed description of what this state represents.
        identifying_images: List of StateImage objects used to identify when this state is active.
            At least one required image must be visible for the state to be considered active.
        state_regions: List of rectangular regions associated with this state (e.g., buttons, forms).
        state_locations: List of specific points associated with this state (e.g., click targets).
        state_strings: List of text strings associated with this state (e.g., labels, input values).
        position: Visual position of state in the state diagram (x, y coordinates).
        is_initial: If True, this is the starting state for automation execution.

    Example:
        >>> login_state = State(
        ...     id="login",
        ...     name="Login Screen",
        ...     description="Application login page",
        ...     identifying_images=[login_image],
        ...     is_initial=True
        ... )

    Note:
        - Multiple states can have is_initial=True for parallel starting states
        - States are identified visually, not by hardcoded positions
        - Multiple states can be active simultaneously (parallel states)

    See Also:
        :class:`StateImage`: Visual elements for state identification
        :class:`OutgoingTransition`: Transitions from this state to others
    """

    id: str
    name: str
    description: str = ""
    identifying_images: list[StateImage] = Field(
        default_factory=list, alias="stateImages"
    )
    state_regions: list[StateRegion] = Field(default_factory=list, alias="regions")
    state_locations: list[StateLocation] = Field(
        default_factory=list, alias="locations"
    )
    state_strings: list[StateString] = Field(default_factory=list, alias="strings")
    position: dict[str, int] = Field(default_factory=dict)
    is_initial: bool = Field(default=False, alias="isInitial")
    outgoing_transitions: list["OutgoingTransition"] = Field(default_factory=list)
    incoming_transitions: list["IncomingTransition"] = Field(default_factory=list)

    model_config = {"populate_by_name": True}

    @field_validator("position", mode="before")
    @classmethod
    def coerce_position_to_int(cls, v: dict) -> dict[str, int]:
        """Coerce position values to integers (frontend may send floats)."""
        if isinstance(v, dict):
            return {k: int(val) for k, val in v.items()}
        return v


class Transition(BaseModel):
    """Base class for state machine transitions.

    Transitions define how automation moves between states. Each transition can
    execute one or more workflows (sequences of actions) and has configurable timeout
    and retry settings. Transitions are the edges in the state machine graph connecting states.

    In model-based automation, transitions represent the "paths" between states and
    define both the navigation logic (which actions to perform) and the state changes
    (which states become active/inactive).

    Attributes:
        id: Unique identifier for this transition.
        type: Transition type string. Common types:
            - "automatic": Execute immediately when conditions are met
            - "conditional": Execute only if specific conditions are satisfied
            - "manual": Require user confirmation before execution
        workflows: List of workflow IDs to execute during this transition.
            Empty list means transition performs state change only, no actions.
        timeout: Maximum time in milliseconds to wait for transition completion (default: 10000).
        retry_count: Number of retry attempts if transition fails (default: 3).

    Note:
        - Transition is typically subclassed as OutgoingTransition or IncomingTransition
        - Workflow execution happens before state changes are applied
        - Failed transitions can be retried based on retry_count

    See Also:
        :class:`OutgoingTransition`: Transition from a state to another
        :class:`IncomingTransition`: Verification transition when entering a state
        :class:`Workflow`: Sequence of actions executed during transition
    """

    id: str
    type: str
    workflows: list[str] = Field(default_factory=list)
    timeout: int = 10000
    retry_count: int = Field(default=3, alias="retryCount")

    model_config = {"populate_by_name": True}

    @model_validator(mode="before")
    @classmethod
    def validate_workflows_field(cls, data: Any) -> Any:
        """Validate that workflows field is used (not legacy processes field)."""
        from .parsers import SchemaValidator

        validator = SchemaValidator()
        return validator.validate_workflows_field(data)


class OutgoingTransition(Transition):
    """Transition from one state to another with state activation control.

    OutgoingTransition represents a directed edge in the state machine graph,
    defining the navigation from a source state to a destination state. It controls
    which states become active or inactive after the transition executes.

    When an OutgoingTransition executes:
    1. The transition's workflows (if any) are executed
    2. States in deactivate_states become inactive
    3. The to_state and the states in activate_states become active, so a state
       listed in both activate_states and deactivate_states ends up active
    4. The from_state is deactivated, unless stays_visible=True or it is one of
       the states activated in step 3

    This allows fine-grained control over parallel states during state transitions.

    Attributes:
        from_state: ID of the source state where this transition originates.
        to_state: ID of the destination state where this transition leads.
        stays_visible: If True, from_state remains active after transition (default: False).
            Use this for transitions where the origin state should stay visible
            (e.g., opening a dialog over a background screen).
        activate_states: List of additional state IDs to activate after transition.
            Useful for parallel states that should become active alongside to_state.
        deactivate_states: List of state IDs to deactivate after transition.
            Useful for explicitly closing parallel states during transition.

    Example:
        >>> # Simple transition from login to dashboard
        >>> login_transition = OutgoingTransition(
        ...     id="login_submit",
        ...     type="OutgoingTransition",
        ...     from_state="login_screen",
        ...     to_state="dashboard",
        ...     workflows=["login_workflow"]
        ... )
        >>>
        >>> # Complex transition with parallel states
        >>> open_dialog = OutgoingTransition(
        ...     id="open_settings_dialog",
        ...     type="OutgoingTransition",
        ...     from_state="dashboard",
        ...     to_state="settings_dialog",
        ...     stays_visible=True,  # Keep dashboard visible
        ...     workflows=["click_settings_button"]
        ... )

    Note:
        - By default, from_state is deactivated after transition, unless the same
          transition activates it
        - Multiple states can be active simultaneously after transition
        - State changes happen after workflow execution completes

    See Also:
        :class:`Transition`: Base transition class
        :class:`IncomingTransition`: Verification when entering a state
        :class:`State`: State nodes in the state machine
    """

    type: Literal["OutgoingTransition"] = "OutgoingTransition"
    from_state: str = Field(default="", alias="fromState")
    to_state: str = Field(default="", alias="toState")
    stays_visible: bool = Field(default=False, alias="staysVisible")
    activate_states: list[str] = Field(default_factory=list, alias="activateStates")
    deactivate_states: list[str] = Field(default_factory=list, alias="deactivateStates")


class IncomingTransition(Transition):
    """Verification transition when entering a state.

    IncomingTransition represents verification or setup actions that should be
    performed when entering a specific state. Unlike OutgoingTransition which defines
    navigation from a state, IncomingTransition defines what to verify or prepare
    when arriving at a state.

    IncomingTransitions are executed after the state is activated but before
    considering the state fully ready. They are commonly used for:
    - Verifying the state was reached successfully
    - Waiting for animations or loading screens to complete
    - Performing initialization actions needed in the new state

    Attributes:
        to_state: ID of the state this transition verifies or prepares.

    Example:
        >>> # Wait for dashboard to fully load
        >>> dashboard_verification = IncomingTransition(
        ...     id="dashboard_load_wait",
        ...     type="IncomingTransition",
        ...     to_state="dashboard",
        ...     workflows=["wait_for_dashboard_load"]
        ... )
        >>>
        >>> # Verify error dialog appeared
        >>> error_check = IncomingTransition(
        ...     id="verify_error_dialog",
        ...     type="IncomingTransition",
        ...     to_state="error_dialog",
        ...     workflows=["check_error_message"]
        ... )

    Note:
        - IncomingTransitions execute after state activation
        - They don't change active states, only verify or prepare
        - Useful for ensuring state is fully loaded before continuing

    See Also:
        :class:`Transition`: Base transition class
        :class:`OutgoingTransition`: Transition from a state to another
        :class:`State`: State nodes in the state machine
    """

    type: Literal["IncomingTransition"] = "IncomingTransition"
    to_state: str = Field(default="", alias="toState")


class ConfigurationSettings(BaseModel):
    """A section of settings that hold for the whole configuration.

    The web app exports it under "settings"; it is read from there setting by
    setting. A setting under the model's own name in the configuration wins.
    """

    model_config = {"populate_by_name": True}

    SECTION: ClassVar[str]

    @classmethod
    def collect(cls, data: dict[str, Any]) -> Any:
        """What a configuration, as read from its file, has for this section."""
        explicit = data.get(f"{cls.SECTION}_settings") or {}
        settings = data.get("settings")
        exported = settings.get(cls.SECTION) if isinstance(settings, dict) else None
        if not isinstance(explicit, dict) or not isinstance(exported, dict):
            return explicit
        return {**cls._by_field_name(exported), **cls._by_field_name(explicit)}

    @classmethod
    def of(cls, data: dict[str, Any]) -> Self:
        """The settings of a configuration as read from its file."""
        return cls.model_validate(cls.collect(data))

    @classmethod
    def _by_field_name(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Key values by field name instead of alias, without those that are null."""
        names = {field.alias or name: name for name, field in cls.model_fields.items()}
        return {names.get(k, k): v for k, v in values.items() if v is not None}

    def given(self, name: str) -> Any:
        """A setting, or None if the file does not have it."""
        return getattr(self, name) if name in self.model_fields_set else None


class ExecutionSettings(ConfigurationSettings):
    """Global configuration for automation execution behavior.

    ExecutionSettings controls how Qontinui executes automations including timing,
    retry behavior, failure handling, and execution mode. These settings apply to
    all actions and transitions unless overridden at the individual level.

    Attributes:
        default_timeout: Accepted, without effect: no action has a time limit of its own.
        default_retry_count: How often a failed action is tried again, one second later,
            if it has no retry count of its own. Only one whose failed attempt had no
            effect is: a search, wait or screenshot, and a mouse or TYPE action whose
            target was not found. Without this setting no action is.
        action_delay: Milliseconds to wait between two actions. Without this setting
            there is no wait.
        failure_strategy: What a run does after an action failed that has neither
            error connections nor a continueOnError of its own (default: "stop"). The
            run has failed either way.
            - "stop": End the run
            - "continue": Go on with the actions that the main connections lead to
            - "retry", "pause": Accepted with a warning, and act as "stop"
        execution_mode: Whether actions reach the real screen, mouse, keyboard and shell
            (default: "real"). With "mock" they are simulated. "screenshot" simulates them
            on stored screenshots, which only the desktop runner does.
        headless: If True, open no windows of our own while the configuration is loaded
            (default: False).

    Example:
        >>> settings = ExecutionSettings(
        ...     default_timeout=15000,  # 15 seconds
        ...     default_retry_count=5,
        ...     action_delay=200,  # 200ms between actions
        ...     failure_strategy="stop"
        ... )

    Note:
        - Individual actions can override retry_count
        - Longer delays improve reliability but slow execution
        - "continue" strategy useful for optional actions
        - Most users should keep default settings

    See Also:
        :class:`Action`: Can override retry_count per action
        :class:`RecognitionSettings`: Related image recognition configuration
    """

    default_timeout: int = Field(default=10000, alias="defaultTimeout")
    default_retry_count: int = Field(default=0, ge=0, alias="defaultRetryCount")
    action_delay: int = Field(default=0, ge=0, alias="actionDelay")
    failure_strategy: Literal["stop", "continue", "retry", "pause"] = Field(
        default="stop", alias="failureStrategy"
    )
    execution_mode: Literal["real", "mock", "screenshot"] = Field(
        default="real", alias="executionMode"
    )
    headless: bool = False

    SECTION = "execution"

    @field_validator("execution_mode", mode="before")
    @classmethod
    def _ignore_case(cls, v: Any) -> Any:
        return v.lower() if isinstance(v, str) else v

    @field_validator("failure_strategy")
    @classmethod
    def _warn_of_strategies_that_stop(cls, v: str) -> str:
        if v in ("retry", "pause"):
            logger.warning('The failure strategy "%s" acts as "stop"', v)
        return v


class RecognitionSettings(ConfigurationSettings):
    """Global configuration for image recognition and template matching.

    RecognitionSettings controls how Qontinui performs visual recognition across
    all states and actions. These settings affect accuracy, performance, and the
    types of matching algorithms used.

    Template matching is the core recognition technique, using OpenCV to compare
    pattern images against screen captures. Additional techniques like multi-scale
    search and edge detection can be enabled for specific scenarios.

    Attributes:
        default_threshold: Similarity threshold (0.0-1.0) of searches for which neither
            the action, the pattern nor the StateImage has one. Without this setting
            it is QontinuiSettings.similarity_threshold.
        search_algorithm: Algorithm for image matching (default: "template_matching").
            The others are accepted with a warning, and act as "template_matching".
        multi_scale_search: If True, search for images at multiple scales/resolutions.
            Useful for resolution-independent matching but slower. Default: False.
        color_space: Color space for image comparison (default: "rgb").
            "grayscale" ignores colors. "hsv" is accepted with a warning, and acts as
            "rgb".
        edge_detection: If True, use edge detection preprocessing for matching.
            Helps with matching when lighting conditions vary. Default: False.
        ocr_enabled: Accepted, with a warning if True, and without effect: text is
            read wherever an action or condition looks for one.

    The search options of an action win over multi_scale_search, color_space and
    edge_detection.

    Example:
        >>> settings = RecognitionSettings(
        ...     default_threshold=0.85,
        ...     multi_scale_search=True,
        ...     color_space="rgb",
        ...     edge_detection=False
        ... )

    Note:
        - Higher thresholds (0.9+) reduce false positives but may miss valid matches
        - Lower thresholds (0.7-0.8) are more forgiving but may cause false matches
        - Multi-scale search significantly increases execution time
        - Grayscale matching is faster but less accurate than RGB

    See Also:
        :class:`StateImage`: Can override default_threshold per image
        :class:`Pattern`: Individual patterns used in template matching
        :class:`ExecutionSettings`: Related execution configuration
    """

    default_threshold: float = Field(
        default=DEFAULT_SIMILARITY_THRESHOLD, ge=0, le=1, alias="defaultThreshold"
    )
    search_algorithm: Literal["template_matching", "feature_matching", "ai"] = Field(
        default="template_matching", alias="searchAlgorithm"
    )
    multi_scale_search: bool = Field(default=False, alias="multiScaleSearch")
    color_space: Literal["rgb", "grayscale", "hsv"] = Field(
        default="rgb", alias="colorSpace"
    )
    edge_detection: bool = Field(default=False, alias="edgeDetection")
    ocr_enabled: bool = Field(default=False, alias="ocrEnabled")

    SECTION = "recognition"

    @field_validator("search_algorithm")
    @classmethod
    def _warn_of_other_algorithms(cls, v: str) -> str:
        if v != "template_matching":
            logger.warning('The search algorithm "%s" acts as "template_matching"', v)
        return v

    @field_validator("color_space")
    @classmethod
    def _warn_of_other_color_spaces(cls, v: str) -> str:
        if v == "hsv":
            logger.warning('The color space "hsv" acts as "rgb"')
        return v

    @field_validator("ocr_enabled")
    @classmethod
    def _warn_of_ocr(cls, v: bool) -> bool:
        if v:
            logger.warning(
                "The recognition setting ocrEnabled has no effect: text is read "
                "wherever an action or condition looks for one"
            )
        return v


def _inline_action_ids(data: Any) -> set[str]:
    """The IDs of the actions in the inline workflows of a configuration file.

    What is not as it should be is skipped: loading the transitions reports it.
    """

    def dicts(parent: Any, key: str) -> list[dict[str, Any]]:
        items = parent.get(key) if isinstance(parent, dict) else None
        return (
            [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
        )

    return {
        action["id"]
        for transition in dicts(data, "transitions")
        for workflow in dicts(transition, "inlineWorkflows")
        for action in dicts(workflow, "actions")
        if isinstance(action.get("id"), str)
    }


class QontinuiConfig(BaseModel):
    """Complete Qontinui configuration.

    Requires v2.0.0 configuration format with workflows (not processes).

    The web app exports the execution and recognition settings under "settings". They
    are read from there too, setting by setting; one under "execution_settings" or
    "recognition_settings" wins. model_fields_set of either tells which settings the
    file has.
    """

    version: str = "1.0.0"
    metadata: dict[str, Any] = Field(default_factory=dict)
    images: list[ImageAsset] = Field(default_factory=list)
    workflows: list[Workflow] = Field(default_factory=list)
    states: list[State] = Field(default_factory=list)
    categories: list[Category] = Field(default_factory=list)
    execution_settings: ExecutionSettings = Field(default_factory=ExecutionSettings)
    recognition_settings: RecognitionSettings = Field(
        default_factory=RecognitionSettings
    )
    schedules: list[ScheduleConfig] = Field(default_factory=list)
    transitions: list[
        Annotated[
            "OutgoingTransition | IncomingTransition", Field(discriminator="type")
        ]
    ] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("workflows", mode="before")
    @classmethod
    def _read_helpers(cls, v: Any) -> Any:
        """Let a "Find Any Image" helper fail when none of its images is there."""
        return [find_any_image_as_find(w) for w in v] if isinstance(v, list) else v

    @field_validator("categories", mode="before")
    @classmethod
    def normalize_categories(cls, v: Any) -> list[dict[str, Any]]:
        """Accept Category object array format only.

        NOTE: String format is NOT supported. Categories must be objects with
        {name, automationEnabled} format. Use qontinui-schemas as the source of truth.
        """
        if v is None or not isinstance(v, list):
            return []
        result = []
        for item in v:
            if isinstance(item, dict):
                result.append(item)
            elif hasattr(item, "model_dump"):
                # Already a Pydantic model
                result.append(item.model_dump())
            # String format is not supported - ignore invalid items
        return result

    @field_validator("schedules", mode="before")
    @classmethod
    def normalize_schedules(cls, v: Any) -> Any:
        """Read the schedules as the web app exports them; null means none."""
        if not isinstance(v, list):
            return [] if v is None else v
        return [ScheduleConfig.from_dict(s) if isinstance(s, dict) else s for s in v]

    # Runtime data
    image_directory: Path | None = None
    workflow_map: dict[str, Workflow] = Field(default_factory=dict)
    action_index: ActionIndex = Field(default_factory=ActionIndex, exclude=True)
    state_map: dict[str, State] = Field(default_factory=dict)
    image_map: dict[str, ImageAsset] = Field(default_factory=dict)
    schedule_map: dict[str, ScheduleConfig] = Field(default_factory=dict)

    model_config = {"populate_by_name": True, "arbitrary_types_allowed": True}

    @model_validator(mode="before")
    @classmethod
    def validate_config_version(cls, data: Any) -> Any:
        """Validate configuration format and reject legacy v1.0.0 format."""
        from .parsers import SchemaValidator

        if isinstance(data, dict):
            validator = SchemaValidator()
            validator.validate(data)

        return data

    @model_validator(mode="before")
    @classmethod
    def _collect_settings(cls, data: Any) -> Any:
        """Take over the settings that the web app exports under "settings"."""
        if not isinstance(data, dict) or not isinstance(data.get("settings"), dict):
            return data
        return {
            **data,
            "execution_settings": ExecutionSettings.collect(data),
            "recognition_settings": RecognitionSettings.collect(data),
        }

    @model_validator(mode="wrap")
    @classmethod
    def _refuse_child_cycles(
        cls, data: Any, handler: ModelWrapValidatorHandler[Self]
    ) -> Self:
        """A control-flow action finds its children in other workflows too.

        Those that transitions define inline are only added once navigation has loaded
        them. Until then only the cycles that they cannot undo are refused.
        """
        config = handler(data)
        if isinstance(data, QontinuiConfig):
            return config  # Checked when it was parsed
        config.action_index.refuse_child_cycles(_inline_action_ids(data))
        return config

    def model_post_init(self, __context: Any) -> None:
        """Build lookup maps for efficient access."""
        from .parsers import WorkflowParser

        parser = WorkflowParser()
        self.workflow_map = parser.build_workflow_map(self.workflows)
        # Control-flow executors resolve nested action references (then/else/loop
        # body) in it
        self.action_index = ActionIndex(self.workflow_map.values())
        self.state_map = {s.id: s for s in self.states}
        self.schedule_map = {s.id: s for s in self.schedules}
        # Images only: a StateImage has several, one per pattern, so no single
        # image can stand for its ID.
        self.image_map = {image.id: image for image in self.images}


def read_config_file(file_path: str) -> dict[str, Any]:
    """Read a configuration file; .yaml and .yml are YAML, all else is JSON."""
    with open(file_path) as f:
        if Path(file_path).suffix in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(f)
        else:
            data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{file_path} holds no configuration object")
    return data


class ConfigParser:
    """Parser for Qontinui JSON configuration files.

    ConfigParser is a facade that delegates to specialized parser components:
    - SchemaValidator: Validates configuration format
    - TransitionParser: Parses and assigns transitions to states
    - ImageAssetManager: Saves images to temporary files

    Uses Pydantic validation for clean, declarative parsing.
    Requires v2.0.0 configuration format.

    Example:
        >>> parser = ConfigParser()
        >>> config = parser.parse_file("automation.json")
        >>> # ... use config ...
        >>> parser.cleanup()  # Clean up temp files
    """

    def __init__(self) -> None:
        """Initialize parser with specialized components."""
        from .parsers import ImageAssetManager, SchemaValidator, TransitionParser

        self.validator = SchemaValidator()
        self.transition_parser = TransitionParser()
        self.image_manager = ImageAssetManager()

    def parse_file(self, file_path: str) -> QontinuiConfig:
        """Parse a JSON or YAML configuration file.

        Args:
            file_path: Path to the configuration file; .yaml and .yml are YAML.

        Returns:
            Parsed and validated QontinuiConfig object.
        """
        return self.parse_config(read_config_file(file_path))

    def parse_json(self, json_str: str) -> QontinuiConfig:
        """Parse JSON configuration from string.

        Args:
            json_str: JSON configuration string.

        Returns:
            Parsed and validated QontinuiConfig object.
        """
        data = json.loads(json_str)
        return self.parse_config(data)

    def parse_config(self, data: dict[str, Any]) -> QontinuiConfig:
        """Parse configuration dictionary into QontinuiConfig object.

        Requires v2.0.0 configuration format with workflows.
        Uses Pydantic's model_validate() for clean, declarative parsing.

        Args:
            data: Configuration dictionary from JSON.

        Returns:
            Parsed and validated QontinuiConfig object.

        Raises:
            ValueError: If configuration format is invalid or uses legacy v1.0.0.
        """
        # Validate configuration format
        self.validator.validate(data)

        # Parse transitions separately to assign them to states
        transitions_data = data.get("transitions", [])

        # Use Pydantic validation directly
        config = QontinuiConfig.model_validate(data)

        # Assign transitions to their respective states
        self.transition_parser.parse_and_assign_transitions(config, transitions_data)

        # Save images to temporary files
        self.image_manager.save_images(config)

        return config

    def cleanup(self):
        """Clean up temporary files.

        Removes temporary directory and all saved images.
        Should be called when automation execution completes.
        """
        self.image_manager.cleanup()
