# Action Schema - Pydantic Models for Qontinui

This module provides Python Pydantic models equivalent to the TypeScript action schema in qontinui-web. These models enable type-safe validation, parsing, and access to action configurations.

## Overview

The action schema consists of:

1. **schema.py** - Pydantic models for all action types
2. **validator.py** - Validation logic and consistency checks
3. **importer.py** - JSON loading and parsing utilities
4. **__init__.py** - Convenient exports

## Quick Start

### Loading Actions from JSON

```python
from qontinui.config import load_actions_from_file, get_typed_config

# Load actions from a JSON file
actions = load_actions_from_file('actions.json')

for action in actions:
    print(f"Action: {action.name} ({action.type})")

    # Get type-safe config
    typed_config = get_typed_config(action)

    if action.type == "CLICK":
        print(f"  Clicking {typed_config.target.type}")
        print(f"  Button: {typed_config.mouse_button}")
```

### Creating Actions Programmatically

```python
from qontinui.config import (
    Action,
    ClickActionConfig,
    ImageTarget,
    SearchOptions,
    BaseActionSettings,
    ExecutionSettings,
    get_typed_config
)

# Create a CLICK action
action = Action(
    id="click-submit",
    type="CLICK",
    name="Click submit button",
    config={
        "target": {
            "type": "image",
            "imageIds": ["submit-button"],
            "searchOptions": {
                "similarity": 0.95
            }
        },
        "numberOfClicks": 1,
        "mouseButton": "LEFT"
    },
    base=BaseActionSettings(
        pause_before_begin=500,
        pause_after_end=1000
    ),
    execution=ExecutionSettings(
        timeout=10000,
        retry_count=3
    )
)

# Get typed config
typed_config = get_typed_config(action)
print(f"Target: {typed_config.target.image_ids}")
```

### Validating Actions

```python
from qontinui.config import validate_action, ActionValidationError

action_data = {
    "id": "test-1",
    "type": "CLICK",
    "config": {
        "target": {
            "type": "image",
            "imageIds": ["button"]
        }
    }
}

try:
    action = validate_action(action_data)
    print("Action is valid!")
except ActionValidationError as e:
    print(f"Validation failed: {e}")
```

## Action Types

### Mouse Actions

- **CLICK** - Click on a target
- **DOUBLE_CLICK** - Double click on a target
- **RIGHT_CLICK** - Right click on a target
- **MOUSE_MOVE** - Move mouse to a location
- **MOUSE_DOWN** - Press mouse button down
- **MOUSE_UP** - Release mouse button
- **DRAG** - Drag from one location to another
- **SCROLL** - Scroll in a direction

### Keyboard Actions

- **TYPE** - Type text
- **KEY_PRESS** - Press and release a key
- **KEY_DOWN** - Press key down (without releasing)
- **KEY_UP** - Release key
- **HOTKEY** - Press a hotkey combination

### Find Actions

- **FIND** - Search for a target on screen
- **FIND_STATE_IMAGE** - Find images of a state, as a FIND of a `stateImage` target does.
  A `stateId` that is not configured, or an ID in `imageIds` that is no image of that state,
  fails the action
- **EXISTS** - Look once whether a target is on the screen. The action succeeds with either
  answer, and sets its `outputVariable` to `true` or `false`, for a condition of an IF or a
  LOOP to read (`{"type": "variable", "variableName": "shown", "expectedValue": true}`). It fails,
  and leaves the variable as it is, if the search itself fails. The last find result stays
  that of the last FIND. A target that is a place, such as `coordinates` or a `stateRegion`,
  is refused. `useDefinedRegion` has no effect: the action always looks at the screen
- **VANISH** - Wait for a target to disappear
- **WAIT** - Wait for a condition or time

### Control Flow Actions

- **IF** - Conditional execution
- **LOOP** - Iterate over a collection or repeat N times
- **BREAK** - Break out of a loop
- **CONTINUE** - Skip to next iteration
- **SWITCH** - Multi-way conditional
- **TRY_CATCH** - Error handling

### Data Actions

- **SET_VARIABLE** - Set a variable to a `value`, or to what its `valueSource` gives: an
  `expression`, the `clipboard`, or with `ocr` the text on the screen. `ocr` reads the text in
  the best match of the source's `target`, for which it waits as FIND does, or on the whole
  screen without one. Of a `text` or `stateString` target it is the text that was found, for
  example the digits that a `REGEX` matches, not the rest of the line. The same holds for a
  `lastFindResult` of a text search: it gives the text as that search read it, also if the
  screen has changed since. Without any text the value is empty. Lines read with a confidence
  below 0.5 are left out, which the log says. A target that is not there or a screen that
  cannot be read, as in a mock run, fails the action
- **GET_VARIABLE** - Get a variable value
- **SORT** - Sort a collection
- **FILTER** - Filter a collection
- **MAP** - Transform each element in a collection
- **REDUCE** - Reduce collection to single value
- **STRING_OPERATION** - String manipulation
- **MATH_OPERATION** - Mathematical calculations

### State Actions

- **GO_TO_STATE** - Navigate to a specific state
- **RUN_WORKFLOW** - Run another workflow
- **SCREENSHOT** - Capture a screenshot

## Target Configuration

Actions can target different types of screen elements:

### Image Target

```python
{
    "type": "image",
    "imageIds": ["submit-button"],
    "searchOptions": {
        "similarity": 0.95
    }
}
```

### Text Target

```python
{
    "type": "text",
    "text": "Submit",
    "searchOptions": {
        "searchRegions": [{"x": 0, "y": 0, "width": 800, "height": 200}]
    },
    "textOptions": {
        "matchType": "EXACT",
        "caseSensitive": False
    }
}
```

### Region Target

```python
{
    "type": "region",
    "region": {
        "x": 100,
        "y": 200,
        "width": 300,
        "height": 50
    }
}
```

### Coordinates Target

```python
{
    "type": "coordinates",
    "coordinates": {
        "x": 500,
        "y": 300
    }
}
```

A region or location of a state is where it was drawn. With a `referenceImageId` (a
StateImage), and without `"fixed": true`, it is at its `position` in that image instead, by
default the centre, moved by its `offsetX` and `offsetY`, wherever the image is found. If
the image is found several times, its best match counts, for a FOREACH loop every one. The
action fails if the image is not on screen.

`position` is `{"percentW": 0.0, "percentH": 1.0}`, for example, which is the bottom left
corner. A location may have `percentW` and `percentH` beside its other fields instead, both
or none; `position` wins over them. The log warns when the file is loaded if a location with
a `referenceImageId` has neither.

### State String Target

```python
{
    "type": "stateString",
    "stateId": "login-page",
    "stringIds": ["username-field"],
    "useAll": False
}
```

### Accessibility Target

```python
{
    "type": "accessibility",
    "role": "button",            # or a list of roles
    "name": "Submit",            # or "nameContains"
    "cdpPort": 9222,             # only for a browser page
    "cdpPageUrl": "/checkout"    # only for a browser page: which tab
}
```

FIND, VANISH, the mouse actions and TYPE's `clickTarget` take this target. Without
a `role`, a control comes before a heading or dialog of the same name.

- With `cdpHost`, `cdpPort` or `cdpPageUrl`, the element is looked for in a page of that
  browser. Otherwise the HAL configuration decides which accessibility tree is
  read, usually that of the desktop. What the target leaves out of the three comes from
  the HAL configuration too, also the tab for a target that names only a port
  (`QONTINUI_ACCESSIBILITY_CDP_PAGE_URL`).
- `cdpPageUrl` is the address of the tab, or a text in the address of only that tab; an
  exact address wins. The text can also match the part after the `?`, as `/bank` does
  in `/login?next=/bank`, so a full address is the safest. Without it, one tab must be open. When several match, or several
  are open and none is named, the action fails at once and lists the open tabs. When
  none matches yet, a search with a `timeout` waits for the tab to open; then the action
  fails, VANISH too. Developer tools do not count as tabs, and pages of extensions only
  when `cdpPageUrl` starts with `chrome-extension://`.
- Once an element was looked for in a tab, targets with the same `cdpHost`, `cdpPort` and
  `cdpPageUrl` stay in that tab when it goes to another address or more tabs open.
  After that tab was closed or the browser restarted, an action with `cdpPageUrl` chooses
  a tab again by the rules above, and a warning in the log names the new one. Without
  `cdpPageUrl`, the first action that looks there fails at once, with every retry of its
  own, and the next one chooses again. VANISH, with or without `cdpPageUrl`, fails until
  another action has connected to a tab, as a new tab proves nothing.
- Messages and logs show addresses without user name and password, and with `?…`, `#…`
  or `;…` for all that follows. They repeat `cdpPageUrl` only when it starts with `/` or
  a scheme like `https://`. It is compared with the whole address.
- The position of a page element on the screen is not known. It takes a single left
  click and TYPE; other mouse actions refuse it. After a click or typing in a page,
  KEY_PRESS, KEY_DOWN and HOTKEY are refused until a mouse button is pressed
  elsewhere.
- A `ref` names an element of the last tree that was read, and only of that one.
  VANISH refuses it.
- A target with a `ref` or `"captureFirst": false` must have the same `cdpHost`,
  `cdpPort` and `cdpPageUrl` as the target whose tree it looks in.
- With `"captureFirst": false` the last tree that was read is searched again, and the
  action fails when there is none. VANISH always reads the tree.
- `isInteractive` picks elements that can, or cannot, be acted on. It is enough to
  select by.
- A FOREACH loop over page elements gives its iterator variable no `x` and `y`: they
  are None.
- TYPE without a `clickTarget` goes to the page field that was clicked last, also after
  a FIND and in a FOREACH loop over page elements. To type into each element of such a
  loop, put a CLICK without a target before the TYPE.

## Search Options

Control how targets are found:

```python
{
    "similarity": 0.9,           # Images only: least similarity (0.0-1.0)
    "timeout": 5000,             # How long to wait for the target (ms)
    "polling": {
        "interval": 500,         # Time between searches (ms, default 500)
        "maxAttempts": 10        # Max number of searches
    },
    "searchStrategy": "FIRST",   # Images only: FIRST that is found, or BEST of all
    "maxMatches": 10,            # Return the best 10 matches at most; 0 is no limit
    "searchRegions": [           # Search only here
        {"x": 0, "y": 0, "width": 800, "height": 200}
    ]
}
```

Without a `timeout`, or with a timeout of 0, the screen is searched once, and
`polling` has no effect. With one, the search is repeated until the target is
found, the timeout has passed, `maxAttempts` searches were made or the run's
deadline has passed. The last search starts when the timeout has passed, so the
action can take as much longer as that search does. A stop of the run ends the wait
at once, and so does a search that can never succeed: a text without an installed OCR
engine fails after one look, and `execution.defaultRetryCount` does not repeat it. A
`timeout` or `polling` that is out of range fails the action.

FIND, the mouse actions (clicks, MOUSE_MOVE, MOUSE_DOWN, MOUSE_UP, SCROLL, DRAG
and HIGHLIGHT), the `clickTarget` of TYPE, the `target` of a SET_VARIABLE with the source
`ocr` and a FOREACH loop over matches wait this way.
A FIND of a region or location of a state waits for the image that it is linked to.
Of the search options of an `accessibility` target, only `timeout`, `polling` and
`maxMatches` have an effect.
VANISH ignores the timeout of its target and waits for `maxWaitTime`, where 0 is a single
look. EXISTS, FIND_STATE and conditions look once.

The `timeout` in the `execution` settings of an action limits all its waits together, in
milliseconds, a year at most; 0 is no limit. After it the action does not wait for its
target any longer and is not tried again. An attempt that is under way goes on. A wait as long
as the timeout of its own action is not cut short. One inside another action is, unless the
timeout of that action is longer than the wait, since its time starts earlier.

The actions inside a LOOP, an IF, a TRY_CATCH, a workflow or a GO_TO_STATE have this limit
too: after it none of them starts, not even those in `catchActions`. Only BREAK and CONTINUE do,
so one of them in the `catchActions` of a TRY_CATCH inside the loop also makes up for what the
timeout cut short there. A LOOP starts no other iteration, and the `repetition` of a RUN_WORKFLOW
no other run. A `repetition` whose next run no longer fits in the timeout of an action around it
ends that action as well, even if some time is left.

The `finallyActions` start after a timeout too, so that they can release what the action holds,
such as a mouse button, but not after the run was stopped. They have no time left: a search looks
once, a wait ends at once and a loop starts no iteration. What a timeout cuts short there fails,
and the other `finallyActions` still run, unless it has `continueOnError: false`. Inside them the `catchActions` of a TRY_CATCH start after
the timeout as well.

An action that could not do all that it was to do because of its timeout has failed, and the
error says how far it came: "the timeout ended the loop after 3 of 8 iterations". That holds
for a WAIT that is cut short as well. A loop that BREAK ended or that had all its iterations has
not failed, and neither has any other action that was done later than its timeout. But a BREAK in
`finallyActions` does not make up for what the timeout of the loop cut short before. A
`repetition` with `untilSuccess` ends as the last run did, and names the timeout if that failed.

The `pauseBeforeBegin` and `pauseAfterEnd` of the action itself, and `execution.actionDelay`
before it, do not count: its time starts after the one and ends before the other. Those of
the actions inside it count, and end with its timeout. So does the pause before a retry.

Where an action with a `retryCount` acts on several matches, by `allResults` or
`maxMatchesToActOn`, a retry goes on with the match that failed, where the first attempt found
it, and does not act on those before it again. It does all of the action to that match: after a
DOUBLE_CLICK whose second press failed, the match has had three presses.

An action with a `retryCount` of its own waits again for each retry. After a wait
`execution.defaultRetryCount` does not try the action again.

The targets `image`, `stateImage`, `text`, `stateString` and `accessibility` have
`searchOptions`. Those
of a FIND or EXISTS action are for its target, whose own come first, option by option, also
within `pattern`. Options that are not valid, such as a negative `maxMatches` or a `minMatches` above
a `maxMatches` that is not 0, are refused when the configuration is loaded.

Images, texts and the strings of a state are searched for in the same way by actions,
conditions and loops. `similarity` and `recognition.defaultThreshold` compare images only: how
well a text has to be read and matched is said by `confidenceThreshold` and, for the match
type `FUZZY`, `fuzzyThreshold` in its `textOptions`.

FIND returns the best match of an image, or up to `maxMatches` if that is above 1, or all if
only `minMatches` is above 1, and every match of a text. Of a target with several images or
patterns, `searchStrategy` selects those of the first that is found (`FIRST`, the default) or
of the one with the best match (`BEST`), every match of all of them (`ALL`), or the best match
of each (`EACH`). Matches of several images or patterns at the same place count once. Only
the best of them is kept, so a later `resultByImage` finds no match for the other images there.

A target with fewer matches than `minMatches`, of which those that overlap count once, is not
found, so a wait goes on. With `FIRST` and `BEST` that holds for each image or pattern, and
without `useAll` for each string. VANISH ignores it: a target is gone when it has no match.

`pattern` says how images are compared, with `useGrayscale`, `useEdges`
and `scaleInvariant`.

An image is searched for on the `monitors` of its state image, else on its own, and a string
of a state on its own. More than one means those monitors, together: a match may lie across
the edge where two of them touch, never on another monitor. `-1` means the whole desktop,
and none the monitor that the run selects. A place that is linked to an image is where the
image is, whatever its own `monitors` say. With `useDefinedRegion` only the part of a region
on the monitors that the image would be searched for on counts, and an image that has none
fails the action.

An image is searched for only in the `searchRegions` of the action, else of its pattern,
else of its state image, wherever a workflow or navigation looks for it. Those of a pattern
or state image are relative to the first of the state image's `monitors`, or absolute if it
has none.

A search region with a `referenceImageId` is linked to the state image with that ID, in
whichever state it is. The region is the rectangle where that image is found, at its best
match; its own `x`, `y`, `width` and `height` mean nothing. The linked image is searched for
at every look, by its own settings: the first of its patterns that is found counts, on its
own monitors, in its own regions, which can be linked to a further image. If the action has
`searchRegions`, the linked image is not searched for.

The region has no place if the linked image is not on screen, if its place has no room for
the image that is searched for, if no state image has the ID, or if the links go in a circle.
The other regions are still searched. If the image is in none of them, it is unknown whether
it is on screen: the action or the navigation fails, and the message names the linked image.
It never searches the whole screen instead. An action with a `timeout`, and a VANISH, look
again until their time is up. There is one exception. A state is simply not shown if the
linked image is not on screen and is itself one of the images that identify the state.

### Options without effect

- `textOptions` say which text is meant. One that cannot be honoured, such as
  `fuzzyThreshold` without the match type `FUZZY`, fails the action before it searches,
  because another text could be found instead.
- Any other option or setting without effect is accepted, and the action goes on. The log
  has one warning in a run that names it if it is a recognition setting or one of
  `searchOptions`. For an image, also one of a state, these search options are, in
  `pattern`, all but `useGrayscale`, `useEdges` and `scaleInvariant`; for a text or the
  strings of a state all but `adjustment`, `searchRegions`, `minMatches`, `maxMatches`,
  `timeout` and `polling`; for FIND_STATE those of an image, `adjustment`, `searchStrategy`
  and `maxMatches`; for a FIND of any other target all of them. `timeout` and `polling` are
  among them where nothing is waited for, as in EXISTS, VANISH, FIND_STATE and a FIND of
  coordinates, and so is `polling` without a `timeout`. `useDefinedRegion` is where it is only
  asked whether there is a match, as in EXISTS, VANISH and FIND_STATE, and so is `minMatches`,
  but not for EXISTS.
  `maxMatchesToActOn` above 1 has an effect only on a click and a HIGHLIGHT, which also
  act on every match of an `allResults` target, in the order of the last result. Any other
  action uses only the first of those, with a warning. If a click on one of several
  matches fails, the rest are not clicked and the error says how many were. A click on more
  matches than a search returns fails if there are more, unless `maxMatches` allows no more.
- Regions that the web extraction wrote do not limit a search. The log says so.

## Verification

Verify that an action had the expected result:

```python
{
    "mode": "IMAGE_APPEARS",     # Verification mode
    "target": {                  # Target to verify
        "type": "image",
        "imageIds": ["success-checkmark"]
    },
    "timeout": 3000,             # Max time to wait (ms)
    "continueOnFailure": False   # Continue even if verification fails
}
```

## Example: Complete CLICK Action

```python
{
    "id": "click-submit",
    "type": "CLICK",
    "name": "Click submit button with verification",
    "config": {
        "target": {
            "type": "image",
            "imageIds": ["submit-button"],
            "searchOptions": {
                "similarity": 0.95,
                "searchStrategy": "FIRST"
            }
        },
        "numberOfClicks": 1,
        "mouseButton": "LEFT",
        "pauseAfterPress": 100,
        "verify": {
            "mode": "IMAGE_APPEARS",
            "target": {
                "type": "image",
                "imageIds": ["success-message"]
            },
            "timeout": 3000
        }
    },
    "base": {
        "pauseBeforeBegin": 500,
        "pauseAfterEnd": 1000,
        "loggingOptions": {
            "logOnSuccess": True,
            "successMessage": "Successfully clicked submit button",
            "successLevel": "info"
        }
    },
    "execution": {
        "timeout": 10000,
        "retryCount": 3,
        "continueOnError": False
    }
}
```

## Example: LOOP Action

```python
{
    "id": "loop-items",
    "type": "LOOP",
    "name": "Process all items",
    "config": {
        "loopType": "FOREACH",
        "collection": {
            "type": "matches",
            "target": {
                "type": "image",
                "imageIds": ["list-item"]
            }
        },
        "iteratorVariable": "currentItem",
        "actions": [
            "click-item",
            "process-item"
        ],
        "breakOnError": True,
        "maxIterations": 100
    }
}
```

`breakOnError` decides what a failure in the body does. `True` ends the loop, which has
then failed. `False` tolerates it: the loop goes on and can succeed, and the results list
the failure under `tolerated_errors`. Without it the loop has failed, and goes on only if
the run goes on after the failed action (see below).

`maxIterations` is a safety limit: a loop that it cuts short has failed. To act on fewer
matches, set `maxMatches` in the target's search options instead.

## Success criteria and expectations

A workflow succeeds if every action that ran did. A success criterion, in
`expectations.success_criteria` of the workflow, takes the place of that rule: a run that
meets it succeeds although actions failed, and one that does not fails although none did.
A run that ended early meets no criterion.

The counts of actions cover the workflow's own actions: a control-flow action counts once,
by its own result, and the actions it runs are not counted. Only `checkpoint_passed`, and
the checkpoint names of a custom expression, also see those.

| `type` | Met if |
|--------|--------|
| `all_actions_pass` | no action failed |
| `min_matches` | what the run's actions found, and the states `FIND_STATE` found, come to at least `min_matches`. What `VANISH` searches and the state checks of `GO_TO_STATE` find is not counted; what the transition workflows it runs find is |
| `max_failures` | at most `max_failures` actions failed. The run only reaches a later action if it goes on after a failure (see below) |
| `checkpoint_passed` | every action named by `checkpoint_name` or `checkpoints` succeeded |
| `required_states` | every state named in `required_states` was reached |
| `custom` | the Python comparison in `custom_expression` is true |

A custom expression can read the numbers `total_actions`, `successful_actions`,
`failed_actions` (or `failures`), `skipped_actions` and `match_count`, the number
`len(matches)`, and the sets of names `states_reached` (or `states`),
`checkpoints_passed` (or `checkpoints`) and `checkpoints_failed`.

The only expectation of an action is `checkpoint_name`, which `checkpoint_passed` can name
beside the action's own name. A configuration that asks for an expectation or a criterion
that cannot be checked does not load, and the error names it.

## What a run does after a failure

A failed action makes the run fail. Whether the run goes on is decided by the first of
these that applies:

1. The action has `error` connections: the run goes on there, and nowhere else.
2. The action's own `continueOnError`: `True` goes on with its `main` connections, `False`
   ends the run.
3. For a control-flow action: the run went on after every failed action inside it.
4. The configuration's failure strategy (`settings.execution.failureStrategy`, or
   `execution_settings`): `"continue"` goes on; `"stop"`, the default, ends the run, as do
   `"retry"` and `"pause"`.

The same rules hold for the actions that a control-flow action runs. When the run goes on
after that action itself, a failed action inside it is also followed by its `main`
connections. A `RUN_WORKFLOW` with an enabled `repetition` runs the workflow again after a
failure only by rules 2 to 4, or with `untilSuccess`: its `error` connections are followed
after the first failed run, or with `untilSuccess` after the last. A workflow runs in
the same way whether the CLI, `JSONRunner` or a `RUN_WORKFLOW` action runs it.

A `CODE_BLOCK` or `CUSTOM_FUNCTION` that fails, by running out of time for example, first
follows its own `errorHandling`: `"skip"` goes on without its result, `"fallback"` takes
`fallbackValue` for it, and `"retry"` tries again up to `retries` times. Without `retries`
that is the action's `retryCount` or the configuration's, and at least once. What code
changed before it failed is undone.

## Repeating a called workflow

The `repetition` object of a `RUN_WORKFLOW` config runs the workflow more than once:

```json
{"workflowId": "login", "repetition": {"enabled": true, "maxRepeats": 2, "delay": 500}}
```

| Field | Effect |
|-------|--------|
| `enabled` | Required. `false` runs the workflow once |
| `maxRepeats` | Required. Runs after the first one, so `2` means up to three runs |
| `delay` | Milliseconds between two runs (default 0) |
| `untilSuccess` | `true` ends the repetition at the first successful run, and the failures before it are tolerated (default `false`) |

The key is `repetition`. `workflowRepetition` is read as well, because the exporter of
qontinui-web writes that name. If a config has both, `repetition` applies. A negative
`maxRepeats` or `delay` is refused when the configuration is loaded, also if `enabled` is `false`.

## Schedules

`schedules` runs workflows between `JSONRunner.start_scheduler()` and `stop_scheduler()`,
one at a time. The CLI starts no schedules. A stop also ends the workflow that is running,
before its next action. A file with an invalid value, an unknown workflow or an unknown
state does not load.

A schedule also waits while the program itself runs a workflow on the same `JSONRunner`.
The other way round, `run()` is refused while the workflow of a schedule runs, since its
caller can decide what to do instead. A schedule whose turn does not come because a stopped
workflow does not end within 30 seconds has failed.

| Field | Effect |
|-------|--------|
| `triggerType` | `"INTERVAL"` repeats, `"TIME"` follows `cronExpression`, `"STATE"` runs whenever `triggerState` becomes active, `"MANUAL"` runs only through `execute_schedule()`. The settings of the other triggers are not read |
| `intervalSeconds`, `scheduleType` | For `INTERVAL`: from start to start with `"FIXED_RATE"`, from end to start with `"FIXED_DELAY"` |
| `cronExpression` | For `TIME`: in local time. A time that comes during the schedule's last run is left out. When the clock goes back, an expression with a `*` in its minutes or hours, such as `*/15 * * * *`, keeps its rhythm through both passes of the repeated hour, and any other, such as `30 2 * * *`, runs once. A time that the clock skips comes an hour later |
| `triggerState` | For `STATE`: name or ID. It also counts as becoming active if it is active at the beginning |
| `startTime`, `endTime` | No run starts before or after. A time without a zone is local |
| `initialDelaySeconds` | Before the first run |
| `requiredStates`, `forbiddenStates` | Names or IDs of states that must, or must not, be active for a run to start |
| `stateCheckDelaySeconds` | Until the active states are looked at again, for `triggerState` and while a run waits for its states (default 5) |
| `skipIfStatesMissing` | `true` leaves a run out whose states are not right, instead of waiting |
| `maxIterations` | Number of runs, without retries, until the schedule is over |
| `timeoutSeconds` | Time limit of a run. No action starts after it, and the run has failed |
| `maxRetries`, `retryDelaySeconds` | How often a failed run is repeated (default 0), and how long after (default 5). A stopped run is not repeated, and `request_stop()` also cancels a repetition that is still to come |
| `failureThreshold`, `stateRebuildDelaySeconds` | After so many failures in a row (default 3) the schedule pauses for so long (default 30) |
| `priority` | Of several schedules that wait to run, the lowest number is next (default 10) |

The active states are those that the last run left active; the screen is not searched for
them, so `checkMode` and `rebuildOnMismatch` have no effect. Every run starts in the
initial states of its workflow.

## Settings for the whole configuration

`settings` (or `execution_settings` and `recognition_settings`) holds what applies where
nothing more specific is given:

| Setting | Effect |
|---------|--------|
| `execution.failureStrategy` | See above |
| `execution.defaultRetryCount` | How often a failed action without a `retryCount` of its own is tried again, if its failed attempt had no effect: searches, waits and screenshots, and mouse and `TYPE` actions and `SET_VARIABLE` with the source `ocr` whose target was not found, unless the action waited for it with a `timeout`. Any other action, such as `SHELL`, `CODE_BLOCK` or `AI_PROMPT`, is tried again only by a `retryCount` of its own |
| `execution.actionDelay` | Milliseconds between two actions |
| `execution.executionMode` | `"mock"` keeps every action off the real screen, mouse, keyboard and shell |
| `execution.headless` | `true` opens no windows of our own |
| `recognition.defaultThreshold` | Similarity of searches for which neither the action, the pattern nor the state image has one. Actions, conditions, loops and navigation use it alike |
| `recognition.colorSpace` | `"grayscale"` ignores colors |
| `recognition.edgeDetection` | `true` compares edges only |
| `recognition.multiScaleSearch` | `true` also finds images at other sizes |

An action's `searchOptions.pattern` (`useGrayscale`, `useEdges`, `scaleInvariant`) wins over
the last three. `execution.defaultTimeout`, `recognition.searchAlgorithm`,
`recognition.ocrEnabled` and the color space `"hsv"` are accepted and have no effect. Text
is read wherever an action or a condition looks for one.

## Example: IF Action

```python
{
    "id": "conditional-check",
    "type": "IF",
    "name": "Check if logged in",
    "config": {
        "condition": {
            "type": "image_exists",
            "imageId": "logout-button"
        },
        "thenActions": [
            "continue-workflow"
        ],
        "elseActions": [
            "perform-login",
            "retry-workflow"
        ]
    }
}
```

## Advanced Features

### Action Sequence Validation

```python
from qontinui.config import validate_action_sequence

warnings = validate_action_sequence(actions, check_references=True)
if warnings:
    for warning in warnings:
        print(f"Warning: {warning}")
```

### Circular Reference Detection

```python
from qontinui.config import ActionValidator

validator = ActionValidator()
cycle = validator.check_circular_references(actions, start_action_id="loop-1")
if cycle:
    print(f"Circular reference detected: {' -> '.join(cycle)}")
```

### Loading from Directory

```python
from qontinui.config import load_actions_from_directory

# Load all JSON files from a directory
actions_by_file = load_actions_from_directory(
    "actions/",
    pattern="*.json",
    recursive=True
)

for file_path, actions in actions_by_file.items():
    print(f"Loaded {len(actions)} actions from {file_path}")
```

## Type Safety

The schema provides full type safety through Pydantic v2:

```python
from qontinui.config import ClickActionConfig

# This will validate at runtime
config = ClickActionConfig(
    target={
        "type": "image",
        "imageIds": ["button"]
    },
    numberOfClicks=1,
    mouseButton="LEFT"
)

# Type errors caught immediately
ClickActionConfig(numberOfClicks="invalid")  # ValidationError!
```

## Field Name Conversion

A field can be given in camelCase (TypeScript style) or snake_case (Python style). The attribute
is always in snake_case:

```python
BaseActionSettings(pause_before_begin=500).pause_before_begin  # 500
BaseActionSettings(pauseBeforeBegin=500).pause_before_begin    # 500
```

## Integration with Qontinui

`JSONRunner` runs the actions of a configuration that the web app exported:

```python
from qontinui.json_executor import JSONRunner

runner = JSONRunner()
if runner.load_configuration("project.json"):
    succeeded = runner.run("workflow-id")
```

## API Reference

### Core Functions

- `get_typed_config(action)` - Get type-safe config model for an action
- `validate_action(action_data)` - Validate a single action
- `validate_actions(actions_data)` - Validate a list of actions
- `validate_action_sequence(actions)` - Check action sequence consistency

### Loading Functions

- `load_action(data)` - Load single action from dict/string/file
- `load_actions_from_file(path)` - Load actions from JSON file
- `load_actions_from_string(json_str)` - Load actions from JSON string
- `load_actions_from_dict(data)` - Load actions from dict/list
- `load_actions_from_directory(path)` - Load all actions from directory

### Classes

- `Action` - Main action model
- `ActionValidator` - Validator for action configurations
- `ActionImporter` - Importer for loading actions

## Error Handling

```python
from qontinui.config import (
    load_actions_from_file,
    ActionValidationError,
    ImportError
)

try:
    actions = load_actions_from_file('actions.json')
except ImportError as e:
    print(f"Failed to load file: {e}")
except ActionValidationError as e:
    print(f"Validation failed: {e}")
```

## Contributing

When adding new action types:

1. Add the config model to `schema.py`
2. Add the action type to `ACTION_CONFIG_MAP`
3. Update the exports in `__init__.py`
4. Add validation logic to `validator.py` if needed
5. Add examples to this README

## See Also

- TypeScript schema: `/home/jspinak/qontinui-root/qontinui-web/frontend/src/lib/action-schema/`
- Qontinui documentation: [Coming soon]
