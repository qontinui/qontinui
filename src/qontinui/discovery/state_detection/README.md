# State Detection

## Overview

The `state_detection` module provides core functionality for identifying application states from screenshots. This is the intelligence layer that enables automated state discovery and recognition.

## Purpose

State detection is critical for understanding application behavior and enabling automated testing by:

- Identifying the current state of an application from visual information
- Detecting state transitions
- Supporting multi-frame state validation

## Key Components

- **DifferentialConsistencyDetector**: Finds the regions that change consistently when a
  state appears
- **MultiFrameValidator**: Confirms a state that several frames in a row agree on

## Usage Pattern

```python
from qontinui.discovery.state_detection import DifferentialConsistencyDetector

detector = DifferentialConsistencyDetector()

# A screenshot before and one after each time the state appeared, at least 10 pairs
pairs = list(zip(before, after, strict=True))
regions = detector.detect_state_regions(pairs)
for region in regions:
    print(f"{region.bbox}: {region.consistency_score:.2f}")
```

## Related Modules

- `element_detection`: Provides elements used in state signatures
- `region_analysis`: Provides regional context for state detection
- `state_construction`: Builds state objects from detection results
- `state_management`: Manages the lifecycle of detected states
