# State Detection

## Overview

The `state_detection` module provides core functionality for identifying application states from screenshots. This is the intelligence layer that enables automated state discovery and recognition.

## Purpose

State detection is critical for understanding application behavior and enabling automated testing by:

- Identifying the current state of an application from visual information
- Matching screenshots against known state signatures
- Detecting state transitions
- Validating state stability over time
- Providing probabilistic state inference
- Supporting multi-frame state validation

## Key Components

- **DifferentialConsistencyDetector**: Finds the regions that change consistently when a
  state appears
- **MultiFrameValidator**: Confirms a state that several frames in a row agree on

## Usage Pattern

```python
from qontinui.discovery.state_detection import DifferentialConsistencyDetector

detector = DifferentialConsistencyDetector()

# Screenshots before and after each time the state appeared
regions = detector.detect_state_regions([(before_1, after_1), (before_2, after_2)])
for region in regions:
    print(f"{region.bbox}: {region.consistency_score:.2f}")
```

## Detection Strategies

### Probabilistic Detection
Calculates likelihood of being in each state:
- Feature matching scores
- Historical transition probabilities
- Temporal consistency

### Multi-Frame Detection
Validates states across multiple frames:
- Reduces false positives from transient visual noise
- Confirms state stability
- Detects animation states

## State Signatures

A state signature consists of:

1. **Defining Features**: Elements that must be present
2. **Optional Features**: Elements that may be present
3. **Negative Features**: Elements that should NOT be present
4. **Layout Constraints**: Spatial relationships between elements
5. **Visual Properties**: Colors, textures, patterns

## Migration Status

This module represents a major refactoring of state detection logic from the original Brobot library, with improvements for:
- Better separation of concerns
- Enhanced probability models
- Multi-frame validation
- More flexible matching strategies

## Related Modules

- `element_detection`: Provides elements used in state signatures
- `region_analysis`: Provides regional context for state detection
- `state_construction`: Builds state objects from detection results
- `state_management`: Manages the lifecycle of detected states
