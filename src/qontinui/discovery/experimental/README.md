# Experimental Detectors

Detectors that find the elements of a user interface in screenshots by classical image
processing, with OpenCV and NumPy and without a model. The rest of the library does not use
them. Their names, parameters and results can change without notice.

## What is here

All of it is exported by `qontinui.discovery.experimental`.

| Module | Class | How it finds elements |
|--------|-------|-----------------------|
| `edge_detector.py` | `EdgeBasedDetector` | Contours of dilated Canny edges |
| `contour_detector.py` | `ContourDetector` | Contours after an adaptive or an Otsu threshold |
| `mser_detector.py` | `MSERDetector` | Maximally stable extremal regions |
| `color_detector.py` | `ColorClusterDetector` | Connected regions of each k-means colour cluster, in BGR or HSV |
| `template_detector.py` | `TemplateDetector` | Groups of nearby corners. It compares with no template |
| `hybrid_detector.py` | `HybridDetector` | Boxes that several of the edge, contour and MSER detectors agree on |
| `consistency_detector.py` | `ConsistencyDetector` | Regions that stay the same across several screenshots |
| `base_detector.py` | `BaseDetector`, `MultiScreenshotDetector` | Base classes, with helpers that merge and filter boxes |
| `types.py` | `BBox`, `ScreenshotInfo`, `MultiScreenshotDataset` | Input and results |

`MSERDetector` does not work with OpenCV 4.13: it raises a `TypeError`, because that version
refuses the names of the arguments it passes to `cv2.MSER_create`. `HybridDetector` uses it too,
unless it gets `use_mser=False`.

## One screenshot

Every detector but `ConsistencyDetector` is a `BaseDetector`: `detect()` takes the path of an
image and parameters by name, and returns a list of `BBox`.

```python
from qontinui.discovery.experimental import EdgeBasedDetector

boxes = EdgeBasedDetector().detect("screenshot.png", canny_low=50, canny_high=150, min_area=100)
for box in boxes:
    print(f"({box.x1}, {box.y1}) - ({box.x2}, {box.y2})")
```

- An image that cannot be read gives an empty list, as one without elements does.
- A parameter with an unknown name is ignored. The docstring of each `detect()` lists the
  main ones, with their defaults.
- The `confidence` of every box is 1.0 and its `label` is empty: no detector rates or names
  what it finds.
- `get_param_grid()` returns combinations of parameters to try in a search for the best.

`HybridDetector` keeps a box if at least `consensus_threshold` boxes overlap there. Each of its
three detectors can be left out, and has parameters of its own:

```python
from qontinui.discovery.experimental import HybridDetector

boxes = HybridDetector().detect(
    "screenshot.png",
    use_mser=False,
    consensus_threshold=2,
    edge_params={"canny_low": 30},
)
```

## Several screenshots

`ConsistencyDetector` is a `MultiScreenshotDetector`. It finds what does not change, such as a
navigation bar, and returns the same boxes for each screenshot:

```python
from qontinui.discovery.experimental import (
    ConsistencyDetector,
    MultiScreenshotDataset,
    ScreenshotInfo,
)

dataset = MultiScreenshotDataset(
    screenshots=[
        ScreenshotInfo(screenshot_id=1, path="first.png"),
        ScreenshotInfo(screenshot_id=2, path="second.png"),
    ]
)
results = ConsistencyDetector().detect_multi(dataset, consistency_threshold=0.9, edge_weight=0.3)
for screenshot_id, boxes in results.items():
    print(screenshot_id, len(boxes))
```

- A screenshot that cannot be read raises a `ValueError`. A single one gives no boxes.
- Screenshots of another size than the first are resized to it, unless `alignment_method` is
  `"none"`. With `"feature"` they are also shifted to match it.

## Adding a detector

Derive from `BaseDetector` or `MultiScreenshotDetector`, implement `detect()` or
`detect_multi()`, export the class in `__init__.py`, and add it to the table above.
