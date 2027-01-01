"""Drawn buttons in several looks, and screens that show them."""

import cv2
import numpy as np

PLACE = (300, 200)
OTHER_PLACE = (300, 80)

# Screen, face, text and border colours, BGR
LIGHT = ((250, 250, 250), (225, 225, 225), (30, 30, 30), (150, 150, 150))
HOVERED = ((250, 250, 250), (205, 205, 205), (30, 30, 30), (120, 120, 120))
DISABLED = ((250, 250, 250), (238, 238, 238), (165, 165, 165), (205, 205, 205))
BLUE = ((250, 250, 250), (200, 110, 20), (255, 255, 255), (150, 80, 10))
GREEN = ((240, 240, 240), (80, 170, 60), (255, 255, 255), (40, 90, 30))
GREEN_ON_DARK = ((30, 30, 30), (80, 170, 60), (255, 255, 255), (160, 220, 150))
DARK = ((250, 250, 250), (60, 60, 60), (230, 230, 230), (180, 180, 180))
YELLOW = ((240, 240, 240), (90, 210, 240), (20, 20, 20), (90, 90, 90))
WHITE = ((243, 243, 243), (255, 255, 255), (26, 26, 26), (200, 200, 200))


def _button(style, label: str) -> np.ndarray:
    _, face, text, border = style
    pixels = np.full((56, 180, 3), face, np.uint8)
    cv2.rectangle(pixels, (0, 0), (179, 55), border, 2)
    (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    corner = ((180 - width) // 2, (56 + height) // 2)
    cv2.putText(pixels, label, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA)
    return pixels


def _screen(style, **labels: tuple[int, int]) -> np.ndarray:
    screen = np.full((400, 700, 3), style[0], np.uint8)
    for label, (x, y) in labels.items():
        screen[y : y + 56, x : x + 180] = _button(style, label)
    return screen


def _shown(style, button: np.ndarray) -> np.ndarray:
    x, y = PLACE
    screen = np.full(
        (max(400, y + button.shape[0]), max(700, x + button.shape[1]), 3), style[0], np.uint8
    )
    screen[y : y + button.shape[0], x : x + button.shape[1]] = button
    return screen
