from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


def _require_cv2() -> Any:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for titled video overlays.")
    return cv2


def wrap_text(
    text: str,
    font,
    font_scale: float,
    thickness: int,
    max_width: int,
) -> list[str]:
    cv2_module = _require_cv2()
    words = text.split()
    lines: list[str] = []
    current_line = ""

    for word in words:
        test_line = current_line + (" " if current_line else "") + word
        (text_width, _), _ = cv2_module.getTextSize(
            test_line,
            font,
            font_scale,
            thickness,
        )

        if text_width <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word

    if current_line:
        lines.append(current_line)

    return lines


def draw_multiline_text(
    frame: np.ndarray,
    text: str,
    x: int = 20,
    y: int = 40,
    font=None,
    font_scale: float = 0.6,
    text_color: tuple[int, int, int] = (255, 255, 255),
    outline_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
    outline_thickness: int = 3,
    line_spacing: int = 28,
    max_width_ratio: float = 0.9,
) -> np.ndarray:
    cv2_module = _require_cv2()
    if font is None:
        font = cv2_module.FONT_HERSHEY_SIMPLEX

    h, w = frame.shape[:2]
    max_width = int(w * max_width_ratio)

    lines = wrap_text(
        text=text,
        font=font,
        font_scale=font_scale,
        thickness=thickness,
        max_width=max_width,
    )

    for i, line in enumerate(lines):
        y_line = y + i * line_spacing

        cv2_module.putText(
            frame,
            line,
            org=(x, y_line),
            fontFace=font,
            fontScale=font_scale,
            color=outline_color,
            thickness=outline_thickness,
            lineType=cv2_module.LINE_AA,
        )
        cv2_module.putText(
            frame,
            line,
            org=(x, y_line),
            fontFace=font,
            fontScale=font_scale,
            color=text_color,
            thickness=thickness,
            lineType=cv2_module.LINE_AA,
        )

    return frame


def save_video_mp4(
    frames: list[np.ndarray],
    out_path: Path,
    fps: int = 30,
    title: str | None = None,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise RuntimeError(
            "imageio is required to save mp4. Install: pip install imageio imageio-ffmpeg"
        ) from exc

    processed: list[np.ndarray] = []
    for frame in frames:
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        if title is not None:
            frame = draw_multiline_text(frame.copy(), title)

        processed.append(frame)

    imageio.mimsave(str(out_path), processed, fps=fps)
