from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class CameraConfig:
    width: int = 1920
    height: int = 1080
    K: Sequence[float] = (890.5523071289062, 0.0, 639.445068359375, 0.0, 890.5523071289062, 363.5865783691406, 0.0, 0.0, 1.0)
    D: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    crop_width = 1000
    crop_height = 700
    crop_starting_row = int((height - int(crop_height)-50)/2)
    crop_starting_col = int((width - int(crop_width)+50)/2)


DEFAULT_CAMERA_CONFIG = CameraConfig()
