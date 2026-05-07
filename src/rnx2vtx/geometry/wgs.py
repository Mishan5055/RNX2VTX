from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class EllipsoidWGS84:
    '''
    Description:
        WGS84 Ellipsoid
    Args:
        semi_major_axis: Semi-major axis [m]
        flattening: Flattening
    Returns:
        Ellipsoid
    '''
    semi_major_axis: float = 6378137.0
    flattening: float = 1.0 / 298.257223563

    @property
    def semi_minor_axis(self) -> float:
        return self.semi_major_axis * (1 - self.flattening)