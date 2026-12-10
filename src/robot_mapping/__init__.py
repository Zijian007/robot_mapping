"""Hardware-independent LiDAR-inertial mapping, 2D polar occupancy grid, and 3D loop closure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import load_mapping_yaml, load_settings, settings_from_mapping, validate_settings
from .settings import (
    BodyFilterSettings,
    GridSettings,
    LioSettings,
    LoopSettings,
    MappingSettings,
    OnlineSettings,
    UrdfLinkEnvelope,
)

if TYPE_CHECKING:
    from .grid import FREE, OCCUPIED, UNKNOWN, OccupancyGridSpec, PolarOccupancyGrid2D
    from .mapper import Mapper, StepResult
    from .online_map import MapSnapshot, OnlineMap, OnlineMapStats
    from .types import ImuBatch, LidarScan, LioBackend, LioResult, SensorFrame, SensorSource

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FREE": (".grid", "FREE"),
    "OCCUPIED": (".grid", "OCCUPIED"),
    "UNKNOWN": (".grid", "UNKNOWN"),
    "OccupancyGridSpec": (".grid", "OccupancyGridSpec"),
    "PolarOccupancyGrid2D": (".grid", "PolarOccupancyGrid2D"),
    "Mapper": (".mapper", "Mapper"),
    "StepResult": (".mapper", "StepResult"),
    "MapSnapshot": (".online_map", "MapSnapshot"),
    "OnlineMap": (".online_map", "OnlineMap"),
    "OnlineMapStats": (".online_map", "OnlineMapStats"),
    "ImuBatch": (".types", "ImuBatch"),
    "LidarScan": (".types", "LidarScan"),
    "LioBackend": (".types", "LioBackend"),
    "LioResult": (".types", "LioResult"),
    "SensorFrame": (".types", "SensorFrame"),
    "SensorSource": (".types", "SensorSource"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BodyFilterSettings",
    "FREE",
    "GridSettings",
    "ImuBatch",
    "LidarScan",
    "LioBackend",
    "LioResult",
    "LioSettings",
    "LoopSettings",
    "MapSnapshot",
    "Mapper",
    "MappingSettings",
    "OCCUPIED",
    "OccupancyGridSpec",
    "OnlineMap",
    "OnlineMapStats",
    "OnlineSettings",
    "PolarOccupancyGrid2D",
    "SensorFrame",
    "SensorSource",
    "StepResult",
    "UNKNOWN",
    "UrdfLinkEnvelope",
    "load_mapping_yaml",
    "load_settings",
    "settings_from_mapping",
    "validate_settings",
]
