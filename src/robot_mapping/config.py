"""Load user profiles, resolve defaults and serialize effective typed settings."""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Iterator, Mapping
from dataclasses import asdict, fields
from importlib.resources import files
from numbers import Integral
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

from .settings import (
    BodyFilterSettings,
    GridSettings,
    LioSettings,
    LoopSettings,
    MappingSettings,
    OnlineSettings,
)

DEFAULT_CONFIG = Path(__file__).parent / "resources" / "generic.json"
# Counts and evidence scores must stay integers: truncating 2.5 would change the rule.
STRICT_INTEGERS = frozenset(
    {
        "projected_min_observations",
        "score_hit",
        "score_miss",
        "score_max",
        "score_min",
        "score_occupied",
    }
)
Section = TypeVar("Section")


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def algorithm_profile() -> dict[str, Any]:
    return json.loads(files("robot_mapping.resources").joinpath("generic.json").read_text())


def resolve_profile(profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """User files and saved snapshots overlay the same algorithm defaults."""
    return _deep_merge(algorithm_profile(), profile or {})


def _read_mapping(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            profile = json.load(stream)
        else:
            import yaml

            class UniqueKeysLoader(yaml.SafeLoader):
                def construct_mapping(self, node, deep=False):
                    keys = set()
                    for key_node, _ in node.value:
                        if key_node.tag == "tag:yaml.org,2002:merge":
                            continue
                        key = self.construct_object(key_node)
                        if key in keys:
                            line = key_node.start_mark.line + 1
                            raise ValueError(f"{path}:{line}: duplicate key {key}")
                        keys.add(key)
                    return super().construct_mapping(node, deep=deep)

            profile = yaml.load(stream, Loader=UniqueKeysLoader)
    if profile is None:
        return {}
    if not isinstance(profile, dict):
        raise ValueError(f"配置不是 mapping: {path}")
    return profile


def load_mapping_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    profile = _read_mapping(path)
    if "extends" not in profile:
        return profile
    defaults_path = profile.pop("extends")
    if not isinstance(defaults_path, str) or not defaults_path:
        raise ValueError(f"{path}: extends must name a base configuration file")
    defaults = _read_mapping(_resource_path(defaults_path, path.parent))
    if "extends" in defaults:
        raise ValueError(f"{path}: extends supports one base configuration")
    return _deep_merge(defaults, profile)


def _validate_keys(values: Mapping[str, Any], schema: dict[str, Any], prefix: str = "") -> None:
    for key, value in values.items():
        path = f"{prefix}{key}"
        if key not in schema:
            raise ValueError(f"unknown mapping setting: {path}")
        if isinstance(schema[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{path} must be a mapping")
            _validate_keys(value, schema[key], path + ".")
        elif isinstance(schema[key], bool) and not isinstance(value, bool):
            raise ValueError(f"{path} must be true or false")


def _read_section(section_type: type[Section], profile: Mapping[str, Any]) -> Section:
    """Coerce the existing scalar profile syntax at the configuration boundary."""
    annotations = get_type_hints(section_type)
    constructor_fields = {}
    for field in fields(section_type):
        value = profile[field.name]
        if value is None:
            raise ValueError(f"{field.name} must not be null")
        scalar_type = annotations[field.name]
        if scalar_type in (int, float, str) and field.name not in STRICT_INTEGERS:
            value = scalar_type(value)
        constructor_fields[field.name] = value
    return section_type(**constructor_fields)


def _resource_path(value: str | Path, profile_directory: Path) -> Path:
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else profile_directory / path


def _as_six(value: Any, name: str) -> tuple[float, float, float, float, float, float]:
    sigmas = tuple(float(sigma) for sigma in value)
    if len(sigmas) != 6:
        raise ValueError(f"{name} 需要 6 个数，实际 {len(sigmas)}")
    return sigmas


EXTRINSICS_SCHEMA: dict[str, Any] = {
    "lidar_to_base": {"front": None, "back": None},
    "imu_from_lidar": None,
    "imu_frame_id": None,
    "calibration_source": None,
    "cross_sensor_imu_calibrated": False,
}


def _has_inlined_extrinsics(robot: Mapping[str, Any]) -> bool:
    lidar = robot.get("lidar_to_base")
    return (
        isinstance(lidar, Mapping)
        and any(value is not None for value in lidar.values())
        and robot.get("imu_from_lidar") is not None
    )


def resolve_robot_extrinsics(
    profile: Mapping[str, Any], config_path: str | Path
) -> dict[str, Any]:
    """Load shared robot.extrinsics YAML and merge any local robot overrides on top."""
    robot = profile.get("robot")
    if not isinstance(robot, Mapping):
        return {}
    resolved_robot = copy.deepcopy(dict(robot))
    ref = resolved_robot.get("extrinsics")
    if not ref:
        return resolved_robot
    ext_path = _resource_path(ref, Path(config_path).resolve().parent)
    if not ext_path.is_file():
        if _has_inlined_extrinsics(resolved_robot):
            return resolved_robot
        raise FileNotFoundError(f"找不到共享外参配置：{ext_path}")
    ext_fields = load_mapping_config(ext_path)
    _validate_keys(ext_fields, EXTRINSICS_SCHEMA, "robot.extrinsics.")
    overrides: dict[str, Any] = {}
    for key, value in resolved_robot.items():
        if value is None:
            continue
        if key == "imu_frame_id" and value == "" and ext_fields.get("imu_frame_id"):
            continue
        if key == "lidar_to_base":
            if isinstance(value, Mapping):
                non_null = {k: v for k, v in value.items() if v is not None}
                if non_null:
                    overrides[key] = non_null
            continue
        overrides[key] = value
    merged = _deep_merge(ext_fields, overrides)
    if not str(ref).startswith("${AGI_WS}/"):
        merged["extrinsics"] = str(ext_path)
    return merged


def _resolve_robot_model(model_path: Path) -> tuple[Path, Path]:
    fields = load_mapping_config(model_path)
    required_top = {"package_path", "default_variant", "variants"}
    allowed_top = required_top | {"chassis_file", "body_file"}
    if not required_top.issubset(fields) or not set(fields).issubset(allowed_top):
        raise ValueError(f"模型配置须包含 package_path、default_variant 和 variants：{model_path}")
    package_rel = fields["package_path"]
    default_variant = fields["default_variant"]
    variants = fields["variants"]
    if (
        not isinstance(package_rel, str)
        or not package_rel.strip()
        or not isinstance(default_variant, str)
        or not default_variant.strip()
        or not isinstance(variants, Mapping)
        or not variants
    ):
        raise ValueError(f"模型配置字段类型无效：{model_path}")
    if default_variant not in variants:
        raise ValueError(f"模型配置 default_variant={default_variant!r} 不在 variants 中：{model_path}")
    allowed_variant = {"urdf_file", "identified_urdf_file", "srdf_file", "self_filter_envelopes"}
    for name, entry in variants.items():
        if not isinstance(entry, Mapping) or not set(entry).issubset(allowed_variant):
            raise ValueError(f"模型配置 variants.{name} 含非法字段：{model_path}")
        if not isinstance(entry.get("urdf_file"), str) or not entry["urdf_file"].strip():
            raise ValueError(f"模型配置 variants.{name} 缺少 urdf_file：{model_path}")
    urdf_rel = variants[default_variant]["urdf_file"]
    return (
        _resource_path(urdf_rel, model_path.parent),
        _resource_path(package_rel, model_path.parent),
    )


def settings_from_profile(profile: dict[str, Any], config_path: str | Path) -> MappingSettings:
    """Resolve algorithm domains once; caller-owned sections pass through schema checks."""
    defaults = algorithm_profile()
    schema = {
        **defaults,
        "body_filter": {**defaults["body_filter"], "robot_model": None},
        "session": {
            "maps_root": None,
            "live_png": False,
            "live_http_port": None,
            "live_refresh_hz": None,
            "recording": {
                "enabled": False,
                "root": None,
                "queue_size": None,
            },
        },
        "robot": {
            "extrinsics": None,
            "lidar_to_base": {"front": None, "back": None},
            "imu_from_lidar": None,
            "imu_frame_id": None,
            "calibration_source": None,
            "cross_sensor_imu_calibrated": False,
            "initial_footprint": None,
            "initial_footprint_margin_m": None,
        },
        "source": {
            "clock_id": None,
            "timestamp_mode": None,
            "imu_acceleration_scale": None,
            "imu_angular_scale": None,
        },
    }
    _validate_keys(profile, schema)
    resolved = _deep_merge(defaults, profile)
    config_path = Path(config_path).resolve()
    resolve_robot_extrinsics(profile, config_path)
    grid = resolved["grid"]
    online = resolved["online"]
    body_filter = resolved["body_filter"]
    if model := body_filter.pop("robot_model", None):
        model_path = _resource_path(model, config_path.parent)
        body_filter["urdf_file"], body_filter["package_path"] = _resolve_robot_model(model_path)
    for key in ("urdf_file", "package_path"):
        body_filter[key] = _resource_path(body_filter.get(key, ""), config_path.parent)
    loop = online["loop"]
    for key in ("odom_sigmas", "loop_sigmas"):
        loop[key] = _as_six(loop[key], f"online.loop.{key}")
    online["loop"] = _read_section(LoopSettings, loop)
    return MappingSettings(
        config_path=config_path,
        lio=_read_section(LioSettings, resolved["lio"]),
        body_filter=_read_section(BodyFilterSettings, body_filter),
        grid=_read_section(GridSettings, grid),
        online=_read_section(OnlineSettings, online),
    )


def load_settings(path: str | Path = DEFAULT_CONFIG) -> MappingSettings:
    return settings_from_profile(load_mapping_config(path), path)


def profile_from_settings(settings: MappingSettings, profile: dict[str, Any]) -> dict[str, Any]:
    """Save effective algorithm settings while retaining caller-owned session/calibration/source keys."""
    effective = asdict(settings)
    effective.pop("config_path")
    for key in ("urdf_file", "package_path"):
        effective["body_filter"][key] = str(effective["body_filter"][key])
    snapshot = _deep_merge(resolve_profile(profile), effective)
    if "robot" in snapshot:
        snapshot["robot"] = resolve_robot_extrinsics(snapshot, settings.config_path)
    model = snapshot["body_filter"].get("robot_model")
    if model and not str(model).startswith("${AGI_WS}/"):
        snapshot["body_filter"]["robot_model"] = str(
            _resource_path(model, settings.config_path.parent)
        )
    return snapshot


def _setting_values(sections: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for name, value in sections.items():
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict):
            yield from _setting_values(value, path)
        else:
            yield path, value


def validate_settings(settings: MappingSettings) -> None:
    for name, value in _setting_values(asdict(settings)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} 必须为有限数值")
    if settings.lio.lidar not in {"front", "back", "both"}:
        raise ValueError("lio.lidar must be front, back or both")
    if settings.lio.imu not in {"front", "back", "chassis"}:
        raise ValueError("lio.imu must be front, back or chassis")
    if settings.grid.min_height > settings.grid.max_height:
        raise ValueError("grid.min_height must not exceed grid.max_height")
    if (
        min(settings.grid.height_resolution, settings.grid.max_ray_range, settings.grid.max_rays)
        <= 0
    ):
        raise ValueError("grid ray parameters must be positive")
    if settings.grid.update_interval_s < 0:
        raise ValueError("grid.update_interval_s must be nonnegative")
    if settings.grid.free_space_mode not in {"height_complete", "projected", "polar"}:
        raise ValueError("grid.free_space_mode must be height_complete, projected or polar")
    count = settings.grid.projected_min_observations
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= 127:
        raise ValueError("grid.projected_min_observations must be an integer in [1, 127]")
    if settings.grid.projected_max_range <= 0:
        raise ValueError("grid.projected_max_range must be positive")
    if not 0 <= settings.grid.free_end_margin <= 1.0:
        raise ValueError("grid.free_end_margin must be in [0, 1] m")
    from .core.ray_grid import validate_score_rules

    grid = settings.grid
    try:
        validate_score_rules(
            grid.score_hit, grid.score_miss, grid.score_max, grid.score_min, grid.score_occupied
        )
    except ValueError as error:
        raise ValueError(f"grid.{error}") from None
    if settings.online.voxel_clear_observations < 2:
        raise ValueError("online.voxel_clear_observations must be at least 2")
    if settings.online.voxel_max_rays <= 0:
        raise ValueError("online.voxel_max_rays must be positive")
    if settings.body_filter.collision_threshold < 0:
        raise ValueError("body_filter.collision_threshold 必须为有限非负数")
    if settings.body_filter.tf_timeout_s <= 0:
        raise ValueError("body_filter.tf_timeout_s 必须为有限正数")
    if settings.lio.lidar_ready < 0:
        raise ValueError("lio.lidar_ready 不能小于 0")
    for name in (
        "max_imu_gap_s",
        "max_imu_boundary_gap_s",
        "imu_startup_timeout_s",
        "min_imu_samples",
        "max_match_failures",
    ):
        if getattr(settings.lio, name) <= 0:
            raise ValueError(f"lio.{name} 必须大于 0")
    if settings.lio.cube_side_length <= 0 or settings.lio.det_range <= 0:
        raise ValueError("lio.cube_side_length / lio.det_range 必须大于 0")
    if settings.lio.filter_size_map < 0 or settings.lio.filter_size_surf < 0:
        raise ValueError("lio.filter_size_map / lio.filter_size_surf 不能小于 0")
    if settings.lio.blind < 0:
        raise ValueError("lio.blind 不能小于 0")
    if settings.grid.resolution <= 0:
        raise ValueError("grid.resolution 必须大于 0")
    if settings.grid.margin_cells < 0:
        raise ValueError("grid.margin_cells 不能小于 0")
    if settings.online.keyframe_dist_th < 0 or settings.online.keyframe_angle_th < 0:
        raise ValueError("online.keyframe 阈值不能小于 0")
    if settings.online.voxel_resolution <= 0:
        raise ValueError("online.voxel_resolution 必须大于 0")
