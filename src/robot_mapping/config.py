"""Pure algorithm configuration parsing, duplicate-key YAML loading, and fail-fast validation.

Zero application, session, GDK, or workspace asset concerns live here.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import yaml

from .settings import (
    BodyFilterSettings,
    GridSettings,
    LioSettings,
    MappingSettings,
    OnlineSettings,
    UrdfLinkEnvelope,
)

ALGORITHM_SECTIONS = frozenset({"lio", "body_filter", "grid", "online"})


def deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(merged.get(key), dict) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_path(value: str | Path, base_dir: Path) -> Path:
    text = str(value).strip()
    if not text:
        return Path()
    expanded = Path(os.path.expandvars(text)).expanduser()
    return expanded if expanded.is_absolute() else (base_dir / expanded).resolve()


def to_plain_dict(value: Any) -> Any:
    if isinstance(value, Path):
        return "" if value == Path() else str(value)
    if isinstance(value, dict):
        return {k: to_plain_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_dict(v) for v in value]
    return value


def _check_unique_yaml_keys(node: yaml.Node, source: Path) -> None:
    if isinstance(node, yaml.MappingNode):
        seen: set[Any] = set()
        for key_node, value_node in node.value:
            if key_node.tag != "tag:yaml.org,2002:merge" and isinstance(key_node, yaml.ScalarNode):
                if key_node.value in seen:
                    raise ValueError(
                        f"{source}:{key_node.start_mark.line + 1}: duplicate key {key_node.value!r}"
                    )
                seen.add(key_node.value)
            _check_unique_yaml_keys(value_node, source)
    elif isinstance(node, yaml.SequenceNode):
        for child in node.value:
            _check_unique_yaml_keys(child, source)


def read_config_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    raw_text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
    else:
        root_node = yaml.compose(raw_text, Loader=yaml.SafeLoader)
        if root_node is not None:
            _check_unique_yaml_keys(root_node, file_path)
        parsed = yaml.safe_load(raw_text)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError(f"configuration must be a mapping: {file_path}")
    return parsed


def load_mapping_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML/JSON configuration supporting at most one level of ``extends``."""
    file_path = Path(path).resolve()
    profile = read_config_file(file_path)
    if "extends" not in profile:
        return profile
    base_ref = profile.pop("extends")
    if not isinstance(base_ref, str) or not base_ref.strip():
        raise ValueError(f"{file_path}: extends must name a non-empty base configuration path")
    base_profile = read_config_file(resolve_path(base_ref, file_path.parent))
    if "extends" in base_profile:
        raise ValueError(f"{file_path}: extends supports only one base configuration level")
    return deep_merge(base_profile, profile)


def strict_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be true or false")
    return value


def strict_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{path} must be an integer")
    return int(value)


def strict_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{path} must be a finite number")
    return float(value)


def strict_str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path} must be a string")
    return value


def _strict_vec3(value: Any, path: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{path} must be a 3-element numeric sequence")
    return (
        strict_float(value[0], f"{path}[0]"),
        strict_float(value[1], f"{path}[1]"),
        strict_float(value[2], f"{path}[2]"),
    )


def _parse_envelopes(value: Any, path: str) -> tuple[UrdfLinkEnvelope, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{path} must be a sequence of link envelopes")
    result: list[UrdfLinkEnvelope] = []
    for idx, item in enumerate(value):
        epath = f"{path}[{idx}]"
        if isinstance(item, UrdfLinkEnvelope):
            result.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f"{epath} must be a mapping")
        unknown = set(item) - {"link", "center_m", "half_extents_m"}
        if unknown:
            raise ValueError(f"unknown mapping setting: {epath}.{sorted(unknown)[0]}")
        for req in ("link", "center_m", "half_extents_m"):
            if req not in item:
                raise ValueError(f"{epath} missing required field {req!r}")
        result.append(
            UrdfLinkEnvelope(
                link=strict_str(item["link"], f"{epath}.link").strip(),
                center_m=_strict_vec3(item["center_m"], f"{epath}.center_m"),
                half_extents_m=_strict_vec3(item["half_extents_m"], f"{epath}.half_extents_m"),
            )
        )
    return tuple(result)


def parse_dataclass_section(cls: type, raw: Mapping[str, Any], prefix: str, base_dir: Path) -> Any:
    """Generic strict schema parser for frozen dataclasses driven by default-instance field types."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix.rstrip('.')} must be a mapping")
    allowed = {f.name for f in fields(cls)}
    for key in raw:
        if key not in allowed:
            raise ValueError(f"unknown mapping setting: {prefix}{key}")
    defaults = cls()
    kwargs: dict[str, Any] = {}
    for name in allowed:
        if name not in raw:
            continue
        val = raw[name]
        fpath = f"{prefix}{name}"
        if val is None:
            raise ValueError(f"{fpath} must not be null")
        default_val = getattr(defaults, name)
        if is_dataclass(default_val):
            kwargs[name] = parse_dataclass_section(type(default_val), val, f"{fpath}.", base_dir)
        elif name == "auxiliary_lidars":
            if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
                raise ValueError(f"{fpath} must be a list of sensor names")
            items = tuple(strict_str(item, fpath).strip() for item in val)
            if any(not item for item in items):
                raise ValueError(f"{fpath} entries must be non-empty strings")
            kwargs[name] = items
        elif name == "envelopes":
            kwargs[name] = _parse_envelopes(val, fpath)
        elif isinstance(default_val, tuple) and len(default_val) == 3:
            kwargs[name] = _strict_vec3(val, fpath)
        elif isinstance(default_val, Path):
            if isinstance(val, Path):
                kwargs[name] = (
                    val if val == Path() or val.is_absolute() else (base_dir / val).resolve()
                )
            else:
                text = strict_str(val, fpath)
                if default_val != Path() and not text.strip():
                    raise ValueError(f"{fpath} must be a non-empty path")
                kwargs[name] = resolve_path(text, base_dir)
        elif isinstance(default_val, bool):
            kwargs[name] = strict_bool(val, fpath)
        elif isinstance(default_val, int):
            kwargs[name] = strict_int(val, fpath)
        elif isinstance(default_val, float):
            kwargs[name] = strict_float(val, fpath)
        elif isinstance(default_val, str):
            kwargs[name] = strict_str(val, fpath)
        else:
            raise TypeError(f"unsupported setting type for {fpath}")
    return cls(**kwargs)


def settings_from_mapping(
    profile: Mapping[str, Any] | None = None,
    *,
    base_dir: str | Path | None = None,
) -> MappingSettings:
    """Parse and strictly validate pure algorithm domains (lio, body_filter, grid, online)."""
    data = profile or {}
    if not isinstance(data, Mapping):
        raise ValueError("mapping profile must be a dictionary")
    for key in data:
        if key not in ALGORITHM_SECTIONS:
            raise ValueError(f"unknown mapping setting: {key}")
    root_dir = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    settings = MappingSettings(
        lio=parse_dataclass_section(LioSettings, data.get("lio", {}), "lio.", root_dir),
        body_filter=parse_dataclass_section(
            BodyFilterSettings, data.get("body_filter", {}), "body_filter.", root_dir
        ),
        grid=parse_dataclass_section(GridSettings, data.get("grid", {}), "grid.", root_dir),
        online=parse_dataclass_section(OnlineSettings, data.get("online", {}), "online.", root_dir),
    )
    validate_settings(settings)
    return settings


def load_settings(path: str | Path | None = None) -> MappingSettings:
    if path is None:
        settings = MappingSettings()
        validate_settings(settings)
        return settings
    file_path = Path(path).resolve()
    return settings_from_mapping(load_mapping_yaml(file_path), base_dir=file_path.parent)


def settings_to_dict(settings: MappingSettings) -> dict[str, Any]:
    return to_plain_dict(asdict(settings))


def _check_bounds(
    obj: Any, prefix: str, *, positive: Sequence[str] = (), nonneg: Sequence[str] = ()
) -> None:
    for name in positive:
        val = getattr(obj, name)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{prefix}{name} must be finite and positive")
    for name in nonneg:
        val = getattr(obj, name)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{prefix}{name} must be finite and nonnegative")


def validate_settings(settings: MappingSettings) -> None:
    lio = settings.lio
    if not lio.primary_lidar.strip():
        raise ValueError("lio.primary_lidar must be non-empty")
    if lio.primary_lidar in lio.auxiliary_lidars:
        raise ValueError("lio.auxiliary_lidars must not repeat primary_lidar")
    if len(set(lio.auxiliary_lidars)) != len(lio.auxiliary_lidars):
        raise ValueError("lio.auxiliary_lidars must not contain duplicates")
    _check_bounds(
        lio,
        "lio.",
        positive=(
            "cube_side_length_m",
            "det_range_m",
            "max_auxiliary_skew_s",
            "max_scan_duration_s",
            "match_distance_m",
            "max_imu_gap_s",
            "max_imu_boundary_gap_s",
            "imu_startup_timeout_s",
        ),
        nonneg=(
            "print_interval_s",
            "max_lidar_frame_gap_s",
            "filter_size_map_m",
            "filter_size_surf_m",
            "blind_m",
            "warmup_frames",
        ),
    )
    for name in ("min_imu_samples", "match_iterations", "max_match_failures"):
        if getattr(lio, name) < 1:
            raise ValueError(f"lio.{name} must be >= 1")
    if lio.plane_fit_mode not in {"pca", "svd", "norm_vector"}:
        raise ValueError(f"unsupported lio.plane_fit_mode: {lio.plane_fit_mode!r}")

    body = settings.body_filter
    _check_bounds(body, "body_filter.", positive=("joint_timeout_s",), nonneg=("link_padding_m",))
    if body.enabled and (not str(body.urdf_file) or body.urdf_file == Path()):
        raise ValueError("body_filter.enabled requires body_filter.urdf_file")
    for env in body.envelopes:
        if (
            not env.link.strip()
            or any(not math.isfinite(v) for v in (*env.center_m, *env.half_extents_m))
            or any(h <= 0.0 for h in env.half_extents_m)
        ):
            raise ValueError(f"invalid body_filter.envelopes geometry for {env.link!r}")

    grid = settings.grid
    if (
        not math.isfinite(grid.min_height_m)
        or not math.isfinite(grid.max_height_m)
        or grid.min_height_m > grid.max_height_m
    ):
        raise ValueError("grid.min_height_m must be finite and not exceed grid.max_height_m")
    _check_bounds(
        grid,
        "grid.",
        positive=(
            "resolution_m",
            "height_resolution_m",
            "max_ray_range_m",
            "planar_max_range_m",
            "max_rays",
        ),
        nonneg=("margin_cells", "update_interval_s", "polar_closest_margin_m"),
    )
    if not 1 <= grid.planar_min_observations <= 127:
        raise ValueError("grid.planar_min_observations must be in [1, 127]")
    if not 8 <= grid.polar_bins <= 3600:
        raise ValueError("grid.polar_bins must be in [8, 3600]")
    if not 0.0 <= grid.free_end_margin_m <= 1.0:
        raise ValueError("grid.free_end_margin_m must be in [0, 1] m")
    if not (
        1 <= grid.score_hit <= 127 and 1 <= grid.score_miss <= 127 and -128 <= grid.score_min <= -1
    ):
        raise ValueError("grid score_hit/score_miss/score_min are out of bounds")
    if not 1 <= grid.score_occupied <= grid.score_max <= 127:
        raise ValueError(
            "grid.score_occupied/score_max must satisfy 1 <= score_occupied <= score_max <= 127"
        )

    online = settings.online
    _check_bounds(
        online,
        "online.",
        positive=("voxel_resolution_m", "voxel_max_rays", "map_point_stride"),
        nonneg=("keyframe_dist_m", "keyframe_angle_rad", "free_radius_m"),
    )
    if online.voxel_clear_observations < 2:
        raise ValueError("online.voxel_clear_observations must be >= 2")

    loop = online.loop
    _check_bounds(
        loop,
        "online.loop.",
        positive=(
            "search_radius_m",
            "max_correction_m",
            "max_correction_rad",
            "max_rmse_m",
            "vgicp_resolution_m",
            "vgicp_max_correspondence_distance_m",
        ),
        nonneg=("min_candidate_spacing_m",),
    )
    if not 0.0 < loop.min_inlier_ratio <= 1.0:
        raise ValueError("online.loop.min_inlier_ratio must be in (0, 1]")
    if (
        loop.min_keyframe_gap < 1
        or loop.neighbor_keyframes < 0
        or loop.min_points < 3
        or loop.vgicp_num_threads < 1
    ):
        raise ValueError("online.loop integer counts are out of valid bounds")
    for name in (
        "odom_rot_sigmas_rad",
        "odom_trans_sigmas_m",
        "loop_rot_sigmas_rad",
        "loop_trans_sigmas_m",
    ):
        sig = getattr(loop, name)
        if len(sig) != 3 or any(not math.isfinite(v) or v <= 0.0 for v in sig):
            raise ValueError(f"online.loop.{name} must contain 3 finite positive numbers")
