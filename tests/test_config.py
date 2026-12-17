"""Configuration schema, explicit unit suffixes, duplicate-key rejection, and fail-fast validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from robot_mapping.config import (
    load_mapping_yaml,
    load_settings,
    settings_from_mapping,
    settings_to_dict,
    validate_settings,
)
from robot_mapping.settings import MappingSettings


def test_default_settings_roundtrip_with_unit_suffixes() -> None:
    defaults = load_settings()
    assert defaults == MappingSettings()
    serialized = settings_to_dict(defaults)
    restored = settings_from_mapping(serialized)
    assert restored == defaults


def test_esti_plane_is_supported() -> None:
    assert (
        settings_from_mapping({"lio": {"plane_fit_mode": "esti_plane"}}).lio.plane_fit_mode
        == "esti_plane"
    )


def test_extends_single_level_and_rejects_chained_inheritance(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("lio:\n  primary_lidar: front\n  blind_m: 0.6\ngrid:\n  max_rays: 4096\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\ngrid:\n  planar_max_range_m: 8.0\n")

    settings = load_settings(child)
    assert settings.lio.blind_m == 0.6
    assert settings.grid.max_rays == 4096
    assert settings.grid.planar_max_range_m == 8.0

    grandchild = tmp_path / "grand.yaml"
    grandchild.write_text("extends: child.yaml\n")
    with pytest.raises(ValueError, match="one base configuration"):
        load_mapping_yaml(grandchild)


def test_duplicate_yaml_keys_fail_fast(tmp_path: Path) -> None:
    bad = tmp_path / "dup.yaml"
    bad.write_text("grid:\n  max_rays: 1024\n  max_rays: 2048\n")
    with pytest.raises(ValueError, match="duplicate key"):
        load_settings(bad)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"session": {"live_http_port": 8080}}, "unknown mapping setting: session"),
        ({"robot": {"imu_frame_id": "imu"}}, "unknown mapping setting: robot"),
        ({"lio": {"plane_fit_mode": "svd"}}, "lio.plane_fit_mode"),
        ({"lio": {"plane_fit_mode": "norm_vector"}}, "lio.plane_fit_mode"),
        ({"lio": {"lidar_ready": 2.0}}, "unknown mapping setting: lio.lidar_ready"),
        ({"grid": {"min_height": 0.1}}, "unknown mapping setting: grid.min_height"),
        ({"grid": {"max_rays": 2048.5}}, "grid.max_rays must be an integer"),
        ({"grid": {"max_rays": True}}, "grid.max_rays must be an integer"),
        ({"grid": {"resolution_m": True}}, "grid.resolution_m must be a finite number"),
        ({"online": {"voxel_clearing": "yes"}}, "online.voxel_clearing must be true or false"),
        ({"lio": {"primary_lidar": "front", "auxiliary_lidars": ["front"]}}, "must not repeat"),
        ({"grid": {"min_height_m": 2.0, "max_height_m": 1.0}}, "min_height_m"),
        ({"grid": {"score_occupied": 10, "score_max": 4}}, "score_occupied/score_max"),
        ({"online": {"loop": {"min_inlier_ratio": 0.0}}}, "min_inlier_ratio"),
        ({"body_filter": {"enabled": True}}, "requires body_filter.urdf_file"),
    ],
)
def test_strict_schema_and_validation_rejects_bad_configs(payload: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        settings_from_mapping(payload)


def test_validate_settings_catches_programmatic_invalid_replacement() -> None:
    bad = replace(MappingSettings(), grid=replace(MappingSettings().grid, polar_bins=4))
    with pytest.raises(ValueError, match="polar_bins"):
        validate_settings(bad)
