"""Algorithm defaults live in generic.json; user files overlay robot and switches."""

import json
from dataclasses import is_dataclass, replace
from importlib.resources import files

import pytest

from robot_mapping.config import (
    algorithm_profile,
    load_settings,
    profile_from_settings,
    resolve_profile,
    settings_from_profile,
    validate_settings,
)


def test_algorithm_defaults_exclude_robot_source_and_session():
    profile = algorithm_profile()
    assert "robot" not in profile
    assert "source" not in profile
    assert "session" not in profile
    assert "time_source" not in profile["lio"]
    assert "mode" not in profile["body_filter"]
    assert "front" not in profile["body_filter"]
    assert "ray_clearing" not in profile["grid"]
    assert not ({"live_png", "live_http_port", "live_refresh_hz"} & profile["online"].keys())
    assert profile["lio"]["filter_size_map"] == 0.15
    assert profile["body_filter"]["enabled"] is False


def test_empty_user_overlay_merges_algorithm_knobs():
    overlay = json.loads(files("robot_mapping.resources").joinpath("user.json").read_text())
    assert "lio" not in overlay
    assert overlay["robot"]["imu_from_lidar"] is None
    merged = resolve_profile(overlay)
    assert merged["lio"]["filter_size_map"] == 0.15
    assert merged["body_filter"]["enabled"] is False
    assert merged["robot"]["imu_frame_id"] == ""


def test_partial_overlay_keeps_algorithm_defaults():
    overlay = {"lio": {"lidar": "both", "lidar_ready": 2.0}, "body_filter": {"enabled": True}}
    merged = resolve_profile(overlay)
    assert merged["lio"]["lidar"] == "both"
    assert merged["lio"]["lidar_ready"] == 2.0
    assert merged["lio"]["filter_size_map"] == 0.15
    assert merged["lio"]["cube_side_length"] == 1000.0
    assert merged["body_filter"]["enabled"] is True
    assert resolve_profile(merged) == merged


def test_load_settings_reads_overlay_on_defaults(tmp_path):
    path = tmp_path / "overlay.json"
    path.write_text(
        json.dumps(
            {
                "lio": {"lidar": "both", "lidar_ready": 2.0},
                "body_filter": {"enabled": True},
            }
        )
    )
    settings = load_settings(path)
    assert settings.lio.filter_size_map == 0.15
    assert settings.lio.lidar == "both"
    assert settings.lio.lidar_ready == 2.0
    assert settings.body_filter.enabled is True


def test_load_shared_model_paths_and_keep_algorithm_settings_pure(tmp_path, monkeypatch):
    monkeypatch.setenv("AGI_WS", str(tmp_path))
    models = tmp_path / "assets" / "robot_models"
    models.mkdir(parents=True)
    (models / "model.yaml").write_text(
        "package_path: share\n"
        "chassis_file: chassis.yaml\n"
        "body_file: body.yaml\n"
        "default_variant: stellar_umi\n"
        "variants:\n"
        "  stellar_umi:\n"
        "    urdf_file: share/robot.urdf\n"
        "    identified_urdf_file: share/robot_identified.urdf\n"
        "    srdf_file: share/robot.srdf\n"
    )
    config = tmp_path / "mapping.yaml"
    config.write_text(
        "session: {maps_root: '${AGI_WS}/assets/maps/builds', live_http_port: 8080, live_png: false, "
        "recording: {enabled: false, root: '${AGI_WS}/assets/recordings/mapping', queue_size: 8}}\n"
        "body_filter: {robot_model: '${AGI_WS}/assets/robot_models/model.yaml'}\n"
    )
    settings = load_settings(config)
    assert not hasattr(settings, "maps_root")
    assert not hasattr(settings.online, "live_http_port")
    assert settings.body_filter.urdf_file == models / "share/robot.urdf"
    assert settings.body_filter.package_path == models / "share"


@pytest.mark.parametrize(
    "bad_manifest",
    [
        "urdf_file: share/robot.urdf\npackage_path: share\n",
        "package_path: share\ndefault_variant: missing\nvariants:\n  a: {urdf_file: share/r.urdf}\n",
        "package_path: share\ndefault_variant: a\nextra: 1\nvariants:\n  a: {urdf_file: share/r.urdf}\n",
        "package_path: share\ndefault_variant: a\nvariants:\n  a: {urdf_file: share/r.urdf, bad: 1}\n",
    ],
)
def test_robot_model_manifest_rejects_invalid_schema(tmp_path, bad_manifest):
    model = tmp_path / "model.yaml"
    model.write_text(bad_manifest)
    config = tmp_path / "mapping.yaml"
    config.write_text(f"body_filter: {{robot_model: '{model}'}}\n")
    with pytest.raises(ValueError):
        load_settings(config)


def test_shared_robot_extrinsics_resolves_and_inlines_for_snapshots(tmp_path, monkeypatch):
    monkeypatch.setenv("AGI_WS", str(tmp_path))
    cal_dir = tmp_path / "assets" / "calibrations" / "g2_t2_crs"
    cal_dir.mkdir(parents=True)
    eye = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    ext_file = cal_dir / "extrinsics.yaml"
    ext_file.write_text(
        json.dumps(
            {
                "calibration_source": "unit-test",
                "imu_frame_id": "imu_front",
                "lidar_to_base": {"front": eye, "back": eye},
                "imu_from_lidar": eye,
            }
        )
    )
    config = tmp_path / "mapping.yaml"
    config.write_text(
        "robot:\n  extrinsics: ${AGI_WS}/assets/calibrations/g2_t2_crs/extrinsics.yaml\n"
    )
    raw = {"robot": {"extrinsics": "${AGI_WS}/assets/calibrations/g2_t2_crs/extrinsics.yaml"}}
    settings = load_settings(config)
    snapshot = profile_from_settings(settings, raw)
    assert snapshot["robot"]["imu_frame_id"] == "imu_front"
    assert snapshot["robot"]["lidar_to_base"]["front"] == eye
    assert snapshot["robot"]["imu_from_lidar"] == eye
    assert snapshot["robot"]["extrinsics"] == "${AGI_WS}/assets/calibrations/g2_t2_crs/extrinsics.yaml"

    # Offline replay on another machine works when matrices are already inlined even if asset path is absent.
    ext_file.unlink()
    replayed_settings = settings_from_profile(snapshot, tmp_path / "manifest.json")
    replayed = profile_from_settings(replayed_settings, snapshot)
    assert replayed["robot"]["lidar_to_base"]["front"] == eye

    # Live config without inlined matrices fails fast if the shared extrinsics file is missing.
    with pytest.raises(FileNotFoundError, match="找不到共享外参配置"):
        load_settings(config)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("grid: {resoluton: 0.12}", "grid.resoluton"),
        ('online: {loop: {enabled: "false"}}', "online.loop.enabled must be true or false"),
        ("robot: {}\nrobot: {}\n", "duplicate key robot"),
        ("lio: {time_source: header}", "lio.time_source"),
        ("body_filter: {mode: box}", "body_filter.mode"),
        ("grid: {ray_clearing: false}", "grid.ray_clearing"),
        ("online: {live_http_port: 8080}", "online.live_http_port"),
        (
            'session: {recording: {enabled: "true"}}',
            "session.recording.enabled must be true or false",
        ),
        ("session: {recording: {unknown_key: 1}}", "session.recording.unknown_key"),
        ("effective_settings: {}", "effective_settings"),
    ],
)
def test_configuration_rejects_unknown_removed_keys_and_invalid_booleans(tmp_path, text, message):
    path = tmp_path / "mapping.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_settings(path)


def test_profile_snapshot_roundtrips_all_algorithm_overrides(tmp_path):
    path = tmp_path / "config.json"
    user = {
        "session": {"maps_root": str(tmp_path / "maps"), "live_png": False, "live_http_port": 0},
        "robot": {"imu_frame_id": "robot_imu"},
        "source": {"clock_id": "sensor"},
    }
    original = json.dumps(user, sort_keys=True)
    base = settings_from_profile(user, path)

    def perturb_fields(section):
        changed_fields = {}
        for name, value in vars(section).items():
            if is_dataclass(value):
                changed_fields[name] = perturb_fields(value)
            elif isinstance(value, bool):
                changed_fields[name] = not value
            elif isinstance(value, int):
                changed_fields[name] = value + 1
            elif isinstance(value, float):
                changed_fields[name] = value + 0.001
            elif isinstance(value, tuple):
                changed_fields[name] = tuple(sigma + 0.001 for sigma in value)
        return replace(section, **changed_fields)

    changed = perturb_fields(base)
    settings = replace(
        changed,
        lio=replace(changed.lio, lidar="back", imu="back"),
        body_filter=replace(
            changed.body_filter,
            urdf_file=tmp_path / "model.urdf",
            package_path=tmp_path / "models",
        ),
    )
    snapshot = profile_from_settings(settings, user)
    path.write_text(json.dumps(snapshot))
    assert load_settings(path) == settings
    assert snapshot["session"] == user["session"]
    assert snapshot["robot"] == user["robot"] and snapshot["source"] == user["source"]
    assert json.dumps(user, sort_keys=True) == original


@pytest.mark.parametrize("budget", [None, 512])
def test_voxel_budget_is_independent_of_grid_budget_and_roundtrips(tmp_path, budget):
    profile = {"grid": {"max_rays": 8192}}
    if budget is not None:
        profile["online"] = {"voxel_max_rays": budget}
    path = tmp_path / "config.json"
    settings = settings_from_profile(profile, path)
    validate_settings(settings)
    assert settings.grid.max_rays == 8192
    assert settings.online.voxel_max_rays == (2048 if budget is None else budget)
    snapshot = profile_from_settings(settings, profile)
    assert snapshot["online"]["voxel_max_rays"] == settings.online.voxel_max_rays
    assert settings_from_profile(snapshot, path) == settings


@pytest.mark.parametrize("budget", [0, -1, None])
def test_voxel_budget_must_be_positive(budget):
    with pytest.raises(ValueError, match="voxel_max_rays"):
        validate_settings(settings_from_profile({"online": {"voxel_max_rays": budget}}, "unused"))


def test_invalid_free_space_mode_rejected():
    with pytest.raises(ValueError, match="free_space_mode"):
        validate_settings(settings_from_profile({"grid": {"free_space_mode": "any"}}, "unused"))


@pytest.mark.parametrize("value", [0, 128, 2.5, True, "4", None])
def test_invalid_projected_observation_count_rejected(value):
    with pytest.raises(ValueError, match="projected_min_observations"):
        validate_settings(
            settings_from_profile({"grid": {"projected_min_observations": value}}, "unused")
        )


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), None])
def test_invalid_projected_range_rejected(value):
    with pytest.raises(ValueError, match="projected_max_range"):
        validate_settings(settings_from_profile({"grid": {"projected_max_range": value}}, "unused"))


@pytest.mark.parametrize(
    "grid, message",
    [
        ({"score_hit": 2.5}, "grid.score_hit"),
        ({"score_occupied": 9}, "grid.score_occupied"),
        ({"score_min": 1}, "grid.score_min"),
        ({"score_miss": None}, "score_miss"),
    ],
)
def test_invalid_score_rules_rejected_without_truncation(grid, message):
    with pytest.raises(ValueError, match=message):
        validate_settings(settings_from_profile({"grid": grid}, "unused"))


def test_score_rules_reach_the_grid():
    profile = {"grid": {"score_max": 4, "score_miss": 2}}
    settings = settings_from_profile(profile, "unused")
    validate_settings(settings)
    assert (settings.grid.score_hit, settings.grid.score_miss) == (2, 2)
    assert (settings.grid.score_max, settings.grid.score_min, settings.grid.score_occupied) == (
        4,
        -4,
        3,
    )


def test_projection_defaults_are_explicit():
    settings = settings_from_profile({"grid": {"max_ray_range": 12.0}}, "unused")
    assert settings.grid.projected_min_observations == 2
    assert settings.grid.projected_max_range == 30.0
