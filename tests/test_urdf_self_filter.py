"""C++17 UrdfSelfFilterKinematics: tight OBBs, unpadded base_link, and extra gripper envelopes."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot_mapping.capabilities import kernels


def test_tight_obb_does_not_over_inflate_when_rotated_and_base_link_stays_unpadded(
    tmp_path: Path,
) -> None:
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(
        """<robot name="test">
  <link name="base_link">
    <collision><geometry><box size="0.6 0.4 0.2"/></geometry></collision>
  </link>
  <link name="arm_link">
    <collision>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <geometry><box size="0.8 0.08 0.08"/></geometry>
    </collision>
  </link>
  <joint name="shoulder_yaw" type="revolute">
    <parent link="base_link"/>
    <child link="arm_link"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>"""
    )

    fk = kernels.UrdfSelfFilterKinematics(
        str(urdf),
        str(tmp_path),
        0.04,
        [("arm_link", [0.95, 0.0, 0.0], [0.06, 0.05, 0.05])],
    )
    assert fk.base_link == "base_link"
    assert fk.required_joints == {"shoulder_yaw"}
    assert fk.missing_joints({}) == ["shoulder_yaw"]

    # Point 1 cm outside base_link (+0.31 m > 0.30 m half-length) must NOT be removed
    # because root base_link is unpadded, even though link_padding_m=0.04.
    # Rotate arm_link by 45 degrees in XY: its center is along (1/sqrt2, 1/sqrt2).
    # A nearby environment point at (0.55, 0.20, 0.50) lies well inside the naive AABB
    # of the rotated arm, yet ~0.25 m sideways from the actual 45-deg arm axis -> kept!
    angle = math.pi / 4.0
    c = math.cos(angle)
    pts = np.array(
        [
            [0.29, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # inside base_link -> remove
            [0.31, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # 1 cm outside base_link -> keep
            [0.5 * c, 0.5 * c, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # inside rotated arm -> remove
            [0.95 * c, 0.95 * c, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # inside gripper envelope -> remove
            [0.55, 0.20, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0],  # inside AABB, outside OBB -> keep!
        ],
        dtype=np.float32,
    )
    kept, removed, missing = fk.filter_points(pts, np.eye(4), {"shoulder_yaw": angle})
    assert missing == []
    assert removed == 3
    assert len(kept) == 2
    np.testing.assert_allclose(kept[:, :3], [[0.31, 0.0, 0.0], [0.55, 0.20, 0.5]], atol=1e-5)


def test_real_g2_robot_model_loads_stl_meshes_and_gripper_envelopes() -> None:
    ws = Path(os.environ.get("AGI_WS") or Path(__file__).resolve().parents[2])
    model_yaml = ws / "assets/robot_models/g2_t2_crs/model.yaml"
    if not model_yaml.is_file():
        pytest.skip("G2 shared assets not present on this machine")
    manifest = yaml.safe_load(model_yaml.read_text(encoding="utf-8"))
    pkg_path = model_yaml.parent / manifest["package_path"]
    assert set(manifest["variants"]) == {
        "base",
        "base_basket",
        "omnipicker",
        "omnipicker_basket",
        "umi",
        "umi_basket",
    }
    for vname, variant in manifest["variants"].items():
        urdf_path = model_yaml.parent / variant["urdf_file"]
        gripper_cfg = manifest["grippers"][variant["gripper"]]
        envelopes = [
            (e["link"], e["center_m"], e["half_extents_m"])
            for e in gripper_cfg.get("self_filter_envelopes", [])
        ]
        fk = kernels.UrdfSelfFilterKinematics(str(urdf_path), str(pkg_path), 0.04, envelopes)
        assert fk.bound_count >= len(envelopes) + 10, f"variant {vname} bound count too small"
        zero_joints = {name: 0.0 for name in fk.required_joints}
        assert fk.missing_joints(zero_joints) == []
