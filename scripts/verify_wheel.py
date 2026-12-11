"""Install a wheel in a temporary target and exercise it outside the source tree.

Uses the caller interpreter's existing dependencies; never installs dependencies
or changes its environment.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main() -> None:
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--native"):
        raise SystemExit(
            "Usage: python scripts/verify_wheel.py dist/robot_mapping-*.whl [--native]"
        )
    wheel = Path(sys.argv[1]).resolve(strict=True)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for forbidden in (
            "g2_omnipicker",
            "g2_t2_crs",
            "robot_mapping/resources/",
            "robot_mapping/adapters/",
            "robot_mapping/storage/",
            "robot_mapping/view/",
        ):
            assert not any(forbidden in name for name in names), forbidden
        assert any("_ray_native" in name for name in names), "missing compiled _ray_native"

    with tempfile.TemporaryDirectory(prefix="robot-mapping-wheel-") as scratch:
        root = Path(scratch)
        target = root / "site"
        uv_bin = shutil.which("uv")
        install_cmd = (
            [
                uv_bin,
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--python",
                sys.executable,
                "--target",
                str(target),
                str(wheel),
            ]
            if uv_bin
            else [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--target",
                str(target),
                str(wheel),
            ]
        )
        subprocess.run(install_cmd, check=True, cwd=root)
        script = r"""
import importlib, importlib.abc, json, sys
from pathlib import Path
import numpy as np

target = Path(sys.argv[1])
sys.path.insert(0, str(target))

class NoApplication(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'move_odom', 'wholebody', 'agibot_gdk', 'robot_mapping_gdk', 'robot_hal'}:
            raise AssertionError('Application dependency: ' + fullname)

sys.meta_path.insert(0, NoApplication())

import robot_mapping
from robot_mapping.capabilities import check_environment, kernels
from robot_mapping.online_map import OnlineMap, SE3Pose

assert Path(robot_mapping.__file__).is_relative_to(target)
assert kernels.API_VERSION == 11

mapping = OnlineMap()
rays = np.array([[0.0, 0.0, 0.5, 2.0, 2.0, 0.5]], dtype=np.float64)
assert mapping.ingest_local_points(SE3Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), [[2.0, 2.0, 0.5]], rays=rays, stamp=1.0)
assert mapping.ingest_local_points(SE3Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), [[2.0, 2.0, 0.5]], rays=rays, stamp=2.5)
assert mapping.grid.occupied_count() == 1
assert not ({'gtsam', 'pygicp', 'fastlio2', 'scipy', 'PIL', 'matplotlib'} & set(sys.modules))

model = Path('robot.urdf')
model.write_text('<robot name="test"><link name="base_link"><collision><geometry><box size="1 1 1"/></geometry></collision></link></robot>')
fk = kernels.UrdfSelfFilterKinematics(str(model), '.', 0.04, [])
pts = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
kept, removed, missing = fk.filter_points(pts, np.eye(4), {})
assert removed == 1 and len(kept) == 1 and not missing

values, spec = mapping.snapshot_grid()
assert values.shape == (spec.height, spec.width)

if sys.argv[2] == '--native':
    check_environment(require_native=True, require_loop=True)

print(json.dumps({
    'wheel_import': str(robot_mapping.__file__),
    'isolated_core': 'PASS',
    'native_doctor': 'PASS' if sys.argv[2] == '--native' else 'NOT_REQUESTED',
}))
"""
        native = "--native" if len(sys.argv) == 3 else ""
        result = subprocess.run(
            [sys.executable, "-I", "-c", script, str(target), native],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        print(result.stdout)
    print(
        json.dumps(
            {
                "wheel": str(wheel),
                "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "relocation": "PASS",
                "dependencies_installed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
