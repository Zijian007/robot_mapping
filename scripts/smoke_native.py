"""Check this editable robot_mapping installation in a fresh interpreter."""

from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np

import robot_mapping
from robot_mapping.capabilities import kernels


def main() -> None:
    expected = Path(__file__).resolve().parents[1] / "src/robot_mapping/__init__.py"
    if not robot_mapping.__file__ or not expected.samefile(robot_mapping.__file__):
        raise RuntimeError(f"Expected {expected}, imported {robot_mapping.__file__}")
    if not isinstance(kernels.__loader__, ExtensionFileLoader):
        raise RuntimeError(f"Expected native extension: {kernels.__file__}")

    # Importing capabilities enforces the required _ray_native API version.
    store = kernels.VoxelStore(resolution_m=1.0)
    store.add_points(np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [1.2, 0.2, 0.3]]))
    keys = store.keys()
    np.testing.assert_array_equal(keys[keys[:, 0].argsort()], [[0, 0, 0], [1, 0, 0]])


if __name__ == "__main__":
    main()
