"""Mandatory native kernels and optional backend capability diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

from robot_mapping import _ray_native as kernels

if getattr(kernels, "API_VERSION", 0) != 11:
    raise RuntimeError(
        f"robot_mapping._ray_native API mismatch (got {getattr(kernels, 'API_VERSION', 0)}, expected 11); "
        "rebuild robot_mapping with `setup.py build_ext --inplace`"
    )


def load_gtsam() -> ModuleType:
    import gtsam

    if not hasattr(gtsam, "Pose3") or not hasattr(gtsam, "ISAM2"):
        raise RuntimeError("GTSAM requires Pose3 and ISAM2 bindings")
    return gtsam


def load_pygicp() -> ModuleType:
    import pygicp

    if not getattr(pygicp, "mapping_gil_released", False) or not hasattr(
        getattr(pygicp, "FastVGICP", None), "has_converged"
    ):
        raise RuntimeError("VGICP requires the convergence/GIL patched binding")
    return pygicp


def load_fastlio2(*, require_rays: bool = True) -> ModuleType:
    import fastlio2

    if not fastlio2.native_available():
        raise RuntimeError("FAST-LIO2 native backend is unavailable")
    from fastlio2 import _fastlio2

    if not getattr(_fastlio2, "SCAN_BODY_POINTS_VERSION", 0):
        raise RuntimeError("FAST-LIO2 requires the frame point-cloud export interface")
    if not getattr(_fastlio2, "LIDAR_UPDATE_VALIDITY_VERSION", 0):
        raise RuntimeError(
            "FAST-LIO2 requires the lidar update validity/map insertion guard; rebuild fastlio2"
        )
    if require_rays and not getattr(_fastlio2, "SCAN_BODY_RAYS_VERSION", 0):
        raise RuntimeError("ray clearing requires deskewed ray export; rebuild fastlio2")
    return fastlio2


def _available(loader: Callable[[], ModuleType]) -> bool:
    try:
        loader()
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def gtsam_available() -> bool:
    return _available(load_gtsam)


def pygicp_available() -> bool:
    return _available(load_pygicp)


def fastlio2_available() -> bool:
    return _available(load_fastlio2)


def check_environment(
    *, require_native: bool = False, require_loop: bool = False
) -> dict[str, Any]:
    """Return runtime backend diagnostics and enforce requested native/loop requirements."""
    import sys

    import numpy as np
    import yaml

    fastlio_ok = fastlio2_available()
    pygicp_ok = pygicp_available()
    gtsam_ok = gtsam_available()
    report = {
        "python": sys.executable,
        "robot_mapping": str(__file__),
        "numpy": np.__version__,
        "pyyaml": yaml.__version__,
        "ray_native_api": int(kernels.API_VERSION),
        "fastlio2": fastlio_ok,
        "pygicp": pygicp_ok,
        "gtsam": gtsam_ok,
    }
    missing: list[str] = []
    if require_native and not fastlio_ok:
        missing.append("fastlio2")
    if require_loop and not (pygicp_ok and gtsam_ok):
        if not pygicp_ok:
            missing.append("pygicp")
        if not gtsam_ok:
            missing.append("gtsam")
    if missing:
        raise RuntimeError(f"missing required mapping backends: {', '.join(missing)}")
    return report
