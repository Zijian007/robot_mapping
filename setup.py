"""Mandatory standalone C++17 ray, voxel, and URDF FK self-filter kernels."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pybind11
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _usable_ccache() -> str | None:
    if os.environ.get("ROBOT_MAPPING_NO_CCACHE") or os.environ.get("CCACHE_DISABLE"):
        return None
    ccache = shutil.which("ccache")
    if not ccache:
        return None
    try:
        for setting in ("cache_dir", "temporary_dir"):
            value = subprocess.check_output(
                [ccache, "-k", setting], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if not value:
                return None
            directory = Path(value)
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass
    except (OSError, subprocess.SubprocessError):
        return None
    return ccache


class CcacheBuildExt(build_ext):
    """Wrap C++ compilation with ccache when installed and writable."""

    def build_extensions(self) -> None:
        ccache = _usable_ccache()
        if ccache:
            os.environ.setdefault("CCACHE_NOHASHDIR", "1")
            for attr in ("compiler_cxx", "compiler_so", "compiler_so_cxx"):
                command = getattr(self.compiler, attr, None)
                if command and os.path.basename(command[0]) != "ccache":
                    setattr(self.compiler, attr, [ccache, *command])
        super().build_extensions()


def _robot_hal_include_dir() -> tuple[Path, Path]:
    """Locate the pure C++17 robot_hal URDF geometry header at compile time."""
    root = Path(__file__).resolve().parent
    candidates: list[Path] = []
    if explicit := os.environ.get("ROBOT_HAL_INCLUDE_DIR", "").strip():
        candidates.append(Path(explicit))
    if ws := os.environ.get("AGI_WS", "").strip():
        candidates.append(Path(ws) / "robot_hal" / "cpp" / "include")
    candidates.append(root.parent / "robot_hal" / "cpp" / "include")
    candidates.append(Path("/usr/local/include"))
    for include_dir in candidates:
        header = include_dir / "robot_hal" / "geometry" / "urdf_self_filter.hpp"
        if header.is_file():
            return include_dir.resolve(), header.resolve()
    searched = ", ".join(str(p) for p in candidates)
    raise RuntimeError(
        "Missing robot_hal/geometry/urdf_self_filter.hpp; set ROBOT_HAL_INCLUDE_DIR or AGI_WS "
        f"(searched: {searched})"
    )


_HAL_INCLUDE_DIR, _HAL_URDF_HEADER = _robot_hal_include_dir()

setup(
    ext_modules=[
        Extension(
            "robot_mapping._ray_native",
            ["csrc/ray_native.cpp"],
            depends=[
                "csrc/polar_grid.hpp",
                "csrc/urdf_self_filter.hpp",
                str(_HAL_URDF_HEADER),
            ],
            include_dirs=[pybind11.get_include(), str(_HAL_INCLUDE_DIR)],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17"],
        )
    ],
    cmdclass={"build_ext": CcacheBuildExt},
)
