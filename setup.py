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


setup(
    ext_modules=[
        Extension(
            "robot_mapping._ray_native",
            ["csrc/ray_native.cpp"],
            depends=[
                "csrc/polar_grid.hpp",
                "csrc/urdf_self_filter.hpp",
            ],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17"],
        )
    ],
    cmdclass={"build_ext": CcacheBuildExt},
)
