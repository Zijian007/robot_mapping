"""Optional standalone ray kernels; no PCL, Eigen, SDK or LIO dependency."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pybind11
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _usable_ccache() -> str | None:
    if os.environ.get("ROBOT_MAPPING_NO_CCACHE"):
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
    """Wrap C++ compilation with ccache when installed and writable, unless disabled."""

    def build_extensions(self) -> None:
        ccache = _usable_ccache()
        if ccache:
            # Allow cache hits across ephemeral `pip wheel` temp directories.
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
                "csrc/grid_update.hpp",
                "csrc/point_preprocess.hpp",
                "csrc/polar_update.hpp",
            ],
            include_dirs=[pybind11.get_include()],
            language="c++",
            # A failed native build must fail the install; silently falling back to the
            # NumPy kernels changes performance. Opt out explicitly on toolchain-less hosts.
            optional=bool(os.environ.get("ROBOT_MAPPING_OPTIONAL_NATIVE")),
            extra_compile_args=["-O3", "-std=c++17", "-ffp-contract=off"],
        )
    ],
    cmdclass={"build_ext": CcacheBuildExt},
)
