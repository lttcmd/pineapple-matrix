"""
Build the native C++ scoring extension.

Usage (requires Visual Studio Build Tools on Windows, or GCC on Linux/macOS):

    pip install pybind11
    cd backend/poker/_scoring_ext
    python setup.py build_ext --inplace

The compiled .pyd (Windows) or .so (Linux/macOS) will be placed in this
directory and automatically imported by ofc_scoring.py.

If the extension is not compiled, ofc_scoring.py silently falls back to
pure Python — so this is purely optional.
"""
from pathlib import Path

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext
except ImportError:
    raise SystemExit("pybind11 not installed. Run:  pip install pybind11")

from setuptools import setup

ext = Pybind11Extension(
    "_scoring_ext",
    sources=["scoring.cpp"],
    cxx_std=17,
    include_pybind11=True,
)

setup(
    name="_scoring_ext",
    version="0.1.0",
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
)
