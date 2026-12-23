"""Check both optional dependency boundaries in clean interpreters."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_native_without_interface_dependencies(opacity_file, tmp_path):
    pytest.importorskip("jax")
    env = dict(os.environ, JAX_PLATFORMS="cpu", XDG_CONFIG_HOME=str(tmp_path),
               XDG_DATA_HOME=str(tmp_path))
    env.pop("JAX_ENABLE_X64", None)
    env.pop("picaso_refdata", None)
    env.pop("PYSYN_CDBS", None)
    script = """
import sys
import numpy as np
for package in ("astropy", "pandas", "virga", "synphot", "stsynphot"):
    sys.modules[package] = None
from picaso import experimental_jax as rt
assert "picaso.justdoit" not in sys.modules
assert not hasattr(rt, "interface") and not hasattr(rt, "opannection")
with rt.Radtran(sys.argv[1], ["CO2"]) as model:
    result = model.transmission_spectrum(
        rt.Atmosphere([0.01, 0.1, 1.], [240., 260., 300.], [[1., 1., 1.]]),
        rt.Planet(1., 1.), star=rt.Star(1.))
    assert model.dtype == result.transit_depth.dtype == np.dtype("float32")
    assert np.isfinite(result.transit_depth).all()
"""
    subprocess.run([sys.executable, "-c", script, str(opacity_file())], env=env, check=True)


def test_picaso_without_jax(opacity_file):
    pytest.importorskip("virga")
    reference = Path(__file__).resolve().parents[2] / "reference"
    env = dict(os.environ, picaso_refdata=str(reference), NUMBA_NUM_THREADS="1")
    script = """
import sys
sys.modules["jax"] = None
import numpy as np
import pandas as pd
import astropy.units as u
from picaso import justdoit as jdi
case = jdi.inputs(calculation="brown")
case.gravity(radius=1, radius_unit=u.R_earth, mass=1, mass_unit=u.M_earth)
case.atmosphere(df=pd.DataFrame(dict(pressure=[0.01, 0.1, 1.], temperature=[240., 260., 300.], CO2=1.)))
opacity = jdi.opannection(filename_db=sys.argv[1], query_method="linear")
try:
    result = case.spectrum(opacity, calculation="thermal")
    assert np.isfinite(result["thermal"]).all()
    assert "picaso.experimental_jax" not in sys.modules
finally:
    opacity.close()
"""
    subprocess.run([sys.executable, "-c", script, str(opacity_file())], env=env, check=True)
