from pathlib import Path

import numpy as np
import pytest

from picaso.experimental import RadtranPhase, interface


@pytest.fixture
def bundle(monkeypatch):
    reference = Path(__file__).resolve().parents[3] / "reference"
    monkeypatch.setenv("picaso_refdata", str(reference))
    monkeypatch.setenv("PYSYN_CDBS", str(reference / "stellar_grids"))

    from picaso import justdoit

    return justdoit.inputs()


@pytest.mark.parametrize(
    "phase_kwargs, effective_counts",
    [
        ({}, (5, 1)),
        ({"num_gangle": 14}, (7, 1)),
        ({"num_gangle": 16}, (8, 1)),
        ({"phase": np.pi / 2, "num_gangle": 8, "num_tangle": 4}, (8, 4)),
        ({"num_gangle": 8, "num_tangle": 8, "symmetry": True}, (4, 4)),
    ],
)
def test_adapter_preserves_prepared_disk_geometry(bundle, phase_kwargs, effective_counts):
    bundle.phase_angle(**phase_kwargs)
    disco = bundle.inputs["disco"]

    phase = interface.bundle_to_phase(bundle)

    assert (phase.effective_numg, phase.effective_numt) == effective_counts
    assert phase.phase_angle == bundle.inputs["phase_angle"]
    assert phase.cos_theta == disco["cos_theta"]
    for name in ("gangle", "gweight", "tangle", "tweight", "ubar0", "ubar1", "latitude", "longitude"):
        np.testing.assert_array_equal(getattr(phase, name), disco[name])


@pytest.mark.parametrize("requested, effective", [(10, 5), (14, 7), (16, 8)])
def test_direct_phase_constructor_reduces_raw_counts(requested, effective):
    phase = RadtranPhase(numg=requested, numt=1)
    assert phase.numg == requested
    assert (phase.effective_numg, phase.effective_numt) == (effective, 1)


@pytest.mark.parametrize(
    "settings, error",
    [
        ({"rt_method": "SH"}, "experimental.*rt_method.*toon"),
        ({"get_lvl_flux": True}, "experimental.*get_lvl_flux"),
    ],
)
def test_adapter_rejects_unsupported_solver_settings(bundle, settings, error):
    bundle.approx(**settings)
    with pytest.raises(ValueError, match=error):
        interface.bundle_to_settings(bundle)
