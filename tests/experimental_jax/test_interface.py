"""Exercise the optional interface through PICASO's public inputs API."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
pd = pytest.importorskip("pandas")
u = pytest.importorskip("astropy.units")
pytest.importorskip("virga")

from picaso import justdoit as jdi
from picaso.experimental_jax import Atmosphere, Clouds, Planet, Star, Radtran, interface


@pytest.fixture
def case(monkeypatch, tmp_path, atmosphere):
    reference = str(Path(__file__).resolve().parents[2] / "reference")
    monkeypatch.setenv("picaso_refdata", reference)
    monkeypatch.setattr(jdi, "__refdata__", reference)
    p, t, mixing = atmosphere
    bundle = jdi.inputs()
    bundle.gravity(radius=1, radius_unit=u.R_earth, mass=1, mass_unit=u.M_earth)
    bundle.atmosphere(df=pd.DataFrame(dict(pressure=p, temperature=t, N2=mixing[0], CO2=mixing[1])))
    return bundle


def set_star(case, opacity, tmp_path, **kwargs):
    # A local stellar spectrum keeps the integration tests independent of stellar grids.
    path = tmp_path / "star.txt"
    wave = np.linspace(0.25, 2.5, 300)
    np.savetxt(path, np.column_stack((wave, 1.e12 * wave)))
    case.star(opacity, filename=str(path), w_unit="um", f_unit="erg / (s cm3)", **kwargs)


def test_transmission(case, atmosphere, opacity_file, tmp_path):
    path = opacity_file()
    with interface.opannection(path, wave_range=(0.75, 1.75), opacity_mode="streamed_cached") as opacity:
        np.testing.assert_array_equal(opacity.wno, 1.e4 / np.array([1.5, 1.25, 1.]))
        set_star(case, opacity, tmp_path, radius=1, radius_unit=u.R_sun)
        assert opacity._model is None
        result = case.spectrum(opacity, calculation="transmission")
        assert set(result) == {"wavenumber", "transit_depth"}
        np.testing.assert_array_equal(result["wavenumber"], opacity.wno)
        model = opacity._model
        profile = case.inputs["atmosphere"]["profile"]
        changed = profile[["temperature", "pressure", "CO2", "N2"]].copy()
        changed["temperature"] += 20
        case.atmosphere(df=changed, exclude_mol={"CO2": "line"})
        case.approx(p_reference=0.2)
        case.inputs["star"]["tlse"] = dict(wno=opacity.wno, epsilon=np.array([1., 1.1, 1.2]))
        second = case.spectrum(opacity, calculation="transmission")
        assert opacity._model is model
        with Radtran(path, ["N2", "CO2"], wavelength_range=(1., 1.5)) as native:
            p, t, mixing = atmosphere
            for observed, column, exclusion, factor in [
                (result, Atmosphere(*atmosphere), None, 1.),
                (second, Atmosphere(p, t + 20, mixing, 0.2), {"CO2": "line"}, [1., 1.1, 1.2]),
            ]:
                expected = native.transmission_spectrum(column, Planet(1., 1.), star=Star(1.),
                                                        exclude_mol=exclusion)
                np.testing.assert_allclose(observed["transit_depth"], expected.transit_depth[::-1] * np.asarray(factor),
                                           rtol=1.e-12)
        case.atmosphere(df=profile.assign(He=0.01))
        case.spectrum(opacity, calculation="transmission")
        assert opacity._model is not model
        assert model._source._datasets is None
    assert opacity._model is None


def test_patchy_transmission(case, atmosphere, opacity_file):
    path = opacity_file()
    opacity = interface.opannection(path, tile_size=3)
    case.inputs["star"]["radius"] = u.R_sun.to(u.cm)
    p = atmosphere[0]
    layers = np.sqrt(p[1:] * p[:-1])
    cloud = pd.DataFrame(dict(pressure=np.repeat(layers, 2), wavenumber=np.tile([5000., 20000.], 4),
                              opd=np.tile([0.1, 0.], 4), w0=0.8, g0=0.6))
    case.clouds(df=cloud, do_holes=True, fhole=0.4, fthin_cld=0.01)
    result = case.spectrum(opacity, calculation="transmission")
    wave = 1.e4 / opacity.wno[::-1]
    opd = np.tile(np.interp(1.e4 / wave, [5000., 20000.], [.1, 0.]), (4, 1))
    expected = Radtran(path, ["N2", "CO2"]).transmission_spectrum(
        Atmosphere(*atmosphere), Planet(1., 1.), star=Star(1.),
        clouds=Clouds(wave, layers, opd, hole_fraction=.4, hole_opacity_scale=.01))
    np.testing.assert_allclose(result["transit_depth"], expected.transit_depth[::-1], rtol=1.e-12)


@pytest.mark.parametrize("option", [dict(method="ck"), dict(query_method="nearest"), dict(resample=2)])
def test_connection_errors(opacity_file, option):
    with pytest.raises(ValueError, match=next(iter(option))):
        interface.opannection(opacity_file(), **option)


@pytest.mark.parametrize("option", [dict(dimension="3d"), dict(full_output=True),
                                    dict(plot_opacity=True), dict(as_dict=False)])
def test_spectrum_errors(case, opacity_file, option):
    with pytest.raises(ValueError, match=next(iter(option))):
        case.spectrum(interface.opannection(opacity_file()), calculation="transmission", **option)
