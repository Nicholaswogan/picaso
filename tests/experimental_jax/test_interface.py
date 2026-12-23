"""Exercise the optional interface through PICASO's public inputs API."""

import numpy as np
import pytest

pytest.importorskip("jax")
pd = pytest.importorskip("pandas")
u = pytest.importorskip("astropy.units")
pytest.importorskip("virga")

from picaso import justdoit as jdi
from picaso.experimental_jax import (Atmosphere, Clouds, Phase, Planet, Radtran, ReflectedSettings,
                                     Star, Surface, interface)


@pytest.fixture
def case(atmosphere):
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


def test_transmission(case, atmosphere, opacity_file, tmp_path, precision):
    path = opacity_file()
    with interface.opannection(path, wave_range=(0.75, 1.75), opacity_mode="streamed_cached") as opacity:
        np.testing.assert_array_equal(opacity.wno, 1.e4 / np.array([1.5, 1.25, 1.]))
        set_star(case, opacity, tmp_path, radius=1, radius_unit=u.R_sun)
        assert opacity._model is None
        result = case.spectrum(opacity, calculation="transmission")
        assert set(result) == {"wavenumber", "transit_depth"}
        np.testing.assert_array_equal(result["wavenumber"], opacity.wno)
        model = opacity._model
        assert model.dtype == np.dtype(precision)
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
                # PICASO applies the stellar correction on the host in float64
                # before storing the result in the spectrum's dtype.
                corrected = np.asarray(expected.transit_depth)[::-1] * np.asarray(factor)
                assert observed["transit_depth"].dtype == native.dtype
                np.testing.assert_allclose(observed["transit_depth"], corrected.astype(native.dtype), rtol=1.e-12)
        case.atmosphere(df=profile.assign(He=0.01))
        case.spectrum(opacity, calculation="transmission")
        assert opacity._model is not model
        assert model._source._datasets is None
    assert opacity._model is None


@pytest.mark.parametrize("albedo", [None, 0.35])
def test_surface_on_changed_grid(case, opacity_file, albedo):
    path = opacity_file()
    full = interface.opannection(path)
    narrow = interface.opannection(path, wave_range=(0.75, 1.75))
    case.setup_nostar()
    if albedo is not None:
        case.surface_reflect(albedo, full.wno)
    original = case.spectrum(full)["thermal"]
    subset = case.spectrum(narrow)["thermal"]
    np.testing.assert_allclose(subset, original[np.isin(full.wno, narrow.wno)], rtol=1.e-12)

    case.surface_reflect(np.linspace(0., .5, full.nwno), full.wno)
    with pytest.raises(ValueError, match="surface_reflect"):
        case.spectrum(narrow)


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


def test_combined_spectra(case, atmosphere, opacity_file, tmp_path):
    path = opacity_file("log10_uint16")
    opacity = interface.opannection(path, opacity_mode="resident")
    case.approx(raman="pollack", single_phase="OTHG", multi_phase="N=1",
                toon_coefficients="eddington", delta_eddington=False)
    set_star(case, opacity, tmp_path, radius=1, radius_unit=u.R_sun, semi_major=1, semi_major_unit=u.au)
    case.phase_angle(0)
    reflectance = np.linspace(.1, .6, opacity.nwno)
    case.surface_reflect(reflectance, opacity.wno)
    result = case.spectrum(opacity, calculation="transmission+thermal+reflected")
    assert set(result) == {"wavenumber", "transit_depth", "thermal", "thermal_unit", "effective_temperature",
                           "albedo", "flux_weighted_geometric_albedo", "fpfs_reflected", "fpfs_thermal",
                           "fpfs_total"}
    assert result["thermal_unit"] == "erg/s/(cm^2)/(cm)"
    assert all(isinstance(v, np.ndarray) for k, v in result.items()
               if k not in ("thermal_unit", "effective_temperature", "flux_weighted_geometric_albedo"))
    model = Radtran(path, ["N2", "CO2"])
    args = Atmosphere(*atmosphere), Planet(1., 1.)
    surface = Surface(True, reflectance[::-1], 1.e4 / opacity.wno[::-1])
    settings = ReflectedSettings(single_phase="OTHG", multi_phase="N=1", toon_coefficients="eddington",
                                 delta_eddington=False, raman="pollack")
    thermal = np.asarray(model.thermal_spectrum(*args, surface=surface).flux)[::-1]
    reflected = model.reflected_spectrum(*args, surface=surface, settings=settings, orbital_distance=1.)
    np.testing.assert_allclose(result["thermal"], thermal, rtol=1.e-12)
    np.testing.assert_allclose(result["albedo"], reflected.albedo[::-1], rtol=1.e-12)
    np.testing.assert_allclose(result["fpfs_reflected"], reflected.fpfs[::-1], rtol=1.e-12)
    star_flux = case.inputs["star"]["flux"]
    expected = thermal / star_flux * u.R_earth.to(u.R_sun)**2
    np.testing.assert_allclose(result["fpfs_thermal"], expected, rtol=1.e-12)
    np.testing.assert_allclose(result["fpfs_total"], expected + reflected.fpfs[::-1], rtol=1.e-12)
    integral = np.trapezoid(thermal[::-1], 1. / opacity.wno[::-1])
    assert result["effective_temperature"] == pytest.approx((integral / jdi.SIGMA_SB)**.25)
    assert result["flux_weighted_geometric_albedo"] == pytest.approx(
        jdi._flux_weighted_albedo(opacity.wno, result["albedo"], star_flux))


@pytest.mark.parametrize("angle,symmetry", [(0., True), (1.2, False)])
def test_reflected_geometry_and_patchy_clouds(case, atmosphere, opacity_file, tmp_path, angle, symmetry):
    path = opacity_file()
    opacity = interface.opannection(path, tile_size=3)
    set_star(case, opacity, tmp_path)
    case.phase_angle(angle, num_gangle=6, num_tangle=4, symmetry=symmetry)
    case.approx(raman="none", tthg_frac=[.8, -.4, 1.], tthg_back=-.3, tthg_forward=.9)
    p = atmosphere[0]
    layers = np.sqrt(p[1:] * p[:-1])
    cloud = pd.DataFrame(dict(pressure=layers, wavenumber=7000., opd=0.2, w0=0.8, g0=0.6))
    case.clouds(df=cloud, do_holes=True, fhole=.2)
    result = case.spectrum(opacity)
    assert isinstance(result["fpfs_reflected"], list)
    settings = ReflectedSettings(frac_a=.8, frac_b=-.4, frac_c=1., constant_back=-.3, constant_forward=.9)
    ones = np.ones((4, 1))
    expected = Radtran(path, ["N2", "CO2"]).reflected_spectrum(
        Atmosphere(*atmosphere), Planet(1., 1.), phase=Phase(angle, 6, 4), settings=settings,
        clouds=Clouds([1.], layers, ones*.2, ones*.8, ones*.6, hole_fraction=.2))
    np.testing.assert_allclose(result["albedo"], expected.albedo[::-1], rtol=1.e-11)


def test_no_star(case, atmosphere, opacity_file):
    path = opacity_file()
    case.setup_nostar()
    result = case.spectrum(interface.opannection(path))
    expected = Radtran(path, ["N2", "CO2"]).thermal_spectrum(Atmosphere(*atmosphere), Planet(1., 1.))
    np.testing.assert_allclose(result["thermal"], expected.flux[::-1], rtol=1.e-12)
    assert isinstance(result["fpfs_thermal"], list)


@pytest.mark.parametrize("option", [dict(rt_method="SH"), dict(get_lvl_flux=True),
                                    dict(integrated_energy=True), dict(raman="oklopcic")])
def test_approx_errors(case, opacity_file, option):
    case.approx(**option)
    case.phase_angle(0)
    with pytest.raises(ValueError, match=next(iter(option))):
        case.spectrum(interface.opannection(opacity_file()))


def test_unsupported_geometry(case, opacity_file):
    opacity = interface.opannection(opacity_file())
    case.phase_angle(0, num_gangle=12)
    with pytest.raises(ValueError, match="phase_angle"):
        case.spectrum(opacity)
    case.phase_angle(0, num_gangle=6, num_tangle=4)
    with pytest.raises(ValueError, match="phase_angle"):
        case.spectrum(opacity, calculation="thermal")


def test_missing_inputs(case, opacity_file):
    opacity = interface.opannection(opacity_file())
    with pytest.raises(ValueError, match="stellar radius"):
        case.spectrum(opacity, calculation="transmission")
    case.gravity(gravity=980., gravity_unit=u.cm / u.s**2)
    with pytest.raises(ValueError, match="radius and mass"):
        case.spectrum(opacity, calculation="thermal")


def test_cloud_grid_stays_compact(case, atmosphere, opacity_file, tmp_path):
    p = atmosphere[0]
    layers = np.sqrt(p[1:] * p[:-1])
    grid = np.array([5500., 15000.])
    df = pd.DataFrame(dict(pressure=np.repeat(layers, 2), wavenumber=np.tile(grid, 4),
                           opd=np.tile([.01, .3], 4), w0=np.tile([.3, .8], 4), g0=np.tile([.5, .7], 4)))
    case.clouds(df=df, do_holes=True, fhole=.25, fthin_cld=.1)
    cloud = interface._clouds(case.inputs["clouds"], p, scattering=True)
    assert cloud.opd.shape == (4, 2)

    path = opacity_file()
    opacity = interface.opannection(path, tile_size=3)
    case.phase_angle(0)
    set_star(case, opacity, tmp_path)
    result = case.spectrum(opacity, calculation="thermal+reflected")

    def regridded(field):
        return np.tile(np.interp(opacity.wno[::-1], grid, df[field].values[:2]), (4, 1))

    native = Radtran(path, ["N2", "CO2"], opacity_mode="resident")
    clouds = Clouds(native.wavelength, layers, regridded("opd"), regridded("w0"), regridded("g0"), .25, .1)
    args = Atmosphere(*atmosphere), Planet(1., 1.)
    expected = native.thermal_spectrum(*args, clouds=clouds)
    np.testing.assert_allclose(result["thermal"], expected.flux[::-1], rtol=1.e-11)
    reflected = native.reflected_spectrum(*args, clouds=clouds)
    np.testing.assert_allclose(result["albedo"], reflected.albedo[::-1], rtol=1.e-11)


def test_gpu_interface(case, atmosphere, opacity_file, tmp_path, precision):
    import jax
    try:
        jax.devices("gpu")
    except RuntimeError as exc:
        pytest.skip(f"JAX GPU backend unavailable: {exc}")

    path = opacity_file("log10_uint16")
    p = atmosphere[0]
    layers = np.sqrt(p[1:] * p[:-1])
    case.clouds(df=pd.DataFrame(dict(pressure=np.repeat(layers, 2), wavenumber=np.tile([5000., 20000.], 4),
                                     opd=np.tile([.2, .4], 4), w0=.7, g0=.3)))
    case.phase_angle(0)
    results = []
    for device in ("cpu", "gpu"):
        with interface.opannection(path, device=device, tile_size=3) as opacity:
            set_star(case, opacity, tmp_path, radius=1, radius_unit=u.R_sun)
            results.append(case.spectrum(opacity, calculation="transmission+thermal+reflected"))
            assert opacity._model.device.platform == device
    for key in ("transit_depth", "thermal", "albedo"):
        np.testing.assert_allclose(results[0][key], results[1][key], rtol=5.e-5 if precision == "float32" else 1.e-10)


def test_stellar_setup_errors(case, opacity_file, tmp_path):
    path = opacity_file()
    opacity = interface.opannection(path)
    case.approx(raman="oklopcic")
    with pytest.raises(ValueError, match="before star"):
        set_star(case, opacity, tmp_path)
    case.approx(raman="none")
    set_star(case, opacity, tmp_path)
    other = interface.opannection(path, wave_range=(.5, 2.))
    with pytest.raises(ValueError, match="opacity grid"):
        case.spectrum(other, calculation="thermal")


def test_invalid_inputs(case, opacity_file):
    opacity = interface.opannection(opacity_file())
    case.inputs["star"]["radius"] = u.R_sun.to(u.cm)
    case.inputs["atmosphere"]["profile"].loc[0, "N2"] = -1
    with pytest.raises(ValueError, match="mixing ratios"):
        case.spectrum(opacity, calculation="transmission")
    case.inputs["calculation"] = "climate"
    with pytest.raises(ValueError, match="climate"):
        case.spectrum(opacity, calculation="transmission")
