# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Differentiable spectra with JAX
#
# Where in a transmission spectrum would you look for water? We'll model a
# warm gas giant, then use JAX to measure how sensitive each wavelength is
# to the water abundance.
#
# Start with [PICASO and its reference data](../../installation.html) and
# install JAX in the same environment (`pip install jax` for CPU). This
# example uses the small test database and stellar spectrum in the repository.
# No GPU or stellar grid is needed. You can ignore warnings about missing
# Vega or stellar grid files for this example.

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from picaso import justdoit as jdi
from picaso.experimental_jax import interface, Atmosphere, Planet, Radtran, Star
from picaso.opacity_hdf5 import convert_sqlite_to_hdf5

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## Start with a PICASO case
#
# Both JAX interfaces use [resampled HDF5 opacities](../G_opacities/5_HDF5Opacity.html).
# Convert the example database once. For science runs, use your own full database.

# %%
data = Path(os.environ["picaso_refdata"]) / "base_cases" / "retrieval_example"
example = TemporaryDirectory()
opacity_file = Path(example.name) / "opacities.h5"
convert_sqlite_to_hdf5(data / "testing_file_only_H2O_CO2_example_opacities.db", opacity_file)

# %% [markdown]
# Use an isothermal atmosphere at 900 K. As we vary water, displace the
# same amount of hydrogen so the volume mixing ratios still sum to one.

# %%
pressure = np.geomspace(1e-6, 100, 61)  # bar, top to bottom
temperature = np.full_like(pressure, 900.)
species = ["H2", "He", "H2O", "CO2"]


def composition(log_water):
    water = 10.0 ** log_water
    helium, co2 = 0.15, 1e-4
    fractions = jnp.array([1 - helium - water - co2, helium, water, co2])
    return jnp.broadcast_to(fractions[:, None], (len(species), len(pressure)))


profile = pd.DataFrame(np.asarray(composition(-3.)).T, columns=species)
profile["pressure"] = pressure
profile["temperature"] = temperature

# %% [markdown]
# If you already use PICASO, the main change is to open the opacity file
# with `interface.opannection`. We turn Raman scattering off explicitly to
# match the native JAX default for reflected light.

# %%
case = jdi.inputs()
case.gravity(radius=1.27, radius_unit=u.R_jup, mass=0.28, mass_unit=u.M_jup)
case.atmosphere(df=profile)
case.approx(raman="none")
case.phase_angle(0)

with interface.opannection(filename_db=opacity_file) as opacity:
    case.star(opacity, filename=str(data / "star_5400K.txt"), w_unit="um",
              f_unit="erg/(s*cm**2*AA)", radius=0.939, radius_unit=u.R_sun)
    result = case.spectrum(opacity, calculation="transmission")

# %% [markdown]
# ## Compute the same spectrum with native JAX
#
# Build `Radtran` once, outside the function you differentiate. Planetary
# radius and mass use Earth units, stellar radius uses solar units, and
# each row of the mixing ratio array corresponds to one species.

# %%
model = Radtran(opacity_file, species)
print("Molecular lines", model.molecular_species)
print("Continuum", model.continuum_processes)

# %% [markdown]
# The file supplies line opacity for H₂O and CO₂. H₂ and He also matter
# through collision-induced absorption and the mean molecular mass.

# %%
planet = Planet(radius=1.27 * u.R_jup.to(u.R_earth), mass=0.28 * u.M_jup.to(u.M_earth))
star = Star(radius=0.939)


def transit(log_water):
    atmosphere = Atmosphere(pressure, temperature, composition(log_water))
    return model.transmission_spectrum(atmosphere, planet, star=star).transit_depth


# PICASO returns increasing wavenumber. Native JAX returns increasing wavelength.
wave = model.wavelength  # microns
np.testing.assert_allclose(wave, 1e4 / result["wavenumber"][::-1])
np.testing.assert_allclose(transit(-3.), result["transit_depth"][::-1], rtol=1e-10)

# %% [markdown]
# The same model can also return thermal flux and full-phase geometric albedo.

# %%
atmosphere = Atmosphere(pressure, temperature, composition(-3.))
flux = model.thermal_spectrum(atmosphere, planet).flux  # erg / (s cm² cm)
albedo = model.reflected_spectrum(atmosphere, planet).albedo

# %% [markdown]
# ## Which wavelengths respond to water?
#
# `jax.vmap` evaluates three atmospheres. `jax.jacfwd` gives the local slope
# of every spectral point with respect to one parameter, $\log_{10} X_{\rm H_2O}$.
# We evaluate the slope at a water mixing ratio of $10^{-3}$.

# %%
abundances = jnp.array([-4., -3., -2.])
depths = jax.vmap(transit)(abundances)
slope = jax.jacfwd(transit)(-3.)

# %% [markdown]
# Smooth only the plotted curves so the broad molecular bands are easier to see.

# %%
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
for abundance, depth in zip(abundances, depths):
    top.plot(wave, 1e6 * gaussian_filter1d(depth, 4), lw=1.6, label=rf"$10^{{{int(abundance)}}}$")
top.set_ylabel("Transit depth (ppm)")
top.legend(title="Water mixing ratio", loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
bottom.axhline(0, color="0.6", lw=0.8)
bottom.plot(wave, 1e6 * gaussian_filter1d(slope, 4), lw=1.6, color="teal")
bottom.set(xlabel="Wavelength (µm)", ylabel="Water sensitivity\n(ppm per dex)")
plt.show()

# %% [markdown]
# Where the slope is large and positive, adding water makes the transit
# deeper. A slope of 500 ppm per dex predicts about 50 ppm of extra depth
# for a small increase of 0.1 dex. Compare the water band near 1.4 µm with
# the CO₂ band near 4.3 µm. There the slope turns negative. Replacing H₂
# with heavier water reduces the scale height, even where CO₂ dominates
# absorption.
#
# ## Scaling up
#
# - CPU streams opacities by default. Try `opacity_mode="resident"` for
#   repeated spectra if the selected tables fit in RAM.
# - With GPU-enabled JAX, pass `device="gpu"` to either constructor.
#   The selected tables must fit in GPU memory.
# - For repeated batches, create `jax.jit(jax.vmap(transit))` once and reuse
#   it. The first call includes compilation.
