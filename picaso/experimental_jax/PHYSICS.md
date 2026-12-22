# Scientific differences from core PICASO

Use this list when reviewing the resampled 1D JAX solvers and preparing the
PR. The reference is core PICASO on this branch (upstream `dev` at
`6baad55` plus the HDF5 v2 changes), using Toon for thermal and reflected
light. Recheck these differences when updating the core base.

## Intentional differences

| Quantity | JAX behavior and rationale | How to compare |
| --- | --- | --- |
| Composition | JAX normalizes the supplied mixing ratios at each level. Core can use a user profile as supplied. JAX assigns `e-` the electron mass explicitly, avoiding the core molecular formula parsing problem. | Supply complete normalized profiles and match the molecular weights, including the electron convention. See `test_opacity_hdf5.py` for hydrogen processes. |
| Hydrostatic radii | Core takes a scale-height step using the starting gravity. JAX integrates reciprocal radius with the same endpoint temperature and molecular mass. This accounts for varying gravity within the step and is exact for constant temperature and molecular mass. | Compare to the isothermal solution and refine the grid. Hold radii fixed to isolate transfer. See `test_float32.py` and `test_transit_convergence.py`. |
| Transit area | JAX weights each shell by the exact projected area proportional to `r_outer² − r_inner²`. Core uses `2 r dz` with a width that can refer to the wrong shell. This affects even the fully opaque limit. | `test_core_parity.py` supplies equivalent widths to core. The tangent still lies at the inner edge and the chord density still uses the outer level's pressure and temperature. A different chord quadrature is outside this PR. |
| Thermal cloud scattering | Core Toon receives the cloud asymmetry directly. JAX uses `g_cloud × S_cloud / (S_cloud + S_ray)`, where S denotes scattering optical depth. Rayleigh has zero first moment. A vanishing cloud must leave the clear flux independent of its asymmetry. | `test_core_parity.py` feeds the mixture moment to core Toon. `test_thermal.py` checks zero and nearly zero cloud depth. |
| Reflected delta-Eddington correction | Core removes a forward fraction `g_cloud²` from the mixture. JAX scales that fraction by the cloud share of scattering so the correction leaves Rayleigh scattering in the diffuse field as clouds disappear. | `test_reflected.py` checks the thin-cloud limit and compares Toon at matched optical properties. |

## Shared conventions worth preserving

- Use gravity at both bounding radii for the layer average. Report thermal
  flux at the top level. Both agree with the core reference above.
- HDF5 v2 lookup interpolates log opacity in inverse temperature and, for
  molecules, log pressure. Reverse the core spectral order for comparison
  with increasing JAX wavelength. Compare the same Raman setting. The only
  optional Raman correction in this PR is Pollack.
- For layer pressure difference ΔP, mean gravity g and mean particle mass m,
  the number column is N = ΔP / (g m). Cross sections multiply the absorber
  column xᵢ N. For ordinary collision-induced absorption (CIA), multiply by
  the additional partner factor xⱼ ⟨n⟩. Assuming linear 1/T in pressure as
  in `compute_opacity`, the pressure average of P/(kT) is

  ```
  ⟨n⟩ = [(2 P_top + P_bottom) / T_top + (P_top + 2 P_bottom) / T_bottom] / (6 k)
  ```

  This is core's `COEF1` integral in CGS, factored to avoid subtracting
  nearly equal powers of pressure. For `H-ff` and `H2-`, use the electron
  density at geometric mean pressure and arithmetic mean temperature.
  `H-bf` uses the H⁻ column alone. See `test_core_parity.py` for independent
  integration and `test_opacity_hdf5.py` for unit conversion.

Matched-input tests isolate individual calculations. They do not establish
identical end-to-end spectra for the same user profile. Check grid convergence
and analytic limits separately before attributing residuals to a solver.
