"""Molecular weights from the PICASO isotope tables."""

import re

import numpy as np

from ..elements import ELEMENTS


def separate_molecule_name(molecule_name):
    """Separate a molecule string into element/isotope tokens."""
    return re.findall(r'[A-Z][a-z]?\d*|\d+', molecule_name)


def separate_string_number(string):
    """Separate a token into alphabetic and numeric parts."""
    return re.findall(r'[A-Za-z]+|\d+', string)


def get_weights(molecule):
    """Look up molecular weights using the PICASO isotope tables.

    Parameters
    ----------
    molecule : str or iterable of str
        One case-sensitive species name or an iterable of names. For
        example, use "CO2" for an unlabeled formula or "13C_16O2" to
        specify isotopes.

    Returns
    -------
    weights : numpy.ndarray, shape (n_species,)
        Float64 molecular weights in atomic mass units, in input order.
        A single species name returns a one-element array.

    Notes
    -----
    For isotope labels, separate element groups with underscores and
    put the mass number before the element symbol. Each unlabeled
    element uses its most abundant isotope.
    """
    separator = '_'
    if isinstance(molecule, str):
        molecule = [molecule]
    elif not isinstance(molecule, list):
        molecule = list(molecule)

    weights = np.empty(len(molecule), dtype=np.float64)
    for i, species in enumerate(molecule):
        if species == "e-":
            weights[i] = 5.48579909e-4  # electron mass in atomic mass units
            continue
        totmass = 0.0
        if separator in species:
            elements = [separate_molecule_name(j) for j in species.split(separator)]
        else:
            elements = separate_molecule_name(species)

        for iele in elements:
            if isinstance(iele, list):
                if len(iele) == 1:
                    iele = iele[0]
                    iso_num = 'main'
                else:
                    iso_num = int(iele[0])
                    iele = iele[1]
            else:
                iso_num = 'main'

            sep = separate_string_number(iele)
            if len(sep) == 1:
                el, num = sep[0], 1
            else:
                el, num = sep

            if iso_num == 'main':
                main_iso = np.argmax([ELEMENTS[el].isotopes[j].abundance for j in ELEMENTS[el].isotopes.keys()])
                iso_num = list(ELEMENTS[el].isotopes.keys())[main_iso]
            totmass += ELEMENTS[el].isotopes[iso_num].mass * float(num)

        weights[i] = totmass

    return weights
