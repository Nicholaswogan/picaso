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
    """Return molecular weights for one species or a list of species.

    This matches the legacy `atmsetup.py:get_weights` behavior, including
    isotope parsing and defaulting to the most abundant isotope when a species
    is not explicitly isotopically labeled.
    """
    separator = '_'
    if isinstance(molecule, str):
        molecule = [molecule]
    elif not isinstance(molecule, list):
        molecule = list(molecule)

    weights = np.empty(len(molecule), dtype=np.float64)
    for i, species in enumerate(molecule):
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
