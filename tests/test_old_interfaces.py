"""The pre-restyle public names and keyword names of the model modules keep working."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest import TestCase

root = Path(__file__).resolve().parents[1]
old_constants = ("ROOT", "TDB", "R", "XG", "COMP", "SOL", "REACTIONS", "TMIN", "TMAX")
old_functions = ("phase_G", "invariant_T", "hull", "stable_at", "phase_boundaries", "validate")


def load(example: str):
    """Import an example's scripts/model.py under a private name, with its scripts folder on sys.path."""
    scripts = root / example / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(f"model_{example}", scripts / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


class TestModelInterfaces(TestCase):
    """Both Cu-Zr analytic models still expose the names they had before the restyle."""

    def test_old_names_exist_in_both_models(self):
        """Every old constant and function name is present in both model modules."""
        for example in ("cuzr-phaseforgeplus", "cuzr-espei-mcmc"):
            module = load(example)
            for name in old_constants + old_functions:
                self.assertTrue(hasattr(module, name), f"{example}: {name}")

    def test_old_constants_are_the_current_objects(self):
        """The old constants are the same objects as the current ones, not copies."""
        module = load("cuzr-phaseforgeplus")
        self.assertIs(module.XG, module.xg_grid)
        self.assertIs(module.REACTIONS, module.reactions)
        self.assertEqual(module.TMAX, module.t_max)

    def test_params_keeps_old_keywords_and_attributes(self):
        """Params(L=..., G=...) builds a parameter set whose .L and .G hold those tables."""
        for example in ("cuzr-phaseforgeplus", "cuzr-espei-mcmc"):
            p = load(example).Params(L={("LIQUID", 0): (1.0, 2.0)}, G={"CUZR_B2": (3.0, 4.0)})
            self.assertEqual(p.L, {("LIQUID", 0): (1.0, 2.0)})
            self.assertEqual(p.G, {"CUZR_B2": (3.0, 4.0)})

    def test_invariant_search_settings_stay_positional(self):
        """window, step and tol can still be passed positionally to invariant_temperature."""
        for example in ("cuzr-phaseforgeplus", "cuzr-espei-mcmc"):
            module = load(example)
            parameters = list(
                module.invariant_temperature.__code__.co_varnames[: module.invariant_temperature.__code__.co_argcount]
            )
            self.assertEqual(parameters[3:], ["window", "step", "tol"])


class TestOldKeywordDecorator(TestCase):
    """The decorator that maps old keyword names onto current parameters."""

    def test_old_keyword_is_mapped_and_both_names_conflict(self):
        """An old keyword reaches the current parameter; giving the old and the new name together raises TypeError."""
        module = load("cuzr-phaseforgeplus")

        @module._old_keywords(T="temperature")
        def probe(temperature, p):
            return temperature, p

        self.assertEqual(probe(T=900.0, p=1), (900.0, 1))
        self.assertEqual(probe(900.0, 1), (900.0, 1))
        with self.assertRaises(TypeError):
            probe(T=900.0, temperature=901.0, p=1)
