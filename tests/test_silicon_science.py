# Depends on: __future__, unittest, loom.native.silicon_science, loom.native.silicon_science_chem.
# Provides: Unit tests for Physics & Chemistry Dimensional-Analysis Co-Processor (IUPAC molar mass, nested hydrates, exact Fraction stoichiometry balancing, 7D SI unit conversion, dimension mismatch catching, CODATA physics formulas, and zero-false-trigger guards).
"""Unit tests for loom.native.silicon_science and silicon_science_chem."""

from __future__ import annotations

import unittest

from loom.native.silicon_science import try_eval_science_trigger
from loom.native.silicon_science_chem import balance_chemical_equation, molar_mass


class SiliconScienceTests(unittest.TestCase):
    def test_chemistry_molar_mass_hydrates_and_stoichiometry(self) -> None:
        self.assertAlmostEqual(molar_mass("H2O"), 18.015, places=3)
        self.assertAlmostEqual(molar_mass("Ca3(PO4)2"), 310.174, places=2)
        self.assertAlmostEqual(molar_mass("CuSO4·5H2O"), 249.681, places=2)

        r_mm = try_eval_science_trigger("Molar mass of C6H12O6 =")
        self.assertIsNotNone(r_mm)
        self.assertEqual(r_mm.value, "180.156 g/mol")

        r_pct = try_eval_science_trigger("Mass percent of O in H2O =")
        self.assertIsNotNone(r_pct)
        self.assertEqual(r_pct.value, "88.81%")

        # Famous nasty redox equation!
        bal = balance_chemical_equation("KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2")
        self.assertEqual(bal, "2 KMnO4 + 16 HCl -> 2 KCl + 2 MnCl2 + 8 H2O + 5 Cl2")

        r_bal = try_eval_science_trigger("Balance: C3H8 + O2 -> CO2 + H2O =")
        self.assertIsNotNone(r_bal)
        self.assertEqual(r_bal.value, "C3H8 + 5 O2 -> 3 CO2 + 4 H2O")

    def test_dimensional_analysis_unit_conversion_and_mismatch(self) -> None:
        r1 = try_eval_science_trigger("Convert 108 km/h to m/s =")
        self.assertIsNotNone(r1)
        self.assertEqual(r1.value, "30 m/s")

        r2 = try_eval_science_trigger("Convert 100 C to F =")
        self.assertIsNotNone(r2)
        self.assertEqual(r2.value, "212 F")

        r3 = try_eval_science_trigger("Convert 1 kcal/mol to kJ/mol =")
        self.assertIsNotNone(r3)
        self.assertEqual(r3.value, "4.184 kJ/mol")

        # Mars Climate Orbiter dimensional mismatch catch!
        r_bad = try_eval_science_trigger("DimCheck: 5 m + 3 s =")
        self.assertIsNotNone(r_bad)
        self.assertTrue(r_bad.value.startswith("DIMENSION MISMATCH"))

        r_ok = try_eval_science_trigger("DimCheck: 10 kg * 9.81 m/s^2 =")
        self.assertIsNotNone(r_ok)
        self.assertEqual(r_ok.value, "VALID: 98.1 SI [M L T^-2]")

    def test_physics_codata_formulas(self) -> None:
        r_ph = try_eval_science_trigger("Photon energy at 500 nm =")
        self.assertIsNotNone(r_ph)
        self.assertIn("2.4797 eV", r_ph.value)

        r_lor = try_eval_science_trigger("Lorentz factor at v = 0.8c =")
        self.assertIsNotNone(r_lor)
        self.assertEqual(r_lor.value, "1.6667")

        r_hl = try_eval_science_trigger("Half-life: N0=100, t=15, t_half=5, N =")
        self.assertIsNotNone(r_hl)
        self.assertEqual(r_hl.value, "12.5")

        r_ke = try_eval_science_trigger("Kinetic energy: m=10 kg, v=5 m/s =")
        self.assertIsNotNone(r_ke)
        self.assertEqual(r_ke.value, "125 J")

    def test_zero_false_trigger_guards(self) -> None:
        bad = [
            "def molar_mass(x):\n    return x * 18.015\n",
            "SELECT mass FROM elements WHERE symbol = 'Fe';",
            "The quick brown fox jumped over the lazy dog.",
            '{"element": "Fe", "mass": 55.845}',
        ]
        for p in bad:
            self.assertIsNone(try_eval_science_trigger(p), msg=f"Unexpected trigger on: {p!r}")

    def test_qa_science_guards_and_symbolic_dims(self) -> None:
        r_bal = try_eval_science_trigger("Balance: Fe + O2 -> Fe2O3")
        self.assertIsNotNone(r_bal)
        self.assertEqual(r_bal.value, "4 Fe + 3 O2 -> 2 Fe2O3")

        r_imp = try_eval_science_trigger("Balance: H2O -> Au =")
        self.assertIsNotNone(r_imp)
        self.assertIn("UNSOLVABLE STOICHIOMETRY", r_imp.value)

        r_unk = try_eval_science_trigger("What is the molar mass of Xz2O3?")
        self.assertIsNotNone(r_unk)
        self.assertIn("UNKNOWN FORMULA", r_unk.value)

        r_dm = try_eval_science_trigger("Check dimensions: F = m * v")
        self.assertIsNotNone(r_dm)
        self.assertIn("DIMENSION MISMATCH", r_dm.value)

        r_ok = try_eval_science_trigger("Check dimensions: F = m * a")
        self.assertIsNotNone(r_ok)
        self.assertIn("DIMENSIONALLY VALID", r_ok.value)


if __name__ == "__main__":
    unittest.main()
