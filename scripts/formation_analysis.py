#!/usr/bin/env python3
"""Formation enthalpies and QE-native convex hull (plan step 2 analysis).

Combines the U=0 AFM-ip ground-state energies of Cr2AlN / Cr2GaN (from
01_magnetic_screening/screening_results.csv) with the reference runs in
02_relax_formation, all computed with identical settings.

Outputs: printed report + calculations/02_relax_formation/formation_summary.csv
"""

import csv
import re
from pathlib import Path

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parent.parent
FORM = ROOT / "calculations" / "02_relax_formation"
RY_EV = 13.605693123

# run dir -> composition of the simulation cell
REFS = {
    "cr_bcc_afm": "Cr2", "al_fcc": "Al1", "ga_alpha": "Ga8", "n2": "N2",
    "crn_rs_afm": "Cr4N4", "cr2n_eps": "Cr6N3",
    "aln_wz": "Al2N2", "gan_wz": "Ga2N2", "alcr2": "AlCr2", "crga4": "CrGa4",
}


def final_energy_ry(pwout: Path):
    es = re.findall(r"^!\s+total energy\s+=\s+([-\d.]+) Ry",
                    pwout.read_text(errors="ignore"), re.M)
    return float(es[-1]) if es else None


def main():
    entries = {}
    for name, comp in REFS.items():
        e = final_energy_ry(FORM / name / "pw.out")
        entries[name] = PDEntry(Composition(comp), e * RY_EV, name=name)

    # compound ground states (per f.u.) from the screening harvest
    gs = {}
    with open(ROOT / "calculations" / "01_magnetic_screening" / "screening_results.csv") as fh:
        for r in csv.DictReader(fh):
            if r["config"] == "afmip" and r["group"].endswith("_u0"):
                comp = r["group"].split("_")[0]
                gs[comp] = float(r["E_Ry_per_fu"]) * RY_EV
    for comp, e in gs.items():
        entries[comp] = PDEntry(Composition(comp), e, name=comp + " (AFM-ip GS)")

    elem = {el: entries[n] for el, n in
            [("Cr", "cr_bcc_afm"), ("Al", "al_fcc"), ("Ga", "ga_alpha"), ("N", "n2")]}

    def dhf_per_atom(entry):
        c = entry.composition
        e = entry.energy
        for el, ref in elem.items():
            e -= c[el] * ref.energy / ref.composition.num_atoms
        return e / c.num_atoms

    rows = []
    print("=== Formation enthalpies (vs. elements, this work, PBE U=0) ===")
    for name in ["aln_wz", "gan_wz", "crn_rs_afm", "cr2n_eps", "alcr2", "crga4",
                 "Cr2AlN", "Cr2GaN"]:
        en = entries[name]
        d = dhf_per_atom(en)
        natoms_fu = {"Cr2AlN": 4, "Cr2GaN": 4}.get(name)
        fu = f"  ({d * 4:+.3f} eV/f.u.)" if natoms_fu else ""
        print(f"  {en.composition.reduced_formula:8s} dHf = {d:+.3f} eV/atom{fu}")
        rows.append({"phase": en.composition.reduced_formula, "run": name,
                     "dHf_eV_per_atom": round(d, 4)})

    for system, target in [(["Cr", "Al", "N"], "Cr2AlN"), (["Cr", "Ga", "N"], "Cr2GaN")]:
        sub = [e for e in entries.values()
               if set(map(str, e.composition.elements)) <= set(system)]
        pd_ = PhaseDiagram(sub)
        t = entries[target]
        eh = pd_.get_e_above_hull(t)
        print(f"\n=== {target} hull analysis ===")
        if eh <= 1e-8:
            erx = pd_.get_equilibrium_reaction_energy(t)
            print(f"  ON THE HULL (stable); equilibrium reaction energy {erx:+.4f} eV/atom")
            rows.append({"phase": target, "run": "hull", "dHf_eV_per_atom": round(erx, 4)})
        else:
            decomp, _ = pd_.get_decomp_and_e_above_hull(t)
            prods = " + ".join(f"{v:.2f} {k.composition.reduced_formula}"
                               for k, v in decomp.items())
            print(f"  ABOVE hull by {eh:.4f} eV/atom -> decomposes to {prods}")
            rows.append({"phase": target, "run": "e_above_hull",
                         "dHf_eV_per_atom": round(eh, 4)})

    with open(FORM / "formation_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["phase", "run", "dHf_eV_per_atom"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {FORM / 'formation_summary.csv'}")


if __name__ == "__main__":
    main()
