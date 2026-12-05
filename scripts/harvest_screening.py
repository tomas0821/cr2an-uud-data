#!/usr/bin/env python3
"""Harvest the magnetic-ordering screening: energies, moments, relaxed cells.

Reads calculations/01_magnetic_screening/*/*/pw.out, writes
calculations/01_magnetic_screening/screening_results.csv and prints the
ranking per compound+U group (dE in meV/f.u. vs group minimum).
"""

import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "calculations" / "01_magnetic_screening"
RY_MEV = 13605.693123


def parse(f):
    text = f.read_text(errors="ignore")
    r = {
        "energies": [float(m) for m in re.findall(r"^!\s+total energy\s+=\s+([-\d.]+) Ry", text, re.M)],
        "done": "Final enthalpy" in text or "Final energy" in text,
        "noconv": "convergence NOT achieved" in text,
        "mtot": None, "mabs": None, "a": None, "c": None,
    }
    mt = re.findall(r"total magnetization\s+=\s+([-\d.]+)", text)
    ma = re.findall(r"absolute magnetization\s+=\s+([-\d.]+)", text)
    if mt:
        r["mtot"], r["mabs"] = float(mt[-1]), float(ma[-1])
    # final cell: last CELL_PARAMETERS block (alat or angstrom units)
    blocks = re.findall(
        r"CELL_PARAMETERS \((alat=\s*[\d.]+|angstrom)\)\n([^\n]+)\n([^\n]+)\n([^\n]+)", text)
    if blocks:
        unit, *rowtxt = blocks[-1]
        scale = 1.0 if unit == "angstrom" else float(unit.split("=")[1]) * 0.529177210903
        v = np.array([[float(x) for x in row.split()] for row in rowtxt]) * scale
        r["a"], r["c"] = np.linalg.norm(v[0]), abs(v[2][2])
    return r


def main():
    rows = []
    for f in sorted(BASE.glob("*/*/pw.out")):
        run = f"{f.parent.parent.name}/{f.parent.name}"
        compound, utag = f.parent.parent.name.split("_")
        config = f.parent.name
        nfu = 4 if config == "afmip" else 2
        p = parse(f)
        e_fu = p["energies"][-1] / nfu if p["energies"] else None
        a = p["a"] / (2 if config == "afmip" else 1) if p["a"] else None  # undo 2x1x1
        rows.append({
            "group": f"{compound}_{utag}", "config": config,
            "E_Ry_per_fu": round(e_fu, 6) if e_fu else None,
            "converged": p["done"] and not p["noconv"],
            "mtot_uB_cell": p["mtot"], "mabs_uB_cell": p["mabs"],
            "a_A": round(a, 4) if a else None,
            "c_A": round(p["c"], 4) if p["c"] else None,
        })
    with open(BASE / "screening_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for group in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == group and r["E_Ry_per_fu"]]
        emin = min(r["E_Ry_per_fu"] for r in sub if r["converged"])
        print(f"\n== {group} ==")
        for r in sorted(sub, key=lambda r: r["E_Ry_per_fu"]):
            de = (r["E_Ry_per_fu"] - emin) * RY_MEV
            flag = "" if r["converged"] else "  [UNCONVERGED]"
            print(f"  {r['config']:6s} dE={de:8.1f} meV/fu  mtot={r['mtot_uB_cell']}"
                  f" mabs={r['mabs_uB_cell']}  a={r['a_A']} c={r['c_A']}{flag}")


if __name__ == "__main__":
    main()
