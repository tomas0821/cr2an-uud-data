#!/usr/bin/env python3
"""Generate the Tier-1 referee-response calculation decks (06_referee tree).

Answers referee_report_2026-07-31.md majors 6-12, 15, 16, 18, 19:
  inplane/    4x1x1 double-stripe + 2x2x1 checkerboard AFM cells, U=0, both compounds
  hull/       Cr3Ga (A15), Al3Cr, Pnma-track AFM-[110] CrN, eps-Cr2N AFM configs
  conv/       ecut/k-mesh/smearing convergence of E(AFM-ip)-E(AFM-2), Cr2GaN
  fsm/        constrained-moment FM scans + low-moment AFM-1 restarts
  u15/        U = 1.5 eV intermediate screening limb (5 configs x 2 compounds)
  nm_elastic/ NM stress-strain set for Cr2GaN (same 24-strain protocol)
  nm_phonon/  NM DFPT control at Gamma, M, A for Cr2GaN
  dos_fix/    dos.x/projwfc.x wide-window inputs (BL-1)

Run from the project root. Writes calculations/06_referee/ + SLURM bundles.
"""
import json
import math
import os
import re
import shutil

BOHR = 0.529177210903
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALC = os.path.join(ROOT, "calculations")
OUT = os.path.join(CALC, "06_referee")
SCREEN = os.path.join(CALC, "01_magnetic_screening")

PSEUDO = {
    "Cr": ("51.996", "Cr.pbe-spn-kjpaw_psl.1.0.0.UPF"),
    "Al": ("26.982", "Al.pbe-n-kjpaw_psl.1.0.0.UPF"),
    "Ga": ("69.723", "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF"),
    "N": ("14.007", "N.pbe-n-kjpaw_psl.1.0.0.UPF"),
}
A_ELEM = {"Cr2AlN": "Al", "Cr2GaN": "Ga"}

CONTROL_RELAX = """&CONTROL
  calculation = 'vc-relax'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
  etot_conv_thr = 1.0d-5
  forc_conv_thr = 1.0d-4
  nstep = 200
/"""
CONTROL_SCF = """&CONTROL
  calculation = 'scf'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
  tstress = .true.
  tprnfor = .true.
/"""
CONTROL_IONRELAX = """&CONTROL
  calculation = 'relax'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
  tstress = .true.
  tprnfor = .true.
  etot_conv_thr = 1.0d-5
  forc_conv_thr = 1.0d-4
  nstep = 200
/"""
ELECTRONS = """&ELECTRONS
  conv_thr = {conv}
  mixing_mode = 'local-TF'
  mixing_beta = 0.2
  electron_maxstep = 300
/"""


def parse_final(pw_out):
    """Final CELL_PARAMETERS (angstrom) + ATOMIC_POSITIONS (crystal) of a vc-relax."""
    text = open(pw_out).read()
    blocks = text.split("Begin final coordinates")
    assert len(blocks) > 1, f"no final coordinates in {pw_out}"
    blk = blocks[-1].split("End final coordinates")[0]
    m = re.search(r"CELL_PARAMETERS \((angstrom|alat=\s*[\d.]+)\)\n"
                  r"((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n){3})", blk)
    scale = 1.0 if m.group(1) == "angstrom" else float(m.group(1).split("=")[1]) * BOHR
    cell = [[float(x) * scale for x in row.split()] for row in m.group(2).strip().splitlines()]
    m = re.search(r"ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)", blk)
    sites = []
    for row in m.group(1).strip().splitlines():
        p = row.split()
        sites.append((p[0], [float(x) for x in p[1:4]]))
    return cell, sites


def parse_input_geom(pw_in):
    """Starting CELL_PARAMETERS/ATOMIC_POSITIONS of an existing pw.in (crystal/angstrom)."""
    text = open(pw_in).read()
    m = re.search(r"CELL_PARAMETERS angstrom\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n){3})", text)
    if m:
        cell = [[float(x) for x in row.split()] for row in m.group(1).strip().splitlines()]
    else:  # ibrav = 4 + celldm
        a = float(re.search(r"celldm\(1\) = ([\d.]+)", text).group(1)) * BOHR
        coa = float(re.search(r"celldm\(3\) = ([\d.]+)", text).group(1))
        cell = [[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, a * coa]]
    m = re.search(r"ATOMIC_POSITIONS crystal\n((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n)+)", text)
    sites = []
    for row in m.group(1).strip().splitlines():
        p = row.split()
        sites.append((p[0], [float(x) for x in p[1:4]]))
    return cell, sites


def fmt_cell(cell):
    return "\n".join("  %.8f %.8f %.8f" % tuple(v) for v in cell)


def fmt_sites(sites):
    return "\n".join("  %s  %.8f %.8f %.8f" % (s, *p) for s, p in sites)


def write_pw(path, control, prefix, species, cell, sites, kmesh, mag=None,
             hubbard=None, extra_sys=None, conv="1.0d-8", cell_dofree="all",
             with_ions_cell=True):
    """species: list of (label, element). mag: {label: value}. cell in angstrom."""
    os.makedirs(path, exist_ok=True)
    sys_lines = [
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(sites)}", f"  ntyp = {len(species)}",
        "  ecutwfc = 70.0", "  ecutrho = 560.0", "  occupations = 'smearing'",
        "  smearing = 'marzari-vanderbilt'", "  degauss = 0.015",
    ]
    if mag is not None:
        sys_lines.append("  nspin = 2")
        for i, (lab, _el) in enumerate(species, 1):
            if lab in mag and mag[lab] is not None:
                sys_lines.append(f"  starting_magnetization({i}) = {mag[lab]}")
    if extra_sys:
        sys_lines += [f"  {l}" for l in extra_sys]
    sys_lines.append("/")
    parts = [control.format(prefix=prefix), "\n".join(sys_lines), ELECTRONS.format(conv=conv)]
    if with_ions_cell:
        parts.append("&IONS\n/")
        if "vc-relax" in control:
            parts.append(f"&CELL\n  cell_dofree = '{cell_dofree}'\n/")
    elif "relax" in control:
        parts.append("&IONS\n/")
    spec = "\n".join(f"  {lab}  {PSEUDO[el][0]}  {PSEUDO[el][1]}" for lab, el in species)
    body = "\n".join(parts) + f"""
ATOMIC_SPECIES
{spec}
CELL_PARAMETERS angstrom
{fmt_cell(cell)}
ATOMIC_POSITIONS crystal
{fmt_sites(sites)}
K_POINTS automatic
  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0
"""
    if hubbard:
        body += "HUBBARD (ortho-atomic)\n" + "\n".join(f"  {l}" for l in hubbard) + "\n"
    open(os.path.join(path, "pw.in"), "w").write(body)


def supercell(cell, sites, nx, ny):
    """Replicate a parent cell nx*ny in-plane; returns cell + sites with (ix,iy) index."""
    new_cell = [
        [cell[0][j] * nx for j in range(3)],
        [cell[1][j] * ny for j in range(3)],
        list(cell[2]),
    ]
    new_sites = []
    for ix in range(nx):
        for iy in range(ny):
            for lab, p in sites:
                new_sites.append((lab, [(p[0] + ix) / nx, (p[1] + iy) / ny, p[2]], ix, iy))
    return new_cell, new_sites


runs = {}  # bundle -> list of run dirs (relative to 06_referee)


def add(bundle, rel):
    runs.setdefault(bundle, []).append(rel)


# ---------------------------------------------------------------- inplane
for comp in ("Cr2AlN", "Cr2GaN"):
    a_el = A_ELEM[comp]
    pcell, psites = parse_input_geom(os.path.join(SCREEN, f"{comp}_u0", "nm", "pw.in"))
    assert len(psites) == 8
    for name, nx, ny, sign, kmesh in (
        ("dstripe", 4, 1, lambda ix, iy: ix < 2, (3, 12, 2)),
        ("checker", 2, 2, lambda ix, iy: (ix + iy) % 2 == 0, (6, 6, 2)),
    ):
        cell, ssites = supercell(pcell, psites, nx, ny)
        sites = []
        for lab, p, ix, iy in ssites:
            if lab.startswith("Cr"):
                sites.append(("Cr1" if sign(ix, iy) else "Cr2", p))
            else:
                sites.append((lab, p))
        species = [("Cr1", "Cr"), (a_el, a_el), ("N", "N"), ("Cr2", "Cr")]
        path = os.path.join(OUT, "inplane", comp, name)
        write_pw(path, CONTROL_RELAX, f"{comp}_{name}", species, cell, sites, kmesh,
                 mag={"Cr1": 0.4, "Cr2": -0.4})
        add(f"inplane_{comp}", f"inplane/{comp}/{name}")

# ---------------------------------------------------------------- hull
# Cr3Ga A15 (mp-1231): NM / FM / chain-AFM starts
d = json.load(open(os.path.join(OUT, "_structures", "mp-1231.json")))["data"]["attributes"]
cell = d["lattice_vectors"]
inv = [[0] * 3 for _ in range(3)]
det = (cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
       - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
       + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]))
for i in range(3):
    for j in range(3):
        c = [[cell[(j + 1) % 3][(i + 1) % 3], cell[(j + 1) % 3][(i + 2) % 3]],
             [cell[(j + 2) % 3][(i + 1) % 3], cell[(j + 2) % 3][(i + 2) % 3]]]
        inv[i][j] = (c[0][0] * c[1][1] - c[0][1] * c[1][0]) / det
frac = []
for cart, el in zip(d["cartesian_site_positions"], d["species_at_sites"]):
    frac.append((el, [sum(cart[k] * inv[k][j] for k in range(3)) % 1.0 for j in range(3)]))
cr_sites = [s for s in frac if s[0] == "Cr"]
ga_sites = [s for s in frac if s[0] == "Ga"]
for tag, species, sites, mag in (
    ("nm", [("Cr", "Cr"), ("Ga", "Ga")],
     [("Cr", p) for _e, p in cr_sites] + [("Ga", p) for _e, p in ga_sites], None),
    ("fm", [("Cr", "Cr"), ("Ga", "Ga")],
     [("Cr", p) for _e, p in cr_sites] + [("Ga", p) for _e, p in ga_sites], {"Cr": 0.3}),
    ("afm", [("Cr1", "Cr"), ("Cr2", "Cr"), ("Ga", "Ga")],
     [("Cr1" if i % 2 == 0 else "Cr2", p) for i, (_e, p) in enumerate(cr_sites)]
     + [("Ga", p) for _e, p in ga_sites], {"Cr1": 0.4, "Cr2": -0.4}),
):
    path = os.path.join(OUT, "hull", f"cr3ga_{tag}")
    write_pw(path, CONTROL_RELAX, f"cr3ga_{tag}", species, cell, sites, (8, 8, 8), mag=mag)
    add("hull", f"hull/cr3ga_{tag}")

# Al3Cr (mp-867780): NM / FM starts
d = json.load(open(os.path.join(OUT, "_structures", "mp-867780.json")))["data"]["attributes"]
cell = d["lattice_vectors"]
det = (cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
       - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
       + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]))
for i in range(3):
    for j in range(3):
        c = [[cell[(j + 1) % 3][(i + 1) % 3], cell[(j + 1) % 3][(i + 2) % 3]],
             [cell[(j + 2) % 3][(i + 1) % 3], cell[(j + 2) % 3][(i + 2) % 3]]]
        inv[i][j] = (c[0][0] * c[1][1] - c[0][1] * c[1][0]) / det
frac = []
for cart, el in zip(d["cartesian_site_positions"], d["species_at_sites"]):
    frac.append((el, [sum(cart[k] * inv[k][j] for k in range(3)) % 1.0 for j in range(3)]))
sites = [(el, p) for el, p in frac]
for tag, mag in (("nm", None), ("fm", {"Cr": 0.3})):
    path = os.path.join(OUT, "hull", f"al3cr_{tag}")
    write_pw(path, CONTROL_RELAX, f"al3cr_{tag}", [("Al", "Al"), ("Cr", "Cr")],
             cell, sites, (10, 10, 10), mag=mag)
    add("hull", f"hull/al3cr_{tag}")

# CrN AFM-[110]2 (uudd along [110] of rocksalt; free cell -> relaxes toward Pnma)
a0 = 4.135
cell = [[a0, a0, 0.0], [-a0 / 2, a0 / 2, 0.0], [0.0, 0.0, a0]]
fcc = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]


def rs_sites(shift):
    """Enumerate rocksalt sublattice sites (cubic frame + shift) unique in the new cell."""
    found = []
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                for b in fcc:
                    x = (b[0] + shift[0] + di) * a0
                    y = (b[1] + shift[1] + dj) * a0
                    z = (b[2] + shift[2] + dk) * a0
                    f = [((x + y) / (2 * a0)) % 1.0, ((y - x) / a0) % 1.0, (z / a0) % 1.0]
                    f = [round(v % 1.0, 8) % 1.0 for v in f]
                    if not any(all(abs((f[m] - g[m] + 0.5) % 1.0 - 0.5) < 1e-6
                                   for m in range(3)) for g in found):
                        found.append(f)
    assert len(found) == 4, found
    return sorted(found)


sites = [("Cr1" if f[0] < 0.5 else "Cr2", f) for f in rs_sites((0, 0, 0))]
sites += [("N", f) for f in rs_sites((0.5, 0, 0))]
write_pw(os.path.join(OUT, "hull", "crn_uudd"), CONTROL_RELAX, "crn_uudd",
         [("Cr1", "Cr"), ("Cr2", "Cr"), ("N", "N")], cell, sites, (6, 12, 8),
         mag={"Cr1": 0.4, "Cr2": -0.4})
add("hull", "hull/crn_uudd")

# eps-Cr2N AFM configs (parent 9-atom hex from production input, ibrav=4 -> explicit)
a_cr2n = 9.07068540 * BOHR
c_cr2n = 0.93166667 * a_cr2n
hexcell = [[a_cr2n, 0, 0], [-a_cr2n / 2, a_cr2n * math.sqrt(3) / 2, 0], [0, 0, c_cr2n]]
cr2n_cr = [(0.3299, 0.0, 0.2528), (0.0, 0.3299, 0.2528), (0.6701, 0.6701, 0.2528),
           (0.0, 0.6701, 0.7472), (0.6701, 0.0, 0.7472), (0.3299, 0.3299, 0.7472)]
cr2n_n = [(0.0, 0.0, 0.0), (1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.5)]
# afmc: lower plane +, upper plane -.  afmm: compensated mixed within planes.
for tag, signs in (("afmc", [1, 1, 1, -1, -1, -1]), ("afmm", [1, -1, 1, -1, 1, -1])):
    sites = [("Cr1" if s > 0 else "Cr2", list(p)) for p, s in zip(cr2n_cr, signs)]
    sites += [("N", list(p)) for p in cr2n_n]
    write_pw(os.path.join(OUT, "hull", f"cr2n_{tag}"), CONTROL_RELAX, f"cr2n_{tag}",
             [("Cr1", "Cr"), ("Cr2", "Cr"), ("N", "N")], hexcell, sites, (8, 8, 8),
             mag={"Cr1": 0.4, "Cr2": -0.4})
    add("hull", f"hull/cr2n_{tag}")
# in-plane stripe in 1x2x1 supercell
scell = [list(hexcell[0]), [2 * v for v in hexcell[1]], list(hexcell[2])]
sites = []
for iy in range(2):
    for p in cr2n_cr:
        f = [p[0], (p[1] + iy) / 2, p[2]]
        sites.append(("Cr1" if iy == 0 else "Cr2", f))
    for p in cr2n_n:
        sites.append(("N", [p[0], (p[1] + iy) / 2, p[2]]))
write_pw(os.path.join(OUT, "hull", "cr2n_stripe"), CONTROL_RELAX, "cr2n_stripe",
         [("Cr1", "Cr"), ("Cr2", "Cr"), ("N", "N")], scell, sites, (8, 4, 8),
         mag={"Cr1": 0.4, "Cr2": -0.4})
add("hull", "hull/cr2n_stripe")

# ---------------------------------------------------------------- conv (Cr2GaN)
VARIANTS = [
    ("base", {}), ("ecut60", {"ecutwfc": 60, "ecutrho": 480}),
    ("ecut80", {"ecutwfc": 80, "ecutrho": 640}), ("ecut90", {"ecutwfc": 90, "ecutrho": 720}),
    ("kcoarse", {"k": "coarse"}), ("kdense", {"k": "dense"}),
    ("sm010", {"degauss": 0.010}), ("sm020", {"degauss": 0.020}),
]
KMAP = {"afmip": {"prod": (6, 12, 2), "coarse": (4, 8, 2), "dense": (8, 16, 3)},
        "afm2": {"prod": (12, 12, 2), "coarse": (8, 8, 2), "dense": (16, 16, 3)}}
for cfg in ("afmip", "afm2"):
    fcell, fsites = parse_final(os.path.join(SCREEN, "Cr2GaN_u0", cfg, "pw.out"))
    src = open(os.path.join(SCREEN, "Cr2GaN_u0", cfg, "pw.in")).read()
    # species + magnetization layout from the original input
    labs = re.findall(r"^\s*(\S+)\s+[\d.]+\s+\S+\.UPF", src, re.M)
    mags = dict(re.findall(r"starting_magnetization\((\d)\) = ([-\d.]+)", src))
    species = []
    mag = {}
    for i, lab in enumerate(labs, 1):
        el = "Cr" if lab.startswith("Cr") else lab
        species.append((lab, el))
        if str(i) in mags:
            mag[lab] = float(mags[str(i)])
    for vname, over in VARIANTS:
        kmesh = KMAP[cfg][over.get("k", "prod")]
        extra = []
        if "ecutwfc" in over:
            extra = None  # handled by rewriting below
        path = os.path.join(OUT, "conv", cfg, vname)
        write_pw(path, CONTROL_SCF, f"conv_{cfg}_{vname}", species, fcell, fsites,
                 kmesh, mag=mag, with_ions_cell=False)
        # patch cutoffs / degauss
        f = os.path.join(path, "pw.in")
        txt = open(f).read()
        if "ecutwfc" in over:
            txt = txt.replace("ecutwfc = 70.0", f"ecutwfc = {over['ecutwfc']}.0")
            txt = txt.replace("ecutrho = 560.0", f"ecutrho = {over['ecutrho']}.0")
        if "degauss" in over:
            txt = txt.replace("degauss = 0.015", f"degauss = {over['degauss']:.3f}")
        open(f, "w").write(txt)
        add("conv", f"conv/{cfg}/{vname}")

# ---------------------------------------------------------------- fsm
for comp in ("Cr2AlN", "Cr2GaN"):
    a_el = A_ELEM[comp]
    fcell, fsites = parse_final(os.path.join(SCREEN, f"{comp}_u0", "nm", "pw.out"))
    species = [("Cr", "Cr"), (a_el, a_el), ("N", "N")]
    sites = [("Cr" if lab.startswith("Cr") else lab, p) for lab, p in fsites]
    for M in (1, 2, 4, 6):
        path = os.path.join(OUT, "fsm", comp, f"m{M}")
        write_pw(path, CONTROL_SCF, f"fsm_{comp}_m{M}", species, fcell, sites,
                 (12, 12, 2), mag={"Cr": 0.1},
                 extra_sys=[f"tot_magnetization = {M}.0"], with_ions_cell=False)
        add("fsm", f"fsm/{comp}/m{M}")
    # AFM-1 low-moment restart at the NM geometry (pattern from original afm1 input)
    a1cell, a1sites = parse_input_geom(os.path.join(SCREEN, f"{comp}_u0", "afm1", "pw.in"))
    assert [l.lstrip("Cr12") or "Cr" for l, _ in a1sites] == \
           [l.lstrip("Cr12") or "Cr" for l, _ in fsites], comp
    lab_seq = [lab for lab, _ in a1sites]
    src = open(os.path.join(SCREEN, f"{comp}_u0", "afm1", "pw.in")).read()
    labs = re.findall(r"^\s*(\S+)\s+[\d.]+\s+\S+\.UPF", src, re.M)
    species = [(lab, "Cr" if lab.startswith("Cr") else lab) for lab in labs]
    sites = [(lab, p) for lab, (_l, p) in zip(lab_seq, fsites)]
    mag = {lab: (0.1 if lab == "Cr1" else -0.1) for lab in labs if lab.startswith("Cr")}
    path = os.path.join(OUT, "fsm", comp, "afm1_lowm")
    write_pw(path, CONTROL_SCF, f"fsm_{comp}_afm1", species, fcell, sites,
             (12, 12, 2), mag=mag, with_ions_cell=False)
    add("fsm", f"fsm/{comp}/afm1_lowm")

# ---------------------------------------------------------------- u15
for comp in ("Cr2AlN", "Cr2GaN"):
    for cfg in ("fm", "afm1", "afm2", "afm3", "afmip"):
        src_f = os.path.join(SCREEN, f"{comp}_u3", cfg, "pw.in")
        txt = open(src_f).read()
        txt = re.sub(r"(U Cr\d?-3d) 3\.0", r"\1 1.5", txt)
        txt = txt.replace(f"prefix = '{comp}_{cfg}'", f"prefix = '{comp}_{cfg}_u15'")
        path = os.path.join(OUT, "u15", comp, cfg)
        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, "pw.in"), "w").write(txt)
        add(f"u15_{comp}", f"u15/{comp}/{cfg}")

# ---------------------------------------------------------------- nm_elastic (Cr2GaN)
fcell, fsites = parse_final(os.path.join(SCREEN, "Cr2GaN_u0", "nm", "pw.out"))
species = [("Cr", "Cr"), ("Ga", "Ga"), ("N", "N")]
sites = [("Cr" if lab.startswith("Cr") else lab, p) for lab, p in fsites]
STRAINS = {"exx": (0, 0), "eyy": (1, 1), "ezz": (2, 2),
           "exy": (0, 1), "exz": (0, 2), "eyz": (1, 2)}
write_pw(os.path.join(OUT, "nm_elastic", "ref"), CONTROL_IONRELAX, "nmel_ref",
         species, fcell, sites, (12, 12, 2), with_ions_cell=False)
add("nm_elastic", "nm_elastic/ref")
for sname, (i, j) in STRAINS.items():
    for mtag, d in (("m10", -0.01), ("m05", -0.005), ("p05", 0.005), ("p10", 0.01)):
        eps = [[0.0] * 3 for _ in range(3)]
        if i == j:
            eps[i][i] = d
        else:
            eps[i][j] = eps[j][i] = d / 2  # tensor shear; engineering gamma = d
        newcell = [[fcell[r][c] + sum(fcell[r][k] * eps[k][c] for k in range(3))
                    for c in range(3)] for r in range(3)]
        path = os.path.join(OUT, "nm_elastic", f"{sname}_{mtag}")
        write_pw(path, CONTROL_IONRELAX, f"nmel_{sname}_{mtag}", species, newcell,
                 sites, (12, 12, 2), with_ions_cell=False)
        add("nm_elastic", f"nm_elastic/{sname}_{mtag}")

# ---------------------------------------------------------------- nm_phonon (Cr2GaN)
alat = math.sqrt(sum(v * v for v in fcell[0]))
c_len = math.sqrt(sum(v * v for v in fcell[2]))
QPTS = {"gamma": (0.0, 0.0, 0.0),
        "m": (0.5, 0.5 / math.sqrt(3), 0.0),
        "a": (0.0, 0.0, 0.5 * alat / c_len)}
for qname, xq in QPTS.items():
    path = os.path.join(OUT, "nm_phonon", qname)
    write_pw(path, CONTROL_SCF, f"nmph_{qname}", species, fcell, sites,
             (12, 12, 2), conv="1.0d-10", with_ions_cell=False)
    open(os.path.join(path, "ph.in"), "w").write(f"""NM Cr2GaN phonon control at {qname}
&INPUTPH
  prefix = 'nmph_{qname}'
  outdir = './tmp'
  fildyn = 'dyn_{qname}'
  tr2_ph = 1.0d-14
/
{xq[0]:.9f} {xq[1]:.9f} {xq[2]:.9f}
""")
    add("nm_phonon", f"nm_phonon/{qname}")

# ---------------------------------------------------------------- dos_fix
for comp in ("Cr2AlN", "Cr2GaN"):
    path = os.path.join(OUT, "dos_fix", comp)
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, "dos.in"), "w").write(f"""&DOS
  prefix = '{comp}'
  outdir = './tmp'
  fildos = '{comp}_wide.dos'
  emin = -20.0
  emax = 25.0
  deltae = 0.01
/
""")
    open(os.path.join(path, "projwfc.in"), "w").write(f"""&PROJWFC
  prefix = '{comp}'
  outdir = './tmp'
  filpdos = '{comp}_wide'
  emin = -20.0
  emax = 25.0
  deltae = 0.01
/
""")

# ---------------------------------------------------------------- runs lists + SLURM
SLURM = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    {body}
done < "$BASE/runs_{name}.txt"
"""
PW_BODY = ('[ -f pw.out ] && grep -q "JOB DONE" pw.out && continue\n    '
           'srun --input=none --mpi=pmix pw.x -nk 8 -inp pw.in > pw.out')
PH_BODY = ('srun --input=none --mpi=pmix pw.x -nk 8 -inp pw.in > pw.out\n    '
           'srun --input=none --mpi=pmix ph.x -nk 8 -inp ph.in > ph.out')
for name, lst in runs.items():
    open(os.path.join(OUT, f"runs_{name}.txt"), "w").write("\n".join(lst) + "\n")
    body = PH_BODY if name == "nm_phonon" else PW_BODY
    open(os.path.join(OUT, f"job_{name}.slurm"), "w").write(SLURM.format(name=name, body=body))

# dos_fix job: runs in the existing 05_electronic dirs on scratch
open(os.path.join(OUT, "job_dos_fix.slurm"), "w").write("""#!/bin/bash
#SBATCH --job-name=dos_fix
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
for COMP in Cr2AlN Cr2GaN; do
    cd "$BASE/../05_electronic/$COMP" || exit 1
    srun --input=none --mpi=pmix -n 8 dos.x -inp "$BASE/dos_fix/$COMP/dos.in" > dos_wide.out
    srun --input=none --mpi=pmix -n 8 projwfc.x -inp "$BASE/dos_fix/$COMP/projwfc.in" > projwfc_wide.out
done
""")

for name in sorted(runs):
    print(f"{name}: {len(runs[name])} runs")
print("dos_fix: 2 post-processing runs")
total = sum(len(v) for v in runs.values())
print(f"total pw.x runs: {total}; bundles: {len(runs) + 1}")
