# abICS-LPR: local perturbation-relaxation for charge/spin order in DFT+*U*

This repository is a **research fork of [abICS](https://github.com/issp-center-dev/abICS)**
that adds the *local perturbation-relaxation* (LPR) method for optimizing the
electronic configuration (charge and spin order) in DFT+*U* calculations of
transition metal oxides.

It is not the official abICS distribution. If you want abICS for
configurational sampling of disordered systems (lattice-gas Monte Carlo with
machine-learning potentials), use the
[upstream repository](https://github.com/issp-center-dev/abICS) and its
[manual](https://issp-center-dev.github.io/abICS/docs/master/en/html/index.html).
Everything upstream abICS provides is still present in this fork; the additions
are described below.

## What the LPR method does

DFT+*U* calculations of transition metal oxides often converge to a metastable
solution rather than the electronic ground state, because there are many ways
to occupy the localized *d*/*f* orbitals on each site and many charge/spin
arrangements over the sites of a supercell. LPR is a heuristic search over
these solutions. Starting from an ordinary relaxed DFT+*U* calculation, it
repeats three steps:

1. **Local perturbation.** Pick one atom at random from a list of target
   species (typically the transition metals) and distort its surroundings.
2. **Relaxation.** Run a full geometry optimization, starting from the wave
   function of the last accepted step.
3. **Accept or reject.** Accept the relaxed structure and its wave function
   with the Metropolis probability min(1, exp(−Δ*E*/*k*<sub>B</sub>*T*)), where
   *T* is a fictitious temperature. If rejected, the last accepted
   structure/wave function pair is reused.

The perturbations are meant to push the electronic system out of a local
minimum:

| Perturbation | Purpose | Name in the input file |
|---|---|---|
| Displace the target atom in a random direction | Induce spin flips | `perturb` |
| Move its neighbours towards it (compression) or away from it (decompression) | Induce electron localization or delocalization | `moveinout` |
| Flip the spin of one site through occupation matrix control, then release the constraint | Direct spin flip | `spinflip` |
| Impose a preset occupation matrix on one site through occupation matrix control, then release the constraint | Put the site into a chosen charge/spin state | `setstate` |

Neighbours are found with pymatgen's `CutOffDictNN` using the VESTA bond
cutoffs. The first two perturbations are the ones described in the paper; the
third is an additional option in the code.

The structure and wave function of the current state are saved at every
step, so the low-energy configurations found along the way can be analysed
afterwards. The
method does not guarantee convergence to the ground state; several independent
runs are recommended.

## What this fork adds to abICS

- `abics_spinqa`, a driver for LPR runs (`abics/scripts/main_spinqa.py`), and
  the model behind it (`abics/applications/spin_quasi_anneal/`).
- Wave function handling in the VASP interface: the `WAVECAR` of the last
  accepted step is fed to the next calculation and saved at each step.
- Reading on-site occupation matrices from `OUTCAR` and writing `OCCMATRIX`
  files for occupation matrix control.
- Single-stepping: `abics_spinqa` writes the input for the next DFT
  calculation and exits, so that the DFT code is run by your own job script
  rather than from inside abICS.

In the code and input files the method is called `spinQA` (its working name);
in the paper it is called LPR. They are the same thing.

## Requirements

- Python 3.9 or later, with numpy, scipy, toml, mpi4py (and an MPI library),
  pymatgen and qe-tools. These are the same as for upstream abICS.
- [VASP](https://www.vasp.at/) for the DFT+*U* calculations. LPR is
  implemented for the VASP interface only.
- For the `spinflip` and `setstate` perturbations only: a VASP build with the occupation
  matrix control patch (the `OCCEXT` tag and `OCCMATRIX` file).

## Installation

Install from source. The package is still named `abics`, so it replaces any
upstream abICS in the same Python environment; a separate virtual environment
is recommended.

```bash
python3 -m pip install Cython
```

```bash
git clone https://github.com/skasamatsu/abics_wf
```

```bash
python3 -m pip install ./abics_wf
```

## Running an LPR calculation

### Input

`abics_spinqa` reads the same kind of TOML file as `abics_sampling`. The parts
that matter for LPR are:

```toml
[sampling]
nreplicas = 4            # number of runs carried out side by side
nprocs_per_replica = 1
kTstart = 1000.0         # fictitious temperature (K)
kTend = 1000.0
nsteps = 2               # each invocation advances one step; see "Run loop"
RXtrial_frequency = 1000000   # no replica exchange: replicas are independent runs
sample_frequency = 1     # must be 1
print_frequency = 1

[sampling.spinQA]
perturb_distance = 0.5       # displacement of the target atom (angstrom)
moveinout_distance = 0.5     # displacement of each neighbour (angstrom)
perturb_species = ["Ni"]     # species that may be chosen as the target atom

[sampling.spinQA.trial_weights]   # relative weights; omitted types get 0
perturb = 1.0
moveinout = 1.0
spinflip = 0.0

[sampling.solver]
type = "vasp"
path = "vasp_std"
base_input_dir = "./baseinput"    # INCAR, KPOINTS, POTCAR for the relaxation
run_scheme = "mpi_spawn_ready"

[config]
unitcell = [[4.17, 0.0, 0.0], [0.0, 4.17, 0.0], [0.0, 0.0, 4.17]]
supercell = [2, 2, 2]

[[config.base_structure]]
type = "Ni"
coords = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]

[[config.base_structure]]
type = "O"
coords = [[0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]
```

If `[sampling.spinQA]` is omitted, the defaults are 0.5 Å for both distances,
`perturb_species = ["Ni", "Mn", "Co", "Fe", "Ti", "Nb"]`, and weights of
`perturb = 1.0, moveinout = 1.0, spinflip = 0.0`. These are the weights used
for the calculations in the paper: displacement is chosen half of the time, and `moveinout` then picks compression or
decompression with equal probability, so each of those is chosen a quarter of
the time.

The base `INCAR` should describe a spin-polarized DFT+*U* geometry
optimization that writes a `WAVECAR`.

### Run loop

Each invocation of `abics_spinqa` advances every replica by one DFT
calculation:

1. Run `abics_spinqa`. It writes VASP input files to `<replica>/output` for
   each replica, lists those directories in `rundirs.txt`, and exits.
2. Run VASP in each directory listed in `rundirs.txt`.
3. Run `abics_spinqa` again. It reads the results, applies the Metropolis
   test, saves the step, prepares the input for the next trial, and exits.
4. Repeat steps 2 and 3. The number of LPR steps is the number of times this
   loop is repeated, not `nsteps`.

A job script therefore looks like this:

```bash
mpiexec -np 4 abics_spinqa input.toml
for step in $(seq 1 500); do
    for d in $(cat rundirs.txt); do
        (cd $d && mpiexec -np 32 vasp_std > stdout.log)
    done
    mpiexec -np 4 abics_spinqa input.toml
done
```

The first DFT calculation (step 0) is the relaxation of the initial structure;
its structure and wave function are saved like those of any other step.

### Starting from a finished VASP run

By default step 0 starts from the structure in `[config]` without a wave
function. To start from the result of an earlier relaxation, give its directory:

```toml
[sampling.spinQA]
init_dir = "/path/to/relaxed_run"   # CONTCAR and WAVECAR are read from here
```

Step 0 is still calculated, so that its energy is obtained with the settings in
`baseinput`, but it starts from these positions and this wave function. The same
start is used for all replicas. `init_dir` is read only until step 0 is finished.

- The cell and composition must agree with `[config]`, with the atoms of each
  species in the same order.
- Whenever abICS writes a `WAVECAR` (also for the later steps), it makes sure that
  the `INCAR` tells VASP to read it: `ISTART` is set to 1 if it is missing or 0.
- `MAGMOM` is taken from `baseinput/INCAR` as always; abICS prints a warning if it
  differs from the `INCAR` in `init_dir`.

### Rejecting unchanged trials early

Many trials relax back to the state they started from. With the following option
such a trial is stopped and rejected as soon as the charge/spin state after an ionic
step is the same as in the current (last accepted) state. It is off by default.

```toml
[sampling.spinQA.reject_unchanged]
enabled = true
moment_tol = 0.2        # largest change of any site moment (Bohr magneton)
occupation_tol = 0.3    # largest change of any onsite density matrix element
min_ionic_steps = 1     # do not stop before this ionic step
```

VASP has to be run through `abics_spinqa_watch`, which follows the `OUTCAR` and stops
VASP with a `STOPCAR`. In the run loop above, the VASP line becomes

```bash
abics_spinqa_watch $d mpiexec -np 32 vasp_std > $d/stdout.log
```

Without the option the command is just run, so this line can always be used.

Everything after the directory is the usual command for VASP on your system
(`mpiexec`, `srun`, a script, ...). It is started in that directory and must not return
before VASP has ended; use a script, or `bash -c "..."`, if shell syntax is needed.

`abics_spinqa_watch` is an additional process for each running VASP, on the node of the
batch script. It has one thread, is not an MPI rank and sleeps nearly all the time: it
looks at the `OUTCAR` every 5 seconds (`--interval`), which took about 0.5 s of CPU time
in 1300 s for a 28 MB `OUTCAR`. There is normally no need to reserve a core for it. If
VASP turns out to be slower with it, for example because the batch script is bound to the
cores used by VASP, leave one core free. Do not use this option on systems that do not
allow any process besides the MPI ranks.

- A trial is stopped only if **all** sites are within both tolerances. The check is
  made after every ionic step whose SCF cycle reached `EDIFF` (a step that used all
  `NELM` SCF steps is never a reason to stop), so a state that changes and then comes back is also
  recognized. A trial that is stopped is never accepted, whatever its energy.
- The `INCAR` needs `ISPIN = 2` and `LORBIT >= 10` (site moments), and should have
  `LDAUPRINT >= 1` (onsite density matrices; otherwise only the moments are compared).
- The comparison is made before the relaxation is finished. A state that would have
  changed only later, or a lower-energy *structure* with the same charge/spin state, is
  missed. Increase `min_ionic_steps` or lower the tolerances to be more careful.
- The tolerances were chosen from 16 unfinished relaxations of a Li-Ni-Mn-Co oxide
  (0.5 angstrom moves of one metal atom, 0.3 angstrom moves of its neighbours); check
  them for other systems.
- It works with the RXMC sampler, a single `base_input_dir`, and without `spinflip`.

### Setting a preset charge/spin state

A `setstate` trial picks one atom of `perturb_species`, picks a state for it from a pool
of preset onsite occupation matrices of its species, and runs two relaxations: one with
these matrices imposed on the atom (occupation matrix control, `OCCEXT = 1`), then one
without the constraint that starts from the structure and wave function of the first.
Only the energy of the second enters the Metropolis test. States whose matrices differ
from the present ones of the atom by at most `same_tol` in every element are not offered.

```toml
[sampling.spinQA]
constrained_algo = "Normal"   # ALGO of the run with the matrices imposed (default)
release_algo = "Normal"       # ALGO of the run after the constraint is released (default)

[sampling.spinQA.trial_weights]
setstate = 1.0

[sampling.spinQA.occupation_pool]
file = "pool.toml"    # the preset states
same_tol = 0.3        # default
spin = "random"       # default: either spin direction; "keep": as given in the file

[sampling.spinQA.constrained_incar]   # optional: INCAR tags of the constrained run only
IBRION = 3
EDIFFG = -0.1
```

The pool file has one table per state, `majority` and `minority` being the matrices of
the two spin components as VASP prints them (`LDAUPRINT = 1`):

```toml
[[Ni]]
label = "Ni2+ S=1"
majority = [[...], [...], [...], [...], [...]]
minority = [[...], [...], [...], [...], [...]]
```

`constrained_algo`, `release_algo` and `constrained_incar` also apply to `spinflip`
trials; all other runs use the base `INCAR` unchanged. `setstate` needs `ISPIN = 2`,
`LORBIT >= 10` and `LDAUPRINT >= 1` in the base `INCAR`, and can be combined with the
early rejection of unchanged trials (the constrained run is never stopped). In the run
loop one `setstate` trial takes two rounds, and both runs carry the same trial number.

### Output

In each replica directory (`0/`, `1/`, ...):

| File | Contents |
|---|---|
| `obs.dat` | Step number, temperature and total energy at each step |
| `structure.N.vasp` | Relaxed structure at step N |
| `structure_norel.N.vasp` | Perturbed structure before relaxation at step N |
| `WAVECAR.N` | Wave function at step N |
| `minE.vasp` | Structure (before relaxation) of the lowest-energy step so far |
| `trials.csv` | One line per trial, if `trials = true` (see "Log of the trials") |
| `trials/FILE.N.gz` | Files listed in `keep_outputs`, of every trial N |

### Log of the trials

`obs.dat` holds the energy of the current state, so a rejected trial leaves no
trace of its energy. The following optional table records every trial. All
settings are off by default, and none affects the sampling.

```toml
[sampling.spinQA.log]
trials = true                          # write <replica>/trials.csv
keep_outputs = ["OUTCAR", "OSZICAR"]   # keep these files of every trial (gzip)
link_wavecar = true                    # WAVECAR.N of an unchanged state is a link
```

abICS writes the wave function of the current state as `<replica>/WAVECAR.N` after
every step. After a rejected trial this is a copy of the previous file. With
`link_wavecar = true`, `WAVECAR.N` is then a symbolic link to the file of the step
where this wave function was first written (the contents are compared, byte by byte),
so only accepted steps take disk space. Copy such a directory with a tool that keeps
symbolic links (`rsync -a`, `cp -a`, `tar`).

Columns of `trials.csv` (an empty field means "not available"):

| Column | Contents |
|---|---|
| `step` | Step number, as in `obs.dat` |
| `trial_type`, `atom`, `species` | Type of the move and its target atom (position in POSCAR, from 1); `initial` for step 0 |
| `energy_before`, `energy_trial` | Energies (eV) compared in the Metropolis test |
| `accepted` | 1 or 0 |
| `run_status` | `ionic_converged`, `ended` (normal end without ionic convergence) or `incomplete` (no normal end: crashed or killed) |
| `ionic_steps`, `scf_steps` | Numbers of steps of the VASP run |
| `nelm_hits` | Ionic steps whose SCF cycle used all `NELM` steps |
| `max_electron_error` | Largest deviation of the number of electrons from `NELECT` in any SCF step |
| `bad_scf_steps` | Number of SCF steps where it is larger than 0.0005 |
| `last_scf_bad` | 1 if this happened in the last SCF step of an ionic step, so that its forces are suspect |
| `early_rejected` | 1 if the trial was stopped because the state was unchanged (see "Rejecting unchanged trials early"); `energy_trial` is then the energy of the ionic step where this was found |
| `target_state`, `target_spin` | `setstate` only: label of the imposed state and its majority spin component (1 or 2) |
| `state_before`, `state_after` | `setstate` only: pool state nearest to the atom's matrices before the trial and after the free relaxation |
| `target_reached` | `setstate` only: 1 if the final matrices are within `same_tol` of the imposed ones |

The status is only recorded: as before, a trial whose VASP run did not converge
or end normally is still judged by its last energy.

## Relation to upstream abICS

This fork tracks the `develop` branch of upstream abICS. The original
functionality (`abics_sampling`, `abics_mlref`, `abics_train`, `st2abics` and
the rest) is unchanged, and the upstream manual applies to it:

- [English manual](https://issp-center-dev.github.io/abICS/docs/master/en/html/index.html)
- [Japanese manual](https://issp-center-dev.github.io/abICS/docs/master/ja/html/index.html)
- [abICS official page](https://www.pasums.issp.u-tokyo.ac.jp/abics)

LPR is not covered by the upstream manual; this README is its documentation
for now.

## Citation

If you use the LPR method, please cite:

> Shusuke Kasamatsu and Akihide Kuwabara, "Local perturbation-relaxation
> method for optimization of charge/spin order in DFT+*U* calculations of
> complex transition metal oxides", in preparation.

Please also cite the abICS paper, on which this code is built:

> Shusuke Kasamatsu, Yuichi Motoyama, Kazuyoshi Yoshimi and Tatsumi Aoyama,
> "Configuration sampling in multi-component multi-sublattice systems enabled
> by ab initio Configuration Sampling toolkit (abICS)",
> [Sci. Technol. Adv. Mater. Methods 3, 2284128 (2023)](https://doi.org/10.1080/27660400.2023.2284128)
> ([arXiv:2309.04769](https://arxiv.org/abs/2309.04769)).

```bibtex
@article{kasamatsu2023configuration,
  author    = {Shusuke Kasamatsu and Yuichi Motoyama and Kazuyoshi Yoshimi and Tatsumi Aoyama},
  title     = {Configuration sampling in multi-component multi-sublattice systems enabled by ab initio Configuration sampling toolkit ({abICS})},
  journal   = {Science and Technology of Advanced Materials: Methods},
  volume    = {3},
  number    = {1},
  pages     = {2284128},
  year      = {2023},
  publisher = {Taylor \& Francis},
  doi       = {10.1080/27660400.2023.2284128}
}
```

## License

This program is distributed under the GNU General Public License version 3
([GPL v3](http://www.gnu.org/licenses/gpl-3.0.en.html)), the same license as
upstream abICS.

## Authors

- LPR method and this fork: Shusuke Kasamatsu
- abICS: Shusuke Kasamatsu, Yuichi Motoyama, Tatsumi Aoyama, Kazuyoshi Yoshimi
