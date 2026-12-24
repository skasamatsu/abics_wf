"""
Stand-in for VASP that writes an OUTCAR step by step and obeys STOPCAR.
Used by test_spinqa_unchanged.py; imports nothing slow because it is also run as a program.
"""

import json
import os
import shutil
import time


def scf_block(ionic, scf, moments, shift=0.0):
    """Onsite density matrices of one SCF step: 4 atoms with a d shell"""
    text = f"------------- Iteration   {ionic:4d}({scf:4d})  -------------\n"
    for atom in range(4):
        text += f"atom ={atom + 1:4d}  type =  1  l = 2\n \n onsite density matrix\n \n"
        for spin in (1, -1):
            text += f"spin component  {1 if spin == 1 else 2}\n \n"
            d = 0.5 + spin * moments[atom] / 10 + (shift if atom == 0 else 0.0)
            for i in range(5):
                text += "".join("%8.4f" % (d if i == j else -0.001) for j in range(5)) + "\n"
            text += " \n"
        text += " occupancies and eigenvectors\n \n o = 0.9 v = 0.1 0.2 0.3 0.4 0.5\n \n"
    return text


EDIFF = "----- aborting loop because EDIFF is reached -----\n"
NELM = "----- aborting loop EDIFF was not reached (unconverged)  -----\n"
STOP = "----- aborting loop because hard stop was set -----\n"


def moment_block(moments):
    text = " magnetization (x)\n \n# of ion       s       p       d       tot\n" + "-" * 42 + "\n"
    for i, m in enumerate(moments):
        text += "%5d %12.3f%8.3f%8.3f%8.3f\n" % (i + 1, 0.0, 0.0, m, m)
    # the columns of the last line can run together
    return text + "-" * 42 + "\ntot %15.3f%8.3f%8.3f%8.3f\n \n" % (0, 0, sum(moments), sum(moments))


def full_outcar(states, shift=0.0):
    text = ""
    for i, m in enumerate(states):
        # the SCF steps before the last one must not matter
        text += scf_block(i + 1, 1, m[::-1], shift=0.4) + scf_block(i + 1, 2, m, shift)
        text += EDIFF + moment_block(m)
    return text + moment_block(states[-1])  # VASP prints them again at the end


def fake_vasp():
    """Follows plan.json: site moments of each ionic step, those (from 1) without SCF
    convergence and the energy; an interrupted ionic step has a meaningless energy"""
    with open("plan.json") as f:
        plan = json.load(f)

    def stopped():
        return os.path.exists("STOPCAR") and "LABORT = .TRUE." in open("STOPCAR").read()

    n = 0
    with open("OUTCAR", "w") as out, open("OSZICAR", "w") as osz:
        for m in plan["states"]:
            for scf in range(1, 4):
                time.sleep(plan["sleep"])
                out.write(scf_block(n + 1, scf, m))
                out.flush()
                if stopped():
                    break
            n += 1
            bad = n in plan.get("unconverged", [])
            out.write(STOP if stopped() else NELM if bad else EDIFF)
            energy = plan["energy"] + (700.0 if stopped() else 0.0)
            out.write(moment_block(m))
            out.flush()
            osz.write("%4d F= %.8E E0= %.8E  d E =0.0  mag= 1.0\n" % (n, energy, energy))
            osz.flush()
            shutil.copyfile("POSCAR", "CONTCAR")
            if stopped():
                os.remove("STOPCAR")
                break
        out.write(moment_block(m))
        out.write(" General timing and accounting informations for this job:\n")
    with open("WAVECAR", "wb") as f:
        f.write(b"%d" % n)
    t = os.stat("INCAR").st_mtime + 1
    os.utime("OSZICAR", (t, t))


if __name__ == "__main__":
    fake_vasp()
