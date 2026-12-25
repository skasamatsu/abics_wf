# ab-Initio Configuration Sampling tool kit (abICS)
"""Site rule: which states each site may take.

A state that does not survive the relaxation on a site should not be offered to the sampler there. The rule is
a table site -> set of states (labels without the spin direction). It can be derived from finished
calculations: a state is allowed on a site when it is the final state there often enough.

Use in abics_charge_spin: write a small module next to the input file,

    from abics.applications.charge_spin_lattice.rule import SiteRule
    allowed = SiteRule.from_file("rule.json").allowed

and set state_constraint = "<module>.allowed" in [sampling.charge_spin].
"""
from __future__ import annotations

import collections
import json
import math

from abics.exception import InputError

from .labels import state_key


class SiteRule:
    def __init__(self, allowed: list[set[str]]):
        """allowed[i] = states (without spin direction) that site i may take; sites in the order of the
        configurations, i.e. the sublattices of the input one after the other."""
        self.table = [set(a) for a in allowed]

    def allowed(self, names) -> bool:
        """Constraint function of abics_charge_spin: names = list per sublattice of the state names."""
        flat = [x for sub in names for x in sub]
        if len(flat) != len(self.table):
            raise InputError("site rule: {} sites in the rule, {} in the configuration".format(len(self.table), len(flat)))
        return all(state_key(x) in a for x, a in zip(flat, self.table))

    def sites_of(self, state: str) -> list[int]:
        """Sites (from 0) on which the state (without direction) is allowed."""
        return [i for i, a in enumerate(self.table) if state in a]

    def to_file(self, fname: str) -> None:
        with open(fname, "w") as f:
            json.dump({"allowed": [sorted(a) for a in self.table]}, f, indent=0)

    @classmethod
    def from_file(cls, fname: str) -> "SiteRule":
        with open(fname) as f:
            return cls([set(a) for a in json.load(f)["allowed"]])


def occurrence_rule(configs, min_count: int = 2, min_fraction: float = 0.02, states=None) -> SiteRule:
    """Rule from the final states of finished calculations.

    The most frequent state of a site is always allowed. Any other state is allowed on a site when it is the
    final state there in at least max(min_count, min_fraction * number of configurations) of them. If states
    is given, only those (labels without direction) can be allowed besides the most frequent one.
    """
    n = len(configs)
    if n == 0:
        raise InputError("occurrence_rule: no configurations")
    need = max(min_count, int(math.ceil(min_fraction * n)))
    nsites = len(configs[0])
    cnt = [collections.Counter() for _ in range(nsites)]
    for c in configs:
        if len(c) != nsites:
            raise InputError("occurrence_rule: configurations of different length")
        for i, x in enumerate(c):
            cnt[i][state_key(x)] += 1
    table = []
    for c in cnt:
        a = {c.most_common(1)[0][0]}
        a |= {s for s, k in c.items() if k >= need and (states is None or s in states)}
        table.append(a)
    return SiteRule(table)
