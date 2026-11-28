"""CPU sets for serve_copies.sh: each copy gets an equal share of the vCPUs of the NUMA node its
NeuronCores attach to, from `neuron-ls`'s CPU AFFINITY column (trn2.48xlarge: 4 logical cores per
device at LNC=2).

  python tools/neuron/cpusets.py CORES COPIES [CORE_OFFSET]   # prints the ';'-separated sets
"""

import re
import subprocess
import sys

cores, copies = int(sys.argv[1]), int(sys.argv[2])
offset = int(sys.argv[3]) if len(sys.argv) > 3 else 0
core_cpus = {}
for line in subprocess.run(["neuron-ls"], capture_output=True, text=True).stdout.splitlines():
    m = re.match(
        r"\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)-(\d+)\s*\|.*?\|\s*([\d,\-]+)\s*\|\s*\d+\s*\|", line
    )
    if m:
        cpus = []
        for part in m.group(3).split(","):
            a, b = map(int, part.split("-"))
            cpus += range(a, b + 1)
        for c in range(int(m.group(1)), int(m.group(2)) + 1):
            core_cpus[c] = tuple(cpus)
groups: dict = {}
for i in range(copies):
    groups.setdefault(core_cpus[offset + i * cores], []).append(i)
sets = [""] * copies
for cpus, members in groups.items():
    share = len(cpus) // len(members)
    for j, i in enumerate(members):
        sets[i] = ",".join(map(str, cpus[j * share : (j + 1) * share]))
print(";".join(sets))
