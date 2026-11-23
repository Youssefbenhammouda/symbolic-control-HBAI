# Symbolic control

Symbolic controllers built on a grid abstraction, with safety and reachability synthesis (Girard, Meyer & Saoud 2024).

## Setup

Python 3.10 or newer. From this folder:

```
pip install -r requirements.txt
jupyter notebook
```

The code runs on NumPy. If CuPy is installed and an NVIDIA GPU is present, it runs on the GPU instead. Set `FORCE_CPU=1` to force NumPy.

## Problems

| Problem | Notebook | Task |
|---|---|---|
| Robot (unicycle, 3 states) | [robot.ipynb](robot.ipynb) | Reach R1 or R2, then R3, never touch R4 |
| Rooms, the naive way (N = 5) | [rooms-naive.ipynb](rooms-naive.ipynb) | Keep every room in [17, 22] °C forever, on the full grid of 10^N cells |
| Rooms, maximal controller per symmetry class (N = 11) | [rooms-maximal-safety-optimized.ipynb](rooms-maximal-safety-optimized.ipynb) | Same task, all the safe commands of one cell per class of rotations and reversals, each distinct row stored once |
| Rooms, one command per cell (N = 11) | [rooms-maximal-safety-optimized-1-command-perCell.ipynb](rooms-maximal-safety-optimized-1-command-perCell.ipynb) | Same task, first safe command stored for one cell per class |
| Rooms, per room (N = 2 000 000) | [rooms.ipynb](rooms.ipynb) | Same task, one table for one room |

Each notebook builds the abstraction, synthesizes the controller and simulates one run. The naive rooms notebook runs through `core/` on the CPU. The other rooms notebooks are standalone: they use the one-room table instead of `core/`. They run on NumPy; the two symmetry-class notebooks also use Numba to find the classes.

## Rooms: levels of optimization

The maximal safety controller (Theorem 2) is `H(cell)` = every command whose successors stay in the safety domain. Levels 1, 2 and 3 compute the same `H` and store it in three ways. Level 2b keeps only the first safe command of each class.

| | 1. Naive | 2. Symmetry classes | 2b. One command per class | 3. Per room |
|---|---|---|---|---|
| Notebook | [rooms-naive](rooms-naive.ipynb) | [rooms-maximal-safety-optimized](rooms-maximal-safety-optimized.ipynb) | [...-1-command-perCell](rooms-maximal-safety-optimized-1-command-perCell.ipynb) | [rooms](rooms.ipynb) |
| Abstraction | full grid through `core/`: 10^N cells x 3^N commands | one-room table: 3 x 10^3 entries | one-room table | one-room table |
| Safety domain | Algorithm 1 (stops after one iteration) | every cell, proved from the table | every cell, proved from the table | every cell, proved from the table |
| Controller | `H` for every cell: 10^N rows of 3^N bits | `H` for one cell per class, about 10^N / (2N) classes: each distinct row of 3^N bits stored once, a row number per class (2 bytes), keys in buckets (2 bytes) | first safe command for one cell per class: packed, 2 bytes up to N = 10 and 3 for N = 11, keys in buckets (2 bytes) | `H` = `~leaves`, 3 x 10^3 bits |
| Size, N = 5 | 3.0 MB | 0.02 MB of row numbers + 0.02 MB of keys + at most 83 rows (2.6 kB) | 0.02 MB + 0.02 MB of keys | 3000 bits |
| Largest N run | 5 (14.4 s + 4.0 s, 4.4 GB) | 8 with one row per class (4.4 s + 83 s, 5.7 GB); N = 11 with row numbers not run yet | 11 (2988 s, 27.5 GB) | 2 000 000 |

What each level removes:

1. **Naive to symmetry classes.** A command keeps the ring safe exactly when it keeps every room safe, so the one-room table replaces the abstraction of the full grid. Rotating or reversing the ring moves the safe commands the same way, so a class of up to 2N cells shares one row of `H`. This saves a factor of at most 2N. Many classes also have exactly the same row, so each distinct row is stored once (at most 16 008 rows for N = 11) and a class keeps only the number of its row: 4 bytes per class with its key, instead of 3^N bits. N = 11 then takes about 18.6 GB instead of 100.7 TB (computed, not run yet).
2. **Symmetry classes to one command per class.** Only the first safe command is kept, and the scan of the commands stops there, jumping over every command that fails in the same room. A class takes 2 bytes instead of 3^N bits. The sorted keys are grouped in buckets by their first digits, so each key keeps only its last 4 digits (2 bytes instead of 8). Only the cells that start with their smallest digit are generated to find the classes. Commands are packed in just enough bytes (2 up to N = 10, 3 for N = 11). N = 11: 4 545 954 550 classes, 13.6 GB of commands + 9.1 GB of keys, synthesis 2988 s, peak 27.5 GB, every state controllable.
3. **To per room.** `H(cell)` is the product of one set per room: the safe levels for that room's (left, own, right) triple. So `H` never needs a row per cell; the one-room table holds it for every N. [rooms.ipynb](rooms.ipynb) then picks the first safe level of each room (`rooms.controller`); any other level of `~leaves` is also safe.

Levels 1, 2 and 3 give the same share of safe (cell, command) pairs for N = 5: 79.49 %.

## Layout

| Path | Content |
|---|---|
| `backend.py` | NumPy or CuPy selection, precision |
| `core/grid.py` | Grid, cell ids, boxes |
| `core/reach.py` | Abstraction: reachable boxes per (command, cell) |
| `core/synth.py` | Safety and reachability synthesis |
| `core/product.py` | Region labels, product with the task automaton |
| `core/sim.py` | Closed-loop simulation |
| `problems/robot.py` | Robot dynamics, regions, task automaton |
| `problems/rooms_naive.py` | Rooms as a grid problem for `core/`: 10^N cells, 3^N commands |
| `problems/rooms_maximal_safety_optimized.py` | Rooms: symmetry classes, maximal controller (distinct rows + row number per class) and its lookup, first safe command per class and its lookup |
| `problems/rooms.py` | Rooms dynamics, one-room table, safety controller |
