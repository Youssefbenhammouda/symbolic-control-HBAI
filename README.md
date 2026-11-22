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
| Rooms, maximal controller per symmetry class (N = 8) | [rooms-maximal-safety-optimized.ipynb](rooms-maximal-safety-optimized.ipynb) | Same task, `H` stored for one cell per class of rotations and reversals |
| Rooms, one command per cell (N = 10) | [rooms-maximal-safety-optimized-1-command-perCell.ipynb](rooms-maximal-safety-optimized-1-command-perCell.ipynb) | Same task, first safe command stored for one cell per class |
| Rooms, per room (N = 2 000 000) | [rooms.ipynb](rooms.ipynb) | Same task, one table for one room |

Each notebook builds the abstraction, synthesizes the controller and simulates one run. The naive rooms notebook runs through `core/` on the CPU. The other rooms notebooks are standalone (NumPy only): they use the one-room table instead of `core/`.

## Rooms: three levels of optimization

The maximal safety controller (Theorem 2) is `H(cell)` = every command whose successors stay in the safety domain. The three rooms notebooks compute the same `H` and store it in three ways.

| | 1. Naive | 2. Symmetry classes | 2b. One command per class | 3. Per room |
|---|---|---|---|---|
| Notebook | [rooms-naive](rooms-naive.ipynb) | [rooms-maximal-safety-optimized](rooms-maximal-safety-optimized.ipynb) | [...-1-command-perCell](rooms-maximal-safety-optimized-1-command-perCell.ipynb) | [rooms](rooms.ipynb) |
| Abstraction | full grid through `core/`: 10^N cells x 3^N commands | one-room table: 3 x 10^3 entries | one-room table | one-room table |
| Safety domain | Algorithm 1 (stops after one iteration) | every cell, proved from the table | every cell, proved from the table | every cell, proved from the table |
| Controller | `H` for every cell: 10^N rows of 3^N bits | `H` for one cell per class: about 10^N / (2N) rows of 3^N bits | first safe command for one cell per class: packed, 2 bytes up to N = 10 and 3 for N = 11, keys in buckets (2 bytes) | `H` = `~leaves`, 3 x 10^3 bits |
| Size, N = 5 | 3.0 MB | 0.33 MB + 0.08 MB of keys | 0.02 MB + 0.02 MB of keys | 3000 bits |
| Largest N run | 5 (14.4 s + 4.0 s, 4.4 GB) | 8 (4.4 s + 83 s, 5.7 GB) | 10 (not run yet) | 2 000 000 |

What each level removes:

1. **Naive to symmetry classes.** A command keeps the ring safe exactly when it keeps every room safe, so the one-room table replaces the abstraction of the full grid. Rotating or reversing the ring moves the safe commands the same way, so a class of up to 2N cells shares one row of `H`. This saves a factor of at most 2N: the table still grows like 10^N x 3^N.
2. **Symmetry classes to one command per class.** Only the first safe command is kept, and the scan of the commands stops there, jumping over every command that fails in the same room. A class takes 2 bytes instead of 3^N bits. The sorted keys are grouped in buckets by their first digits, so each key keeps only its last 4 digits (2 bytes instead of 8). Only the cells that start with their smallest digit are generated to find the classes. Commands are packed in just enough bytes (2 up to N = 10, 3 for N = 11). N = 10 takes 1.0 GB of commands + 1.0 GB of keys; N = 11 would take 13.6 GB + 9.1 GB.
3. **To per room.** `H(cell)` is the product of one set per room: the safe levels for that room's (left, own, right) triple. So `H` never needs a row per cell; the one-room table holds it for every N. [rooms.ipynb](rooms.ipynb) then picks the first safe level of each room (`rooms.controller`); any other level of `~leaves` is also safe.

All three give the same share of safe (cell, command) pairs for N = 5: 79.49 %.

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
| `problems/rooms_maximal_safety_optimized.py` | Rooms: symmetry classes, maximal controller per class, lookup for any cell, first safe command per class and its lookup |
| `problems/rooms.py` | Rooms dynamics, one-room table, safety controller |
