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

Each notebook builds the abstraction, synthesizes the controller and simulates one run.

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
