# Symbolic control

- [Report (PDF)](docs/N-rooms-report.pdf) — *Symbolic Control of a Ring of N Rooms: One Maximal Safety Controller, Three Implementations* (8 pages)
- [Presentation (HTML)](docs/Symbolic%20Control%20Robot%20and%20N%20Rooms%20Presentation.html) — *Symbolic Control Robot and N Rooms*

Symbolic controllers for two problems of Girard, Meyer & Saoud (2024): a robot that must reach a goal, and a ring of N rooms that must stay between 17 and 22 °C.

## Setup

```
conda create -n symbolic-control python=3.12
conda activate symbolic-control
pip install -r requirements.txt
```

### Optional: NVIDIA GPU

If you have an NVIDIA GPU, install CuPy so the robot runs on the GPU:

```
pip install cupy-cuda12x
```

Without it, everything runs on NumPy.

## Run

```
jupyter notebook
```

Open a notebook and run all its cells. Every notebook has the same four parts: abstraction, controller, simulation, summary.

| Notebook | Problem | Result |
|---|---|---|
| [robot.ipynb](robot.ipynb) | Robot: reach R1 or R2, then R3, never touch R4 | controller in 0.4 s on the GPU |
| [rooms-naive.ipynb](rooms-naive.ipynb) | Rooms, naive version | N = 5 in 21.5 s, 4.4 GB |
| [rooms-maximal-safety-optimized.ipynb](rooms-maximal-safety-optimized.ipynb) | Rooms, optimized version | N = 11 in 124 s, 19.9 GB |
| [rooms.ipynb](rooms.ipynb) | Rooms, on-demand version | N = 268 435 456, controller in under 1 ms |

The three rooms versions are explained in [VERSIONS.md](VERSIONS.md).

The last two notebooks need a lot of memory (about 20 GB and 11 GB). To try them on a smaller machine, lower `N` at the top of `problems/rooms_maximal_safety_optimized.py` or `problems/rooms.py`.

## Layout

| Path | Content |
|---|---|
| `core/` | Generic code: grid, abstraction, safety and reachability synthesis, simulation |
| `problems/robot.py` | The robot and its task |
| `problems/rooms_naive.py` | Rooms on the generic code |
| `problems/rooms_maximal_safety_optimized.py` | Rooms, optimized version |
| `problems/rooms.py` | Rooms model and on-demand version |
| `backend.py` | NumPy or CuPy |
| `measure.py` | Time and memory of a call |
