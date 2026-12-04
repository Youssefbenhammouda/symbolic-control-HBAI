# Rooms: the three versions

**Problem.** A ring of N rooms. Each room has a heater at level 0, 0.3 or 0.6. Keep every room between 17 and 22 °C forever. With 10 cells per room there are 10^N states and 3^N commands.

**Output.** All three versions return the same two things:

- the winning domain: here, every state;
- the maximal safety controller: all the safe commands of every state, not one chosen command.

They differ in what they store.

| | Naive | Optimized | On demand |
|---|---|---|---|
| Notebook | [rooms-naive](rooms-naive.ipynb) | [rooms-maximal-safety-optimized](rooms-maximal-safety-optimized.ipynb) | [rooms](rooms.ipynb) |
| Code | `problems/rooms_naive.py`, `core/` | `problems/rooms_maximal_safety_optimized.py` | `problems/rooms.py` |
| Stores | the safe commands of every state | one row per class of states, each distinct row once | the safe levels of one room |
| Largest N | 5 | 11 | 268 435 456 |
| Synthesis time | 21.5 s | 124 s | under 1 ms |
| Synthesis memory | 4.4 GB | 19.9 GB | under 1 MB |
| Controller size | 24 MB | 18.4 GB | 1 000 bytes |
| One query | one read | find the class, then one read | N small reads |
| Best at | speed at run time | balance of memory and speed | memory at run time |

## 1. Naive

- **Idea.** Give the ring to the generic code of the robot, unchanged.
- **Abstraction.** `core.reach.abstraction`: the successor box of every (command, state) pair.
- **Controller.** `core.synth.safety`: Algorithm 1 gives `win`, then `allowed[command, state]` holds every safe command (Theorem 2).
- **Limit.** The arrays have 3^N x 10^N entries: 30 times more for each room. N = 6 does not fit in memory.

## The fact the next two versions use

- The next temperature of a room depends only on that room, its two neighbours and its own heater.
- So a command is safe exactly when, in every room, its level is safe for the (left, own, right) cells of that room.
- One table for one room is enough, for every N: `rooms.one_room_table`, 3 x 10^3 entries.
- Level 0.3 is safe for every room, so every state is winning: `rooms.winning_domain`.

## 2. Optimized

- **Idea.** Still a lookup table from a state to all its safe commands, made small.
- **Symmetry.** Turning the ring or reading it backwards moves the safe commands the same way. So one state per class is stored: the one with the smallest id. There are about 10^N / 2N classes.
- **Finding the classes.** Sawada's bracelet algorithm, compiled with Numba: `class_keys`.
- **Storage.**
  - a row is one bit per command;
  - the keys are sorted and grouped in buckets: 2 bytes per key instead of 8;
  - many classes have the same row: each distinct row is stored once, and a class keeps a 2-byte row number.
- **Result, N = 11.** 4 545 954 550 classes, 6 276 distinct rows, 18.4 GB instead of 2 214 TB.
- **Query.** `safe_commands`: class of the state, bucket, binary search, row, commands moved back.
- **Limit.** 4 bytes per class, and 9 times more classes for each room. N = 12 would need about 167 GB.

## 3. On demand

- **Idea.** Store nothing per state. Compute the safe commands when a state arrives.
- **Controller.** `rooms.controller`: `h[left, own, right]`, the safe levels of one room. 1 000 bytes, for every N.
- **Query.** `rooms.commands(h, cells)`: N reads give the safe levels of every room. Any choice of one safe level per room is a safe command.
- **Result.** The synthesis does not depend on N. Simulated with 268 435 456 rooms: 400 steps in 66 min, 11.0 GB.
- **Limit.** Only the simulation grows: about 41 bytes per room, and 37 ns per room and per step.

## Check

At N = 5 the three versions give exactly the same safe commands: 79.49 % of the (state, command) pairs are safe.
