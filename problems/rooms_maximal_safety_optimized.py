"""Ring of N rooms: the maximal safety controller, stored once per symmetry class of cells.

Same model as problems/rooms.py. Sits between problems/rooms_naive.py (H stored for every cell) and
problems/rooms.py (one table for one room). A cell is one cell index per room, so there are n^N cells;
a command is one heater level per room, so there are 3^N commands.

1. Abstraction: the one-room table of problems/rooms.py. A command keeps the ring in [LOW, HIGH] when it
   keeps every room in it.
2. Safety domain: every cell, because every (left, own, right) triple has a safe level (rooms.ipynb,
   section 4). Algorithm 1 would stop after its first iteration, so it is not run.
3. Controller: H(cell) = every safe command (Theorem 2), the maximal safety controller.
   Rotating the ring or reversing it maps H(cell) to H(moved cell), with the commands moved the same way:
   every room has the same f, and f is symmetric in T_{i-1} and T_{i+1}. So H is stored only for the
   smallest cell of each class, about n^N / (2N) cells instead of n^N.
   Many classes have exactly the same row of safe commands, so maximal_table stores each distinct row once
   and, per class, only the number of its row (2 bytes instead of 3^N bits).
4. One command per cell (rooms-maximal-safety-optimized-1-command-perCell.ipynb): first_safe_command scans
   the commands in id order and stops at the first safe one; first_safe_table stores it for every class
   (packed: 2 bytes per class up to N = 10, 3 bytes for N = 11), with the keys in buckets (2 bytes per key);
   first_safe_lookup reads it for any cell.

Ids: a cell id is its cell indices in base n, room 1 first (rooms_naive order, without the outside cell 0).
A command id is its level indices in base 3, room 1 first (rooms_naive.U order). Comparing two ids
compares the cells room by room, so the smallest cell of a class is the one with the smallest id.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from math import gcd

import numpy as np

from problems.rooms import LEVELS, n

N = 8                     # number of rooms
N_U = len(LEVELS)         # heater levels per room
CHUNK = 4096              # classes per chunk when building H, to bound memory
CHUNK_CELLS = 1 << 20     # cells per chunk when finding the classes, to bound memory
SUFFIX = 4                # last digits of a key stored per class (2 bytes); the first digits are its bucket
THREADS = max(1, int(os.environ.get("SYMBOLIC_THREADS", os.cpu_count() or 1))-1)   # chunks run at once; 1 = no threads


def to_digits(ids, base):
    """Ids (...) -> (..., N) uint8 digits in base, room 1 first (1 byte per room instead of 8)."""
    digits = np.asarray(ids, dtype=np.int64)[..., None] // base ** np.arange(N - 1, -1, -1) % base
    return digits.astype(np.uint8)


def to_ids(digits, base):
    """(..., N) digits in base, room 1 first -> ids (...)."""
    return np.asarray(digits, dtype=np.int64) @ base ** np.arange(N - 1, -1, -1)


def commands():
    """(3^N, N) heater level of each room in each command, same order as rooms_naive.U."""
    return np.asarray(LEVELS)[to_digits(np.arange(N_U ** N), N_U)]


def symmetries():
    """(2N, N) room orders: row k starts the ring at room k; rows N .. 2N-1 are the same orders reversed."""
    rotations = (np.arange(N)[:, None] + np.arange(N)) % N
    return np.concatenate([rotations, rotations[:, ::-1]])


def canonical(ids):
    """Smallest cell of the class of each cell.

    Args:
        ids: (m,) cell ids.

    Returns:
        rep: (m,) id of the smallest cell among the 2N rotations and reversals of the cell.
        order: (m,) row p of symmetries() that gives it: rep has the digits cell_digits[p].

    Each order is computed from the previous one on the id itself (one room moves from one end to the
    other), so the digits are needed only once, for the reversal.
    """
    ids = np.asarray(ids, dtype=np.int64)
    top = n ** (N - 1)                                     # weight of room 1's digit
    rep = np.full(len(ids), np.iinfo(np.int64).max)
    order = np.zeros(len(ids), dtype=np.int64)

    def keep(moved, row):
        """Keep moved where it is smaller than the smallest id so far."""
        smaller = moved < rep
        rep[smaller] = moved[smaller]
        order[smaller] = row

    moved = ids
    for k in range(N):                                     # rows 0 .. N-1 of symmetries()
        keep(moved, k)
        moved = moved % top * n + moved // top             # next rotation: room 1 moves to the end
    moved = to_ids(to_digits(ids, n)[:, ::-1], n)          # the cell reversed: the only digits -> id step
    for k in range(N):                                     # rows N .. 2N-1 of symmetries()
        keep(moved, N + k)
        moved = moved % n * top + moved // n               # next reversed order: the last room moves to the front
    return rep, order


def candidate_chunks():
    """(first digit, start) of every chunk of candidates, in increasing id order.

    A stored cell starts with its smallest digit, so the only candidates are the cells whose other digits
    are >= their first digit: sum over d of (n - d)^(N-1) cells instead of n^N.
    """
    return [(first, start) for first in range(n) for start in range(0, (n - first) ** (N - 1), CHUNK_CELLS)]


def stored_cells(first, start):
    """Stored cells among candidates number start .. start + CHUNK_CELLS - 1 with this first digit, sorted."""
    base = n - first                                       # rooms 2..N take the digits first .. n-1
    j = np.arange(start, min(start + CHUNK_CELLS, base ** (N - 1)))
    rest = j[:, None] // base ** np.arange(N - 2, -1, -1) % base + first   # (m, N-1), increasing with j
    ids = first * n ** (N - 1) + rest @ n ** np.arange(N - 2, -1, -1)
    return ids[canonical(ids)[0] == ids]


def classes():
    """(K,) sorted ids of the smallest cell of every class: the cells H is stored for."""
    # the chunks are independent; map returns them in order, so the result stays sorted
    with ThreadPoolExecutor(THREADS) as pool:
        return np.concatenate(list(pool.map(lambda task: stored_cells(*task), candidate_chunks())))


def class_count():
    """Number of classes: bracelets of N digits in base n (Burnside's lemma)."""
    phi = lambda d: sum(1 for k in range(1, d + 1) if gcd(k, d) == 1)
    necklaces = sum(phi(d) * n ** (N // d) for d in range(1, N + 1) if N % d == 0) // N   # rotations only
    palindromes = n ** ((N + 1) // 2) if N % 2 else (n + 1) * n ** (N // 2) // 2           # fixed by reversals
    return (necklaces + palindromes) // 2


def maximal_controller(leaves, ids):
    """H(cell) for the given cells: every command that keeps every room in [LOW, HIGH] (Theorem 2).

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table(); leaves[level, left, own, right].
        ids: (K,) cell ids, usually classes().

    Returns:
        (K, ceil(3^N / 8)) uint8: row k holds the 3^N bits of H(ids[k]), 8 per byte. Bit c is set when
        command c is safe in the cell.
    """
    safe = ~leaves
    H = np.empty((len(ids), (N_U ** N + 7) // 8), dtype=np.uint8)

    def fill(start):
        """Rows start .. start + CHUNK - 1 of H."""
        cells = to_digits(ids[start:start + CHUNK], n)    # (m, N) cell index of each room
        ok = np.ones((len(cells), 1), dtype=bool)         # (m, 1): no room combined yet
        for i in range(N):
            left, own, right = cells[:, i - 1], cells[:, i], cells[:, (i + 1) % N]   # room N is next to room 1
            room = safe[:, left, own, right].T            # (m, 3): room i safe at each level, 3 lookups per cell
            # every command of rooms 1..i-1 followed by each level of room i: (m, 3^i) -> (m, 3^(i+1));
            # room 1 stays the most significant digit, so the commands keep the rooms_naive.U order
            ok = (ok[:, :, None] & room[:, None, :]).reshape(len(cells), -1)
        H[start:start + CHUNK] = np.packbits(ok, axis=1)

    # the chunks are independent and each writes its own rows of H
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(fill, range(0, len(ids), CHUNK)))   # list() re-raises a chunk's error
    return H


def room_patterns(leaves):
    """Safe set of one room for every (left, own, right) triple, as a small number.

    Returns:
        pattern: (n, n, n) uint8, pattern[left, own, right] in 0 .. P-1; the same number means the same safe levels.
        P: number of different safe sets of a room.
    """
    code = (~leaves * 2 ** np.arange(N_U)[:, None, None, None]).sum(axis=0)   # bit k set = level k is safe
    values, pattern = np.unique(code, return_inverse=True)
    return pattern.reshape(code.shape).astype(np.uint8), len(values)


def safe_set_words(pattern, P, ids):
    """The safe sets of the N rooms of each cell, as one number. Cells with the same number have the same H.

    Args:
        pattern, P: from room_patterns.
        ids: (m,) cell ids.

    Returns:
        (m,) int64 in 0 .. P^N - 1.
    """
    cells = to_digits(ids, n)                                  # (m, N) cell index of each room
    left, right = np.roll(cells, 1, axis=1), np.roll(cells, -1, axis=1)   # room N is next to room 1
    return to_ids(pattern[left, cells, right], P)


def maximal_table(leaves):
    """Maximal safety controller: each distinct row of safe commands stored once, and its number per class.

    Many classes have exactly the same safe commands, so a class keeps only the number of its row (2 bytes)
    instead of the row itself (3^N bits). Two classes have the same row when their rooms have the same safe
    sets (safe_set_words). The keys are stored in buckets as in first_safe_table. One pass over the
    candidate chunks, on the threads.

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table().

    Returns:
        starts: (n^(N-S) + 1,) int64; the classes of bucket b are at positions starts[b] .. starts[b+1] - 1.
        suffix: (K,) uint16, last S = min(SUFFIX, N) digits of each stored cell.
        index: (K,) uint16, number of the row of each class.
        rows: (R, ceil(3^N / 8)) uint8, the R distinct rows of H: bit c is set when command c is safe.
    """
    S = min(SUFFIX, N)
    K = class_count()                                          # known in advance: no array is ever copied
    pattern, P = room_patterns(leaves)
    starts = np.zeros(n ** (N - S) + 1, dtype=np.int64)
    suffix = np.empty(K, dtype=np.uint16)
    index = np.empty(K, dtype=np.uint16)
    number_of = np.full(P ** N, -1, dtype=np.int64)            # safe-set word -> row number, -1 = not met yet
    row_cells = []                                             # one stored cell per distinct row

    def chunk(task):
        """Stored cells of one candidate chunk and their safe-set words."""
        reps = stored_cells(*task)
        return reps, safe_set_words(pattern, P, reps)

    pos = 0
    with ThreadPoolExecutor(THREADS) as pool:
        for reps, words in pool.map(chunk, candidate_chunks()):   # in increasing id order
            unseen = number_of[words] < 0
            if unseen.any():                                   # new rows: give them the next numbers
                new, first = np.unique(words[unseen], return_index=True)
                number_of[new] = len(row_cells) + np.arange(len(new))
                row_cells.extend(reps[unseen][first].tolist())
                if len(row_cells) > 2 ** 16:
                    raise ValueError("more than 65536 distinct rows: a row number no longer fits in 2 bytes")
            bucket, count = np.unique(reps // n ** S, return_counts=True)
            starts[bucket + 1] += count                        # classes per bucket, summed below
            suffix[pos:pos + len(reps)] = reps % n ** S
            index[pos:pos + len(reps)] = number_of[words]
            pos += len(reps)
    np.cumsum(starts, out=starts)                              # starts[b] = classes in the buckets before b
    rows = maximal_controller(leaves, np.array(row_cells, dtype=np.int64))
    return starts, suffix, index, rows


def class_positions(starts, suffix, ids):
    """Position of the class of each cell in a table with the keys in buckets.

    Args:
        starts, suffix: from maximal_table or first_safe_table.
        ids: (m,) cell ids.

    Returns:
        pos: (m,) position of the class in suffix and in the arrays stored beside it.
        order: (m,) row p of symmetries(): the stored cell has the digits cell_digits[p].
    """
    S = min(SUFFIX, N)
    rep, order = canonical(ids)
    # the bucket gives the range of positions, then a binary search of the last S digits inside it
    pos = [starts[b] + np.searchsorted(suffix[starts[b]:starts[b + 1]], low)
           for b, low in zip(rep // n ** S, rep % n ** S)]
    return np.array(pos, dtype=np.int64), order


def safe_commands(table, ids):
    """H(cell) for any cells: the row of their class, with the commands moved back to the cell's room order.

    Args:
        table: (starts, suffix, index, rows) from maximal_table.
        ids: (m,) cell ids, a few at a time: the result holds 3^N values per cell.

    Returns:
        (m, 3^N) bool, True when the command is safe in the cell.
    """
    starts, suffix, index, rows = table
    pos, order = class_positions(starts, suffix, ids)
    safe = np.unpackbits(rows[index[pos]], axis=1, count=N_U ** N).astype(bool)
    # the stored cell is the cell with its rooms reordered by p, so command d is safe in the cell
    # when d reordered by p is safe in the stored cell
    levels = to_digits(np.arange(N_U ** N), N_U)
    moved = np.stack([to_ids(levels[:, p], N_U) for p in symmetries()[order]])   # (m, C) id of each reordered command
    return np.take_along_axis(safe, moved, axis=1)


def classes_per_row(index, n_rows):
    """(n_rows,) number of classes that use each row, counted by chunks: no big temporary array."""
    return sum(np.bincount(index[start:start + CHUNK_CELLS], minlength=n_rows)
               for start in range(0, len(index), CHUNK_CELLS))


def first_safe_command(leaves, ids):
    """First safe command (lowest id) of each cell: scan the commands in id order, stop at the first safe one.

    When a command fails because room i can leave [LOW, HIGH], every next command with the same levels for
    rooms 1..i fails in room i too, so the scan jumps over all of them at once.

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table().
        ids: (m,) cell ids.

    Returns:
        (m,) command ids; 3^N (one past the last command) where no command is safe.
    """
    safe = ~leaves
    cells = to_digits(ids, n)                                  # (m, N) cell index of each room
    left, right = np.roll(cells, 1, axis=1), np.roll(cells, -1, axis=1)   # room N is next to room 1
    step = N_U ** np.arange(N - 1, -1, -1)                     # id step of one level up in each room
    command = np.zeros(len(cells), dtype=np.int64)             # every cell starts at command 0
    todo = np.arange(len(cells))                               # cells still scanning
    while todo.size:
        levels = to_digits(command[todo], N_U)                 # (k, N) level of each room in the command
        ok = safe[levels, left[todo], cells[todo], right[todo]]   # (k, N) room stays in [LOW, HIGH]
        found = ok.all(axis=1)                                 # every room safe: first safe command found
        todo, ok = todo[~found], ok[~found]
        first_bad = np.argmin(ok, axis=1)                      # first room that can leave
        jump = step[first_bad]
        command[todo] = (command[todo] // jump + 1) * jump     # next command with a higher level in that room
        todo = todo[command[todo] < N_U ** N]                  # past the last command: none is safe
    return command


def command_bytes():
    """Bytes per stored command: just enough for the ids 0 .. 3^N (3^N = no safe command). 2 for N <= 10, 3 for N = 11."""
    return ((N_U ** N).bit_length() + 7) // 8


def pack_commands(c):
    """Command ids (m,) -> (m, command_bytes()) uint8: the low bytes of each id, little-endian."""
    return np.asarray(c, dtype="<u4").view(np.uint8).reshape(-1, 4)[:, :command_bytes()]


def unpack_commands(packed):
    """(m, command_bytes()) uint8 -> (m,) int64 command ids."""
    full = np.zeros((len(packed), 4), dtype=np.uint8)          # high bytes are 0
    full[:, :packed.shape[1]] = packed
    return full.view("<u4").ravel().astype(np.int64)


def classes_without_safe_command(commands):
    """Number of stored commands equal to 3^N (no safe command), read by chunks: no big temporary array."""
    return sum(int(np.count_nonzero(unpack_commands(commands[start:start + CHUNK_CELLS]) >= N_U ** N))
               for start in range(0, len(commands), CHUNK_CELLS))


def first_safe_table(leaves):
    """First safe command of every class, with the keys (stored cells) stored in buckets.

    The keys come out sorted, so they are grouped by their first N - S digits (the bucket) and only their
    last S = min(SUFFIX, N) digits are kept: 2 bytes per class instead of 8. The classes are found and
    their commands computed in one pass over the candidate chunks, on the threads.

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table().

    Returns:
        starts: (n^(N-S) + 1,) int64; the classes of bucket b are at positions starts[b] .. starts[b+1] - 1.
        suffix: (K,) uint16, last S digits of each stored cell.
        commands: (K, command_bytes()) uint8, first safe command of each stored cell packed by pack_commands
            (3^N where none is safe): 2 bytes per class up to N = 10, 3 bytes for N = 11.
    """
    S = min(SUFFIX, N)
    K = class_count()                                          # known in advance: no array is ever copied
    starts = np.zeros(n ** (N - S) + 1, dtype=np.int64)
    suffix = np.empty(K, dtype=np.uint16)
    commands = np.empty((K, command_bytes()), dtype=np.uint8)

    def chunk(task):
        """Stored cells of one candidate chunk and their first safe commands."""
        reps = stored_cells(*task)
        return reps, first_safe_command(leaves, reps)

    pos = 0
    with ThreadPoolExecutor(THREADS) as pool:
        for reps, first in pool.map(chunk, candidate_chunks()):   # in increasing id order
            bucket, count = np.unique(reps // n ** S, return_counts=True)
            starts[bucket + 1] += count                        # classes per bucket, summed below
            suffix[pos:pos + len(reps)] = reps % n ** S
            commands[pos:pos + len(reps)] = pack_commands(first)
            pos += len(reps)
    np.cumsum(starts, out=starts)                              # starts[b] = classes in the buckets before b
    return starts, suffix, commands


def first_safe_lookup(table, ids):
    """First safe command of any cells, read from their class and moved back to the cell's room order.

    Args:
        table: (starts, suffix, commands) from first_safe_table.
        ids: (m,) cell ids.

    Returns:
        (m,) command ids, 3^N where none is safe.
    """
    starts, suffix, commands = table
    pos, order = class_positions(starts, suffix, ids)
    c = unpack_commands(commands[pos])
    levels = to_digits(c, N_U)                                 # (m, N) levels in the stored cell's room order
    # room j of the stored cell is room p[j] of the cell, so room p[j] gets the level of room j
    moved = np.empty_like(levels)
    np.put_along_axis(moved, symmetries()[order], levels, axis=1)
    return np.where(c < N_U ** N, to_ids(moved, N_U), N_U ** N)
