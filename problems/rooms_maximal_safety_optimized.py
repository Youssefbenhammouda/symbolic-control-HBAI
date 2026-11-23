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
import numba
from numba import njit, prange

from problems.rooms import LEVELS, n

N = 8                     # number of rooms
N_U = len(LEVELS)         # heater levels per room
CHUNK = 4096              # classes per chunk when building H, to bound memory
CHUNK_CELLS = 1 << 20     # classes per chunk when counting over a table, to bound memory
SUFFIX = 4                # last digits of a key stored per class (2 bytes); the first digits are its bucket
THREADS = max(1, int(os.environ.get("SYMBOLIC_THREADS", os.cpu_count() or 1))-1)   # chunks run at once; 1 = no threads
SPLIT = 5                 # digits of the prefixes handed to the threads
WAVE_PER_THREAD = 8       # prefixes run at once per thread; their buffers are the only temporary memory
CHUNK_KEYS = 1 << 18      # keys per chunk when computing their values, to bound memory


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


def classes():
    """(K,) sorted ids of the smallest cell of every class: the cells H is stored for.

    Rebuilt from the keys of class_keys(): id = bucket * n^S + suffix. Meant for small N (tests, the
    maximal controller); at N = 11 the 4.5e9 ids would take 36 GB, so use the keys there.
    """
    starts, suffix = class_keys()
    ids = np.empty(len(suffix), dtype=np.int64)
    for lo in range(0, len(suffix), CHUNK_KEYS):          # by chunks: no big temporary array
        hi = min(lo + CHUNK_KEYS, len(suffix))
        ids[lo:hi] = key_ids(starts, suffix, lo, hi)
    return ids


def class_count():
    """Number of classes: bracelets of N digits in base n (Burnside's lemma)."""
    phi = lambda d: sum(1 for k in range(1, d + 1) if gcd(k, d) == 1)
    necklaces = sum(phi(d) * n ** (N // d) for d in range(1, N + 1) if N % d == 0) // N   # rotations only
    palindromes = n ** ((N + 1) // 2) if N % 2 else (n + 1) * n ** (N // 2) // 2           # fixed by reversals
    return (necklaces + palindromes) // 2


@njit
def check_rev(a, t, i):
    """Compare a[i+1 .. t] with its reversal: 0 = smaller, 1 = equal, -1 = larger."""
    for j in range(i + 1, (t + 1) // 2 + 1):
        if a[j] < a[t - j + 1]:
            return 0
        if a[j] > a[t - j + 1]:
            return -1
    return 1


@njit
def gen(a, t, p, r, u, v, RS, n, k, stop, st_a, st_par, st_n, count, fill, base, suffix, bucket_count, S):
    """Sawada's GenBracelets. a[1 .. t-1] is the prefix; p, r, u, v, RS are the algorithm's state.

    stop: when t == stop, the state is saved in st_a / st_par instead of going on (used to split the work).
    count[0]: classes found. fill: also write their last S digits in suffix[base + ...] and count their bucket.
    """
    if t == stop:
        i = st_n[0]
        st_a[i, :] = a
        st_par[i, 0], st_par[i, 1], st_par[i, 2], st_par[i, 3], st_par[i, 4] = p, r, u, v, RS
        st_n[0] = i + 1
        return
    if t - 1 > (n - r) // 2 + r:
        if a[t - 1] > a[n - t + 2 + r]:
            RS = False
        elif a[t - 1] < a[n - t + 2 + r]:
            RS = True
    if t > n:
        if (not RS) and n % p == 0:                 # a bracelet: one class
            if fill:
                low = 0
                for i in range(n - S + 1, n + 1):   # last S digits
                    low = low * k + a[i]
                bucket = 0
                for i in range(1, n - S + 1):       # first n - S digits
                    bucket = bucket * k + a[i]
                suffix[base + count[0]] = low
                bucket_count[bucket + 1] += 1
            count[0] += 1
        return
    a[t] = a[t - p]
    if a[t] == a[1]:
        v += 1
    else:
        v = 0
    if u == t - 1 and a[t - 1] == a[1]:
        u += 1
    if t == n and u != n and a[n] == a[1]:
        pass
    elif u == v:
        rev = check_rev(a, t, u)
        if rev == 0:
            gen(a, t + 1, p, r, u, v, RS, n, k, stop, st_a, st_par, st_n, count, fill, base, suffix, bucket_count, S)
        elif rev == 1:
            gen(a, t + 1, p, t, u, v, False, n, k, stop, st_a, st_par, st_n, count, fill, base, suffix, bucket_count, S)
    else:
        gen(a, t + 1, p, r, u, v, RS, n, k, stop, st_a, st_par, st_n, count, fill, base, suffix, bucket_count, S)
    if u == t:
        u -= 1
    for j in range(a[t - p] + 1, k):
        a[t] = j
        if t == 1:
            gen(a, t + 1, t, r, 1, 1, RS, n, k, stop, st_a, st_par, st_n, count, fill, base, suffix, bucket_count, S)
        else:
            gen(a, t + 1, t, r, u, 0, RS, n, k, stop, st_a, st_par, st_n, count, fill, base, suffix, bucket_count, S)


@njit
def prefixes(n, k, split):
    """States of the algorithm after the first `split` digits, in increasing order of prefix."""
    st_a = np.zeros((k ** split + 1, n + 2), dtype=np.int64)
    st_par = np.zeros((k ** split + 1, 5), dtype=np.int64)
    st_n = np.zeros(1, dtype=np.int64)
    a = np.zeros(n + 2, dtype=np.int64)
    nothing = np.zeros(1, dtype=np.int64)
    gen(a, 1, 1, 1, 0, 0, False, n, k, split + 1, st_a, st_par, st_n, nothing, False, 0,
        np.zeros(1, dtype=np.uint16), nothing, 0)
    return st_a[:st_n[0]], st_par[:st_n[0]]


@njit(parallel=True)
def run_wave(n, k, split, st_a, st_par, first, last, cap, buf, counts, starts, S):
    """Finish prefixes first .. last-1 on the threads, each into its own slot of buf (slot j = prefix first+j).

    counts[j]: classes found under that prefix. Their last S digits are in buf[j*cap : j*cap + counts[j]].
    The class count of each bucket goes straight into starts (shifted by one): a bucket never spans two
    prefixes (split <= n - S), so the threads never write the same entry.
    """
    for j in prange(last - first):
        i = first + np.int64(j)
        a = st_a[i].copy()
        count = np.zeros(1, dtype=np.int64)
        unused_a = np.zeros((1, n + 2), dtype=np.int64)
        unused_par = np.zeros((1, 5), dtype=np.int64)
        unused_n = np.zeros(1, dtype=np.int64)
        gen(a, split + 1, st_par[i, 0], st_par[i, 1], st_par[i, 2], st_par[i, 3], st_par[i, 4] != 0, n, k, -1,
            unused_a, unused_par, unused_n, count, True, np.int64(j) * cap, buf, starts, S)
        counts[j] = count[0]


@njit(parallel=True)
def copy_wave(buf, counts, cap, pos, suffix):
    """Copy the slots of one wave into suffix, in prefix order, from position pos. Returns the next position."""
    m = len(counts)
    offsets = np.empty(m, dtype=np.int64)
    end = pos
    for j in range(m):
        offsets[j] = end
        end += counts[j]
    for j in prange(m):
        j = np.int64(j)
        suffix[offsets[j]:offsets[j] + counts[j]] = buf[j * cap:j * cap + counts[j]]
    return end


def class_keys():
    """Keys of every class, in buckets, found in one pass (Sawada's bracelet algorithm).

    The prefixes are finished by waves on the threads. Each prefix writes into its own slot of a small
    buffer; after the wave the slots are copied into the final array in prefix order, so the keys come out
    sorted without a counting pass. A prefix holds at most n^(N-split) classes, which sizes a slot.

    Returns:
        starts: (n^(N-S) + 1,) int64; the classes of bucket b are at positions starts[b] .. starts[b+1] - 1.
        suffix: (K,) uint16, last S = min(SUFFIX, N) digits of each class's smallest cell.
        Same as the first two results of first_safe_table.
    """
    S = min(SUFFIX, N)
    split = min(SPLIT, N - S)                              # a bucket never spans two prefixes
    K = class_count()                                      # known in advance: the final array is never copied
    numba.set_num_threads(min(THREADS, numba.get_num_threads()))
    st_a, st_par = prefixes(N, n, split)
    cap = n ** (N - split)                                 # classes under one prefix <= its cells
    wave = WAVE_PER_THREAD * numba.get_num_threads()
    buf = np.empty(min(wave, len(st_a)) * cap, dtype=np.uint16)
    counts = np.empty(min(wave, len(st_a)), dtype=np.int64)
    starts = np.zeros(n ** (N - S) + 1, dtype=np.int64)
    suffix = np.empty(K, dtype=np.uint16)
    pos = 0
    chunk = numba.get_parallel_chunksize()
    numba.set_parallel_chunksize(1)                        # prefixes differ a lot in size: hand them out one by one
    try:
        for first in range(0, len(st_a), wave):
            last = min(first + wave, len(st_a))
            run_wave(N, n, split, st_a, st_par, first, last, cap, buf, counts[:last - first], starts, S)
            pos = copy_wave(buf, counts[:last - first], cap, pos, suffix)
    finally:
        numba.set_parallel_chunksize(chunk)
    if pos != K:
        raise RuntimeError(f"found {pos} classes, expected {K}")
    np.cumsum(starts, out=starts)                          # starts[b] = classes in the buckets before b
    return starts, suffix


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


@njit(parallel=True)
def bucket_words(starts, suffix, pattern, P, N, n, S, b0, b1):
    """Safe-set word of every class of the buckets b0 .. b1-1, on the threads.

    The word of a class is the safe sets of its N rooms read as one number in base P: classes with the same
    word have the same H. The cell of a class is the digits of its bucket followed by its last S digits.
    Each bucket writes its own part of the result.

    Args:
        starts, suffix: keys from class_keys().
        pattern, P: from room_patterns.

    Returns:
        (starts[b1] - starts[b0],) uint32 in 0 .. P^N - 1, in the order of the classes.
    """
    words = np.empty(starts[b1] - starts[b0], dtype=np.uint32)
    for j in prange(b1 - b0):
        b = b0 + np.int64(j)
        cells = np.empty(N, dtype=np.int64)                    # cell index of each room
        rest = b
        for i in range(N - S - 1, -1, -1):                     # first N - S digits: the bucket
            cells[i] = rest % n
            rest //= n
        for pos in range(starts[b], starts[b + 1]):
            rest = np.int64(suffix[pos])
            for i in range(N - 1, N - S - 1, -1):              # last S digits
                cells[i] = rest % n
                rest //= n
            word = 0
            for i in range(N):                                 # room N is next to room 1
                word = word * P + pattern[cells[i - 1], cells[i], cells[(i + 1) % N]]
            words[pos - starts[b0]] = word
    return words


@njit
def number_rows(words, number_of, first, n_rows, pos, index):
    """Row number of the classes at positions pos .. pos + len(words) - 1, written in index.

    A word met for the first time gets the next row number, so the rows are numbered in order of appearance.

    Args:
        words: from bucket_words.
        number_of: (P^N,) row number of each word, -1 = not met yet. Updated.
        first: (P^N,) first[row] = position of the first class of the row. Updated.
        n_rows: number of rows so far.

    Returns:
        The number of rows after these classes.
    """
    for j in range(len(words)):
        row = number_of[words[j]]
        if row < 0:
            row = n_rows
            number_of[words[j]] = row
            first[row] = pos + j
            n_rows += 1
        index[pos + j] = row
    return n_rows


def maximal_table(leaves):
    """Maximal safety controller: each distinct row of safe commands stored once, and its number per class.

    Many classes have exactly the same safe commands, so a class keeps only the number of its row (2 bytes)
    instead of the row itself (3^N bits). Two classes have the same row when their rooms have the same safe
    sets (bucket_words). The keys come from class_keys() (one pass of Sawada's bracelet algorithm), stored
    in buckets as in first_safe_table. The classes are then taken by chunks of buckets, in compiled code:
    bucket_words computes their safe-set words on the threads and number_rows gives them their row numbers.

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table().

    Returns:
        starts: (n^(N-S) + 1,) int64; the classes of bucket b are at positions starts[b] .. starts[b+1] - 1.
        suffix: (K,) uint16, last S = min(SUFFIX, N) digits of each stored cell.
        index: (K,) uint16, number of the row of each class.
        rows: (R, ceil(3^N / 8)) uint8, the R distinct rows of H: bit c is set when command c is safe.
    """
    S = min(SUFFIX, N)
    starts, suffix = class_keys()
    K = len(suffix)
    pattern, P = room_patterns(leaves)
    index = np.empty(K, dtype=np.uint16)
    number_of = np.full(P ** N, -1, dtype=np.int64)            # safe-set word -> row number, -1 = not met yet
    first = np.empty(P ** N, dtype=np.int64)                   # row number -> position of its first class
    n_rows = 0
    # first bucket of each chunk of about CHUNK_CELLS classes, then the end of the last chunk
    cuts = np.append(np.searchsorted(starts, np.arange(0, K, CHUNK_CELLS)), len(starts) - 1)
    for b0, b1 in zip(cuts[:-1], cuts[1:]):                    # in increasing id order
        words = bucket_words(starts, suffix, pattern, P, N, n, S, b0, b1)
        n_rows = number_rows(words, number_of, first, n_rows, starts[b0], index)
        if n_rows > 2 ** 16:
            raise ValueError("more than 65536 distinct rows: a row number no longer fits in 2 bytes")
    # one stored cell per distinct row: the first class that has it
    row_cells = np.concatenate([key_ids(starts, suffix, p, p + 1) for p in first[:n_rows]])
    rows = maximal_controller(leaves, row_cells)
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


def key_ids(starts, suffix, lo, hi):
    """Ids of the classes at positions lo .. hi-1 of the keys (starts, suffix)."""
    S = min(SUFFIX, N)
    # bucket b holds positions starts[b] .. starts[b+1]-1; side="right" also skips the empty buckets
    bucket = np.searchsorted(starts, np.arange(lo, hi), side="right") - 1
    return bucket * n ** S + suffix[lo:hi]


def first_safe_table(leaves):
    """First safe command of every class, with the keys (stored cells) stored in buckets.

    The keys come from class_keys() (one pass of Sawada's algorithm): they are sorted, grouped by their first
    N - S digits (the bucket), and only their last S = min(SUFFIX, N) digits are kept: 2 bytes per class
    instead of 8. The command of each class is then computed by chunks of keys, on the threads.

    Args:
        leaves: (3, n, n, n) from rooms.one_room_table().

    Returns:
        starts: (n^(N-S) + 1,) int64; the classes of bucket b are at positions starts[b] .. starts[b+1] - 1.
        suffix: (K,) uint16, last S digits of each stored cell.
        commands: (K, command_bytes()) uint8, first safe command of each stored cell packed by pack_commands
            (3^N where none is safe): 2 bytes per class up to N = 10, 3 bytes for N = 11.
    """
    starts, suffix = class_keys()
    commands = np.empty((len(suffix), command_bytes()), dtype=np.uint8)

    def chunk(lo):
        """Commands of the classes at positions lo .. lo + CHUNK_KEYS - 1."""
        hi = min(lo + CHUNK_KEYS, len(suffix))
        commands[lo:hi] = pack_commands(first_safe_command(leaves, key_ids(starts, suffix, lo, hi)))

    # the chunks are independent and each writes its own rows of commands
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(chunk, range(0, len(suffix), CHUNK_KEYS)))   # list() re-raises a chunk's error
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
