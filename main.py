import os

# Translation tables for the two grid representations used below.
# Packed form: walls and line breaks become '0', open cells become '1',
# so the whole maze can be read as one binary integer.
_PACKED = bytes.maketrans(b"#\n.SE", b"00111")
# Byte form: 0 = wall / visited, 1 = open, 2 = start, 3 = exit.
_GRID = bytes.maketrans(b"#\n.SE", bytes([0, 0, 1, 2, 3]))


def _packed_search(chunk, width, start, exit_, cells, density):
    """Level-by-level search on a maze packed into a single integer.

    Returns the distance, -1 when the exit is unreachable, or None when
    this search is abandoned in favour of the cell-by-cell search.
    """
    pad = b"0" * width
    packed = pad + chunk.translate(_PACKED) + b"0" + pad
    total = len(packed)
    # The first character is the most significant bit, so a cell at
    # chunk offset i sits at bit position total - 1 - (width + i).
    start_bit = 1 << (total - 1 - width - start)
    exit_bit = 1 << (total - 1 - width - exit_)
    available = int(packed, 2) ^ start_bit
    frontier = start_bit
    cap = int(2400 * (1 - density)) + 200
    level = 0
    while True:
        level += 1
        if level > cap:
            return None
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << width)
            | (frontier >> width)
        ) & available
        if frontier & exit_bit:
            return level
        if not frontier:
            return -1
        if level == 160 and cells > 20000 and frontier.bit_count() < 14:
            # A very thin frontier this deep means a long corridor,
            # where shifting a huge integer per step is wasteful.
            return None
        available ^= frontier


def _plain_search(grid, width, start):
    """Breadth-first search with a None sentinel between levels."""
    grid[start] = 0
    queue = [start, None]
    append = queue.append
    level = 0
    for cell in queue:
        if cell is None:
            if queue[-1] is None:
                return -1
            level += 1
            append(None)
            continue
        neighbour = cell - 1
        value = grid[neighbour]
        if value == 1:
            grid[neighbour] = 0
            append(neighbour)
        elif value == 3:
            return level + 1
        neighbour = cell + 1
        value = grid[neighbour]
        if value == 1:
            grid[neighbour] = 0
            append(neighbour)
        elif value == 3:
            return level + 1
        neighbour = cell - width
        value = grid[neighbour]
        if value == 1:
            grid[neighbour] = 0
            append(neighbour)
        elif value == 3:
            return level + 1
        neighbour = cell + width
        value = grid[neighbour]
        if value == 1:
            grid[neighbour] = 0
            append(neighbour)
        elif value == 3:
            return level + 1
    return -1


def _bidirectional_search(grid, width, start, exit_):
    """Bidirectional breadth-first search, smaller frontier first.

    Cells reached from the start are marked 4 and cells reached from
    the exit are marked 5; dist holds each marked cell's depth from
    its own side.
    """
    grid[start] = 4
    grid[exit_] = 5
    dist = [0] * len(grid)
    front_a = [start]
    front_b = [exit_]
    depth_a = 0
    depth_b = 0
    best = -1
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            frontier, mark, other = front_a, 4, 5
            depth_a += 1
            depth = depth_a
            from_start = True
        else:
            frontier, mark, other = front_b, 5, 4
            depth_b += 1
            depth = depth_b
            from_start = False
        following = []
        append = following.append
        for cell in frontier:
            neighbour = cell - 1
            value = grid[neighbour]
            if value == 1:
                grid[neighbour] = mark
                dist[neighbour] = depth
                append(neighbour)
            elif value == other:
                candidate = depth + dist[neighbour]
                if best < 0 or candidate < best:
                    best = candidate
            neighbour = cell + 1
            value = grid[neighbour]
            if value == 1:
                grid[neighbour] = mark
                dist[neighbour] = depth
                append(neighbour)
            elif value == other:
                candidate = depth + dist[neighbour]
                if best < 0 or candidate < best:
                    best = candidate
            neighbour = cell - width
            value = grid[neighbour]
            if value == 1:
                grid[neighbour] = mark
                dist[neighbour] = depth
                append(neighbour)
            elif value == other:
                candidate = depth + dist[neighbour]
                if best < 0 or candidate < best:
                    best = candidate
            neighbour = cell + width
            value = grid[neighbour]
            if value == 1:
                grid[neighbour] = mark
                dist[neighbour] = depth
                append(neighbour)
            elif value == other:
                candidate = depth + dist[neighbour]
                if best < 0 or candidate < best:
                    best = candidate
        if from_start:
            front_a = following
        else:
            front_b = following
        if best >= 0 and depth_a + depth_b + 1 >= best:
            return best
    return best


def solve(chunk):
    """Shortest path length for one maze given as bytes.

    Rows are joined by single line feeds with no trailing line feed.
    The line-feed column doubles as a wall column, so with stride
    width = columns + 1 the four neighbours of a cell are always at
    offsets -1, +1, -width and +width with no row wrap.
    """
    newline = chunk.find(10)
    columns = newline if newline != -1 else len(chunk)
    rows = chunk.count(10) + 1
    width = columns + 1
    start = chunk.find(83)
    exit_ = chunk.find(69)
    start_row, start_col = divmod(start, width)
    exit_row, exit_col = divmod(exit_, width)
    manhattan = abs(start_row - exit_row) + abs(start_col - exit_col)
    walls = chunk.count(35)
    if walls == 0:
        return manhattan
    cells = rows * columns
    density = walls / cells
    if cells >= 3000 and density < 0.46:
        if manhattan < 2400 * (1 - density) + 200:
            answer = _packed_search(chunk, width, start, exit_, cells, density)
            if answer is not None:
                return answer
    pad = b"\x00" * width
    grid = bytearray(pad + chunk.translate(_GRID) + b"\x00" + pad)
    if density >= 0.46:
        return _plain_search(grid, width, start + width)
    return _bidirectional_search(grid, width, start + width, exit_ + width)


def main():
    name = None
    for entry in os.listdir("/input"):
        if entry.endswith(".in"):
            name = entry
            break
    with open("/input/" + name, "rb") as handle:
        data = handle.read()
    chunks = data.split(b"\n\n")
    if chunks[-1].endswith(b"\n"):
        chunks[-1] = chunks[-1][:-1]
    answers = [str(solve(chunk)) for chunk in chunks]
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
