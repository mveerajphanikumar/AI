import heapq
from typing import List, Tuple, Dict, Optional, Callable

GOAL_STATE: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 0)  # 0 represents the blank tile
GOAL_POSITIONS: Dict[int, Tuple[int, int]] = {
    val: (idx // 3, idx % 3) for idx, val in enumerate(GOAL_STATE)
}


def misplaced_tiles(state: Tuple[int, ...]) -> int:
    """Admissible heuristic h1: number of tiles not in their goal position (excluding blank 0)."""
    return sum(1 for i, tile in enumerate(state) if tile != 0 and tile != GOAL_STATE[i])


def manhattan_distance(state: Tuple[int, ...]) -> int:
    """Admissible & consistent heuristic h2: sum of Manhattan distances of tiles to goal."""
    total = 0
    for idx, tile in enumerate(state):
        if tile != 0:
            r, c = idx // 3, idx % 3
            goal_r, goal_c = GOAL_POSITIONS[tile]
            total += abs(r - goal_r) + abs(c - goal_c)
    return total


def get_neighbors(state: Tuple[int, ...]) -> List[Tuple[str, Tuple[int, ...]]]:
    """Generate valid (move_name, next_state) pairs by sliding the blank tile."""
    blank_idx = state.index(0)
    r, c = blank_idx // 3, blank_idx % 3
    moves = [
        ("UP", -1, 0),
        ("DOWN", 1, 0),
        ("LEFT", 0, -1),
        ("RIGHT", 0, 1),
    ]
    neighbors = []
    state_list = list(state)

    for move_name, dr, dc in moves:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            new_idx = nr * 3 + nc
            new_list = state_list.copy()
            new_list[blank_idx], new_list[new_idx] = new_list[new_idx], new_list[blank_idx]
            neighbors.append((move_name, tuple(new_list)))

    return neighbors


def is_solvable(state: Tuple[int, ...]) -> bool:
    """Check solvability of an 8-puzzle state via inversion count (for 3x3 grid)."""
    tiles = [t for t in state if t != 0]
    inversions = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                inversions += 1
    return inversions % 2 == 0


def a_star_search(
    start_state: Tuple[int, ...],
    heuristic: Callable[[Tuple[int, ...]], int],
) -> Optional[Dict]:
    """Run A* search from start_state to GOAL_STATE using the given heuristic."""
    if not is_solvable(start_state):
        return None

    counter = 0
    start_h = heuristic(start_state)
    open_heap = [(start_h, 0, counter, start_state)]

    came_from: Dict[Tuple[int, ...], Tuple[Optional[Tuple[int, ...]], Optional[str]]] = {
        start_state: (None, None)
    }
    g_score: Dict[Tuple[int, ...], int] = {start_state: 0}
    closed_set = set()
    nodes_expanded = 0

    while open_heap:
        _, g, _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue
        closed_set.add(current)
        nodes_expanded += 1

        if current == GOAL_STATE:
            path_moves = []
            path_states = []
            curr: Optional[Tuple[int, ...]] = current
            while curr is not None:
                path_states.append(curr)
                parent, move = came_from[curr]
                if move is not None:
                    path_moves.append(move)
                curr = parent
            path_states.reverse()
            path_moves.reverse()
            return {
                "path_cost": g,
                "moves": path_moves,
                "states": path_states,
                "nodes_expanded": nodes_expanded,
            }

        for move_name, neighbor in get_neighbors(current):
            if neighbor in closed_set:
                continue
            tentative_g = g + 1
            if tentative_g < g_score.get(neighbor, float("inf")):
                g_score[neighbor] = tentative_g
                came_from[neighbor] = (current, move_name)
                counter += 1
                f_score = tentative_g + heuristic(neighbor)
                heapq.heappush(open_heap, (f_score, tentative_g, counter, neighbor))

    return None


def print_board(state: Tuple[int, ...]) -> None:
    """Pretty-print a 3x3 puzzle board."""
    for r in range(3):
        row = state[r * 3 : (r + 1) * 3]
        print("  " + " ".join("_" if x == 0 else str(x) for x in row))
    print()


def evaluate_heuristics(start_state: Tuple[int, ...]) -> None:
    """Compare A* performance across different heuristics."""
    heuristics = {
        "Misplaced Tiles (h1)": misplaced_tiles,
        "Manhattan Distance (h2)": manhattan_distance,
    }

    print("Initial State:")
    print_board(start_state)

    if not is_solvable(start_state):
        print("This 8-puzzle configuration is unsolvable.")
        return

    print(f"{'Heuristic':<28} | {'Path Cost':<9} | {'Nodes Expanded':<14}")
    print("-" * 57)

    sample_path = None
    for name, h_func in heuristics.items():
        result = a_star_search(start_state, h_func)
        if result:
            print(
                f"{name:<28} | {result['path_cost']:<9} | {result['nodes_expanded']:<14}"
            )
            if name == "Manhattan Distance (h2)":
                sample_path = result

    if sample_path:
        print("\nSolution Moves (Manhattan Distance):", " -> ".join(sample_path["moves"]))
        print("\nStep-by-Step Solution States:")
        for step, board in enumerate(sample_path["states"]):
            print(f"Step {step}:")
            print_board(board)


if __name__ == "__main__":
    # Classic solvable 8-puzzle test case (optimal path length = 20 moves)
    initial_board = (1, 2, 3, 0, 4, 6, 7, 5, 8)
    evaluate_heuristics(initial_board)
