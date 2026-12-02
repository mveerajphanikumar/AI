from typing import Dict, List, Optional, Tuple

State = Tuple[int, int]
Action = str

# 4x4 Grid-World MDP configuration:
#   (0, 0): Start state
#   (0, 3): Terminal Goal (+10.0)
#   (1, 3): Terminal Hazard/Pit (-10.0)
#   (1, 1): Wall / Obstacle (non-navigable)
#   Step reward for regular moves: -0.2 (encourages shorter paths)

ROWS, COLS = 4, 4
START_STATE: State = (0, 0)
GOAL_STATES: Dict[State, float] = {
    (0, 3): 10.0,
    (1, 3): -10.0,
}
WALLS = {(1, 1)}
GAMMA = 0.9

ACTIONS: Dict[Action, Tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

ARROWS: Dict[str, str] = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→",
}


def is_terminal(state: State) -> bool:
    return state in GOAL_STATES


def get_non_terminal_states() -> List[State]:
    states: List[State] = []
    for r in range(ROWS):
        for c in range(COLS):
            s = (r, c)
            if s not in WALLS and not is_terminal(s):
                states.append(s)
    return states


def step_deterministic_or_slip(state: State, action: Action) -> List[Tuple[float, State]]:
    """
    Transition model with 0.8 intended direction and 0.1 slip to each perpendicular direction.
    Bumping into a wall or grid boundary keeps the agent in its current state.
    """
    dr, dc = ACTIONS[action]
    if action in ("UP", "DOWN"):
        perpendiculars = [("LEFT", 0, -1), ("RIGHT", 0, 1)]
    else:
        perpendiculars = [("UP", -1, 0), ("DOWN", 1, 0)]

    candidates = [
        (0.8, dr, dc),
        (0.1, perpendiculars[0][1], perpendiculars[0][2]),
        (0.1, perpendiculars[1][1], perpendiculars[1][2]),
    ]

    aggregated: Dict[State, float] = {}
    r, c = state
    for prob, d_r, d_c in candidates:
        nr, nc = r + d_r, c + d_c
        if 0 <= nr < ROWS and 0 <= nc < COLS and (nr, nc) not in WALLS:
            next_s = (nr, nc)
        else:
            next_s = state
        aggregated[next_s] = aggregated.get(next_s, 0.0) + prob

    return [(p, s) for s, p in aggregated.items()]


def get_reward(next_state: State) -> float:
    if next_state in GOAL_STATES:
        return GOAL_STATES[next_state]
    return -0.2


def value_iteration(
    gamma: float = GAMMA,
    theta: float = 1e-6,
    max_iterations: int = 1000,
) -> Tuple[Dict[State, float], Dict[State, Optional[Action]], int]:
    """Compute optimal state values V*(s) and optimal policy pi*(s)."""
    values: Dict[State, float] = {
        (r, c): (GOAL_STATES[(r, c)] if (r, c) in GOAL_STATES else 0.0)
        for r in range(ROWS)
        for c in range(COLS)
        if (r, c) not in WALLS
    }

    non_terminal = get_non_terminal_states()
    iterations = 0

    for it in range(1, max_iterations + 1):
        iterations = it
        delta = 0.0
        new_values = dict(values)

        for s in non_terminal:
            action_q_values = []
            for action in ACTIONS:
                q_sa = 0.0
                for prob, next_s in step_deterministic_or_slip(s, action):
                    reward = get_reward(next_s)
                    # If next_s is terminal, future return after entering it is 0
                    future_v = 0.0 if is_terminal(next_s) else values[next_s]
                    q_sa += prob * (reward + gamma * future_v)
                action_q_values.append(q_sa)

            best_v = max(action_q_values)
            delta = max(delta, abs(best_v - values[s]))
            new_values[s] = best_v

        values = new_values
        if delta < theta:
            break

    # Extract greedy optimal policy from converged V*
    policy: Dict[State, Optional[Action]] = {}
    for r in range(ROWS):
        for c in range(COLS):
            s = (r, c)
            if s in WALLS or is_terminal(s):
                policy[s] = None
                continue

            best_action: Optional[Action] = None
            best_q = float("-inf")
            for action in ACTIONS:
                q_sa = 0.0
                for prob, next_s in step_deterministic_or_slip(s, action):
                    reward = get_reward(next_s)
                    future_v = 0.0 if is_terminal(next_s) else values[next_s]
                    q_sa += prob * (reward + gamma * future_v)
                if q_sa > best_q:
                    best_q = q_sa
                    best_action = action
            policy[s] = best_action

    return values, policy, iterations


def display_grid_results(
    values: Dict[State, float],
    policy: Dict[State, Optional[Action]],
    iterations: int,
) -> None:
    print("=== Practical 10: Value Iteration in Grid-World MDP ===")
    print(f"Discount Factor (gamma): {GAMMA} | Converged in {iterations} iterations\n")

    print("Optimal State Values V*(s):")
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            s = (r, c)
            if s in WALLS:
                cells.append("  WALL  ")
            elif s in GOAL_STATES:
                cells.append(f" G({GOAL_STATES[s]:+.0f}) ")
            else:
                cells.append(f" {values[s]:+6.2f} ")
        print(" | ".join(cells))

    print("\nOptimal Policy pi*(s):")
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            s = (r, c)
            if s in WALLS:
                cells.append(" WALL ")
            elif s == (0, 3):
                cells.append(" GOAL ")
            elif s == (1, 3):
                cells.append(" PIT  ")
            else:
                act = policy[s]
                mark = "S" if s == START_STATE else " "
                cells.append(f" {mark}{ARROWS[act or 'UP']}  ")
        print(" | ".join(cells))

    # Trace greedy path along most likely transitions from START_STATE
    path: List[State] = [START_STATE]
    curr = START_STATE
    visited = {curr}
    while not is_terminal(curr) and policy[curr] is not None:
        act = policy[curr]
        assert act is not None
        # Pick highest-probability transition state
        next_s = max(step_deterministic_or_slip(curr, act), key=lambda item: item[0])[1]
        path.append(next_s)
        if next_s in visited:
            break
        visited.add(next_s)
        curr = next_s

    print("\nMost Likely Optimal Path from Start (0, 0):", " -> ".join(str(p) for p in path))


if __name__ == "__main__":
    opt_values, opt_policy, num_iters = value_iteration()
    display_grid_results(opt_values, opt_policy, num_iters)
