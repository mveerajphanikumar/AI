from typing import Dict, List, Set, Tuple, Union

Predicate = Tuple[str, ...]
Action = Tuple[str, ...]
StackItem = Union[Predicate, List[Predicate], Action]


class BlocksWorldGoalStackPlanner:
    """STRIPS Goal-Stack Planner for the classic Blocks World domain."""

    def __init__(
        self,
        blocks: List[str],
        initial_state: Set[Predicate],
        goal_state: List[Predicate],
    ) -> None:
        self.blocks = blocks
        self.state: Set[Predicate] = set(initial_state)
        self.goal_state: List[Predicate] = list(goal_state)
        self.plan: List[Action] = []

    def _get_on_under(self, block: str) -> str:
        """Find which block is directly beneath `block` in the current state."""
        for pred in self.state:
            if pred[0] == "ON" and pred[1] == block:
                return pred[2]
        raise ValueError(f"Block {block} is neither ONTABLE nor ON another block.")

    def _get_on_above(self, block: str) -> str:
        """Find which block is directly on top of `block` in the current state."""
        for pred in self.state:
            if pred[0] == "ON" and pred[2] == block:
                return pred[1]
        raise ValueError(f"No block found on top of {block}.")

    def _get_holding(self) -> str:
        """Find which block the robot arm is currently holding."""
        for pred in self.state:
            if pred[0] == "HOLDING":
                return pred[1]
        raise ValueError("Robot arm is not holding any block.")

    def _choose_action_for_goal(self, goal: Predicate) -> Action:
        """Select a relevant STRIPS operator whose ADD list achieves `goal`."""
        op = goal[0]
        if op == "ON":
            x, y = goal[1], goal[2]
            return ("STACK", x, y)
        elif op == "ONTABLE":
            x = goal[1]
            return ("PUTDOWN", x)
        elif op == "CLEAR":
            x = goal[1]
            above = self._get_on_above(x)
            return ("UNSTACK", above, x)
        elif op == "HOLDING":
            x = goal[1]
            if ("ONTABLE", x) in self.state:
                return ("PICKUP", x)
            below = self._get_on_under(x)
            return ("UNSTACK", x, below)
        elif op == "ARMEMPTY":
            held = self._get_holding()
            return ("PUTDOWN", held)
        raise ValueError(f"Unsupported goal predicate: {goal}")

    def _strips_spec(
        self, action: Action
    ) -> Tuple[List[Predicate], List[Predicate], List[Predicate]]:
        """Return (Preconditions, Add List, Delete List) for a STRIPS action."""
        name = action[0]
        if name == "PICKUP":
            x = action[1]
            pre = [("ONTABLE", x), ("CLEAR", x), ("ARMEMPTY",)]
            add = [("HOLDING", x)]
            delete = [("ONTABLE", x), ("CLEAR", x), ("ARMEMPTY",)]
            return pre, add, delete

        elif name == "PUTDOWN":
            x = action[1]
            pre = [("HOLDING", x)]
            add = [("ONTABLE", x), ("CLEAR", x), ("ARMEMPTY",)]
            delete = [("HOLDING", x)]
            return pre, add, delete

        elif name == "STACK":
            x, y = action[1], action[2]
            pre = [("HOLDING", x), ("CLEAR", y)]
            add = [("ARMEMPTY",), ("ON", x, y), ("CLEAR", x)]
            delete = [("HOLDING", x), ("CLEAR", y)]
            return pre, add, delete

        elif name == "UNSTACK":
            x, y = action[1], action[2]
            pre = [("ON", x, y), ("CLEAR", x), ("ARMEMPTY",)]
            add = [("HOLDING", x), ("CLEAR", y)]
            delete = [("ON", x, y), ("CLEAR", x), ("ARMEMPTY",)]
            return pre, add, delete

        raise ValueError(f"Unknown STRIPS operator: {action}")

    def solve(self) -> List[Action]:
        """Run Goal-Stack Planning until all goal predicates are satisfied."""
        stack: List[StackItem] = []

        # Push the compound goal list first, followed by individual subgoals
        stack.append(list(self.goal_state))
        for subgoal in reversed(self.goal_state):
            stack.append(subgoal)

        steps = 0
        max_steps = 500

        while stack:
            steps += 1
            if steps > max_steps:
                raise RuntimeError("Planner exceeded maximum step limit.")

            top = stack.pop()

            # Case 1: Compound goal check (ensures subgoal interactions didn't clobber earlier goals)
            if isinstance(top, list):
                unsatisfied = [g for g in top if g not in self.state]
                if unsatisfied:
                    stack.append(top)
                    for g in reversed(unsatisfied):
                        stack.append(g)

            # Case 2: Single goal predicate
            elif isinstance(top, tuple) and top[0] in {
                "ON",
                "ONTABLE",
                "CLEAR",
                "HOLDING",
                "ARMEMPTY",
            }:
                if top not in self.state:
                    action = self._choose_action_for_goal(top)
                    preconditions, _, _ = self._strips_spec(action)

                    # Push action, then compound preconditions, then individual preconditions
                    stack.append(action)
                    stack.append(list(preconditions))
                    for pre in reversed(preconditions):
                        if pre not in self.state:
                            stack.append(pre)

            # Case 3: STRIPS Action ready to execute (preconditions already satisfied)
            elif isinstance(top, tuple):
                preconditions, add_list, delete_list = self._strips_spec(top)
                for pre in preconditions:
                    assert pre in self.state, f"Precondition {pre} failed for {top}"

                for d in delete_list:
                    self.state.discard(d)
                for a in add_list:
                    self.state.add(a)

                self.plan.append(top)

        return self.plan


def format_predicates(preds: Set[Predicate]) -> str:
    formatted = []
    for p in sorted(preds):
        if len(p) == 1:
            formatted.append(f"{p[0]}()")
        else:
            formatted.append(f"{p[0]}({', '.join(p[1:])})")
    return ", ".join(formatted)


def run_blocks_world_demo() -> None:
    # Classic Sussman Anomaly / Blocks World configuration:
    # Initial: C is on A; A and B are on the table; B and C are clear; arm is empty.
    # Goal:    A on B, B on C (tower A -> B -> C on table)
    blocks = ["A", "B", "C"]
    initial_state: Set[Predicate] = {
        ("ON", "C", "A"),
        ("ONTABLE", "A"),
        ("ONTABLE", "B"),
        ("CLEAR", "C"),
        ("CLEAR", "B"),
        ("ARMEMPTY",),
    }
    goal_state: List[Predicate] = [
        ("ON", "A", "B"),
        ("ON", "B", "C"),
        ("ONTABLE", "C"),
        ("ARMEMPTY",),
    ]

    print("=== Practical 9: STRIPS Goal-Stack Planning (Blocks World) ===")
    print("Initial State:", format_predicates(initial_state))
    print("Goal State:   ", format_predicates(set(goal_state)))

    planner = BlocksWorldGoalStackPlanner(blocks, initial_state, goal_state)
    plan = planner.solve()

    print(f"\nGenerated Plan ({len(plan)} steps):")
    for idx, action in enumerate(plan, start=1):
        op_name = action[0]
        args = ", ".join(action[1:])
        print(f"  Step {idx}: {op_name}({args})")

    print("\nFinal World State:", format_predicates(planner.state))
    goal_achieved = all(g in planner.state for g in goal_state)
    print(f"All Goal Predicates Satisfied: {goal_achieved}")


if __name__ == "__main__":
    run_blocks_world_demo()
