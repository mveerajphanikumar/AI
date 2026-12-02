from copy import deepcopy
from typing import Dict, List, Optional, Tuple

# Classic Australia Map Coloring CSP
VARIABLES: List[str] = ["WA", "NT", "SA", "Q", "NSW", "V", "T"]
COLORS: List[str] = ["Red", "Green", "Blue"]

NEIGHBORS: Dict[str, List[str]] = {
    "WA": ["NT", "SA"],
    "NT": ["WA", "SA", "Q"],
    "SA": ["WA", "NT", "Q", "NSW", "V"],
    "Q": ["NT", "SA", "NSW"],
    "NSW": ["Q", "SA", "V"],
    "V": ["SA", "NSW"],
    "T": [],
}


def is_consistent(
    var: str,
    value: str,
    assignment: Dict[str, str],
    neighbors: Dict[str, List[str]],
) -> bool:
    """Check if assigning `value` to `var` violates any neighbor constraint."""
    for neighbor in neighbors[var]:
        if neighbor in assignment and assignment[neighbor] == value:
            return False
    return True


def select_unassigned_variable_mrv(
    assignment: Dict[str, str],
    domains: Dict[str, List[str]],
) -> str:
    """Minimum Remaining Values (MRV) heuristic: pick unassigned variable with smallest domain."""
    unassigned = [v for v in domains if v not in assignment]
    return min(unassigned, key=lambda v: len(domains[v]))


def forward_check(
    var: str,
    value: str,
    assignment: Dict[str, str],
    domains: Dict[str, List[str]],
    neighbors: Dict[str, List[str]],
) -> Optional[Dict[str, List[str]]]:
    """Prune `value` from unassigned neighbors' domains; return None if any domain becomes empty."""
    updated_domains = deepcopy(domains)
    updated_domains[var] = [value]

    for neighbor in neighbors[var]:
        if neighbor not in assignment and value in updated_domains[neighbor]:
            updated_domains[neighbor].remove(value)
            if len(updated_domains[neighbor]) == 0:
                return None  # Domain wipeout detected early

    return updated_domains


def backtrack_csp(
    assignment: Dict[str, str],
    domains: Dict[str, List[str]],
    neighbors: Dict[str, List[str]],
    stats: Dict[str, int],
) -> Optional[Dict[str, str]]:
    """Recursive backtracking search with MRV variable ordering and forward checking."""
    if len(assignment) == len(domains):
        return assignment

    var = select_unassigned_variable_mrv(assignment, domains)

    for value in domains[var]:
        stats["assignments_tried"] += 1
        if is_consistent(var, value, assignment, neighbors):
            assignment[var] = value

            # Consistency check: prune invalid values from future variables
            pruned_domains = forward_check(var, value, assignment, domains, neighbors)
            if pruned_domains is not None:
                result = backtrack_csp(assignment, pruned_domains, neighbors, stats)
                if result is not None:
                    return result

            # Undo assignment on failure
            del assignment[var]
            stats["backtracks"] += 1

    return None


def solve_map_coloring() -> None:
    initial_domains = {var: COLORS.copy() for var in VARIABLES}
    stats = {"assignments_tried": 0, "backtracks": 0}

    solution = backtrack_csp({}, initial_domains, NEIGHBORS, stats)

    print("=== CSP Solver: Map Coloring (Backtracking + MRV + Forward Checking) ===")
    if solution is None:
        print("No valid coloring found.")
        return

    print("\nValid Region Coloring:")
    for region in VARIABLES:
        adjacent = ", ".join(NEIGHBORS[region]) if NEIGHBORS[region] else "None"
        print(f"  {region:<4} -> {solution[region]:<6} (Neighbors: {adjacent})")

    # Verify all binary constraints
    all_valid = all(
        solution[u] != solution[v]
        for u in VARIABLES
        for v in NEIGHBORS[u]
    )
    print(f"\nConstraint Verification Passed: {all_valid}")
    print(f"Total Assignments Tried: {stats['assignments_tried']}")
    print(f"Total Backtracks:        {stats['backtracks']}")


if __name__ == "__main__":
    solve_map_coloring()
