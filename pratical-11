from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

Term = str
Atom = Tuple[str, Tuple[Term, ...]]
Substitution = Dict[str, Term]


def is_variable(term: Term) -> bool:
    """Variables start with '?' (e.g., ?x, ?room); constants are lowercase/identifiers."""
    return term.startswith("?")


def subst_term(term: Term, theta: Substitution) -> Term:
    while is_variable(term) and term in theta:
        term = theta[term]
    return term


def subst_atom(atom: Atom, theta: Substitution) -> Atom:
    pred, args = atom
    return (pred, tuple(subst_term(arg, theta) for arg in args))


def unify_terms(x: Term, y: Term, theta: Substitution) -> Optional[Substitution]:
    theta = dict(theta)
    x = subst_term(x, theta)
    y = subst_term(y, theta)

    if x == y:
        return theta
    if is_variable(x):
        theta[x] = y
        return theta
    if is_variable(y):
        theta[y] = x
        return theta
    return None


def unify_atoms(a: Atom, b: Atom, theta: Optional[Substitution] = None) -> Optional[Substitution]:
    """Unify two logical atoms with the same predicate and arity."""
    current_theta: Substitution = {} if theta is None else dict(theta)
    pred_a, args_a = a
    pred_b, args_b = b

    if pred_a != pred_b or len(args_a) != len(args_b):
        return None

    for ta, tb in zip(args_a, args_b):
        unified = unify_terms(ta, tb, current_theta)
        if unified is None:
            return None
        current_theta = unified

    return current_theta


@dataclass
class FOLRule:
    """Definite Horn rule: premises[0] AND premises[1] ... => conclusion."""
    name: str
    premises: List[Atom]
    conclusion: Atom


class FOLForwardChainer:
    """Forward-chaining inference engine over First-Order Logic definite clauses."""

    def __init__(self, facts: Set[Atom], rules: List[FOLRule]) -> None:
        self.facts: Set[Atom] = set(facts)
        self.rules: List[FOLRule] = list(rules)
        self.proof_steps: List[str] = []

    def _match_premises(
        self,
        premises: List[Atom],
        theta: Substitution,
    ) -> List[Substitution]:
        """Return all valid substitutions that satisfy all premises against current facts."""
        if not premises:
            return [theta]

        first, rest = premises[0], premises[1:]
        instantiated_first = subst_atom(first, theta)
        results: List[Substitution] = []

        for fact in self.facts:
            extended = unify_atoms(instantiated_first, fact, theta)
            if extended is not None:
                results.extend(self._match_premises(rest, extended))

        return results

    def infer(self) -> Set[Atom]:
        """Derive new ground atoms until fixpoint is reached."""
        added = True
        step_num = 1

        while added:
            added = False
            for rule in self.rules:
                bindings = self._match_premises(rule.premises, {})
                for theta in bindings:
                    derived = subst_atom(rule.conclusion, theta)
                    # Only infer ground conclusions (no remaining variables)
                    if any(is_variable(arg) for arg in derived[1]):
                        continue
                    if derived not in self.facts:
                        self.facts.add(derived)
                        added = True
                        prem_str = " ∧ ".join(
                            format_atom(subst_atom(p, theta)) for p in rule.premises
                        )
                        self.proof_steps.append(
                            f"Step {step_num} [{rule.name}]: From ({prem_str})  ⊢  {format_atom(derived)}"
                        )
                        step_num += 1

        return self.facts


def format_atom(atom: Atom) -> str:
    pred, args = atom
    return f"{pred}({', '.join(args)})"


def run_fol_inference() -> None:
    # Real-world domain: Smart Campus / Lab Room Safety & Energy Inference
    # Predicates:
    #   PersonIn(person, room)
    #   EquipmentOn(room, device)
    #   HighTemp(room)
    #   HighPowerDraw(room)
    #   AlertNeeded(room)
    #   AutoPowerOff(room)

    initial_facts: Set[Atom] = {
        ("PersonIn", ("ravi", "lab_101")),
        ("EquipmentOn", ("lab_101", "server_rack")),
        ("EquipmentOn", ("lab_101", "ac_unit")),
        ("HighTemp", ("lab_101",)),
        ("EquipmentOn", ("lab_102", "projector")),
        ("HighPowerDraw", ("lab_102",)),
    }

    rules: List[FOLRule] = [
        FOLRule(
            name="R1_OccupiedRoom",
            premises=[("PersonIn", ("?p", "?r"))],
            conclusion=("Occupied", ("?r",)),
        ),
        FOLRule(
            name="R2_OverheatAlert",
            premises=[("HighTemp", ("?r",)), ("EquipmentOn", ("?r", "?d"))],
            conclusion=("AlertNeeded", ("?r",)),
        ),
        FOLRule(
            name="R3_UnoccupiedPowerSave",
            premises=[("HighPowerDraw", ("?r",))],
            conclusion=("CheckOccupancy", ("?r",)),
        ),
        FOLRule(
            name="R4_AutoShutoffUnoccupiedHighLoad",
            premises=[("HighPowerDraw", ("?r",)), ("EquipmentOn", ("?r", "?d"))],
            conclusion=("EnergyRisk", ("?r", "?d")),
        ),
        FOLRule(
            name="R5_EscalateOccupiedRisk",
            premises=[("Occupied", ("?r",)), ("AlertNeeded", ("?r",))],
            conclusion=("EvacuateOrCool", ("?r",)),
        ),
    ]

    engine = FOLForwardChainer(initial_facts, rules)
    all_facts = engine.infer()

    print("=== Practical 11: First-Order Logic Inference (Forward Chaining) ===")
    print("\nInitial Facts:")
    for f in sorted(initial_facts):
        print(f"  • {format_atom(f)}")

    print("\nInference Proof Trace:")
    for step in engine.proof_steps:
        print(f"  {step}")

    derived_only = sorted(all_facts - initial_facts)
    print("\nDerived Conclusions:")
    for d in derived_only:
        print(f"  • {format_atom(d)}")

    # Query check example: Is EvacuateOrCool(lab_101) entailed?
    query: Atom = ("EvacuateOrCool", ("lab_101",))
    print(f"\nQuery {format_atom(query)} Entailed: {query in all_facts}")


if __name__ == "__main__":
    run_fol_inference()
