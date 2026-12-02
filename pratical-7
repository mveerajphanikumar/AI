from itertools import product
from typing import Dict, List, Tuple

try:
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD

    PGMPY_AVAILABLE = True
except ImportError:
    PGMPY_AVAILABLE = False


# Conditional Probability Tables (CPTs) for a diagnosis Bayesian Network:
# Variables (0 = False/No, 1 = True/Yes):
#   Infection (I)        -> prior P(I)
#   Exposure (E)         -> prior P(E)
#   Fever (F)            -> depends on I: P(F | I)
#   Cough (C)            -> depends on I, E: P(C | I, E)
#   Fatigue (FA)         -> depends on I: P(FA | I)

P_I = {0: 0.90, 1: 0.10}
P_E = {0: 0.80, 1: 0.20}

# P(Fever = 1 | Infection)
P_F_GIVEN_I = {0: 0.05, 1: 0.80}

# P(Fatigue = 1 | Infection)
P_FA_GIVEN_I = {0: 0.15, 1: 0.70}

# P(Cough = 1 | Infection, Exposure)
P_C_GIVEN_I_E = {
    (0, 0): 0.05,
    (0, 1): 0.25,
    (1, 0): 0.65,
    (1, 1): 0.90,
}


def exact_query_fallback(
    query_var: str,
    evidence: Dict[str, int],
) -> Dict[int, float]:
    """Exact inference by summing out hidden variables over the full joint distribution."""
    var_names = ["I", "E", "F", "C", "FA"]
    joint_probs: Dict[Tuple[int, ...], float] = {}

    for i, e, f, c, fa in product([0, 1], repeat=5):
        p_i = P_I[i] if i == 1 else (1.0 - P_I[1])
        p_e = P_E[e] if e == 1 else (1.0 - P_E[1])

        pf1 = P_F_GIVEN_I[i]
        p_f = pf1 if f == 1 else (1.0 - pf1)

        pfa1 = P_FA_GIVEN_I[i]
        p_fa = pfa1 if fa == 1 else (1.0 - pfa1)

        pc1 = P_C_GIVEN_I_E[(i, e)]
        p_c = pc1 if c == 1 else (1.0 - pc1)

        joint_probs[(i, e, f, c, fa)] = p_i * p_e * p_f * p_fa * p_c

    # Filter states consistent with observed evidence
    matching = {
        assignment: prob
        for assignment, prob in joint_probs.items()
        if all(assignment[var_names.index(k)] == v for k, v in evidence.items())
    }

    total_evidence_prob = sum(matching.values())
    if total_evidence_prob == 0.0:
        return {0: 0.5, 1: 0.5}

    q_idx = var_names.index(query_var)
    posterior = {0: 0.0, 1: 0.0}
    for assignment, prob in matching.items():
        posterior[assignment[q_idx]] += prob / total_evidence_prob

    return posterior


def build_pgmpy_network():
    """Construct the Bayesian Network and attach CPDs using pgmpy."""
    model = DiscreteBayesianNetwork([
        ("I", "F"),
        ("I", "FA"),
        ("I", "C"),
        ("E", "C"),
    ])

    cpd_i = TabularCPD(
        variable="I",
        variable_card=2,
        values=[[1.0 - P_I[1]], [P_I[1]]],
        state_names={"I": ["No", "Yes"]},
    )

    cpd_e = TabularCPD(
        variable="E",
        variable_card=2,
        values=[[1.0 - P_E[1]], [P_E[1]]],
        state_names={"E": ["No", "Yes"]},
    )

    # Columns correspond to I = No (0), I = Yes (1)
    cpd_f = TabularCPD(
        variable="F",
        variable_card=2,
        values=[
            [1.0 - P_F_GIVEN_I[0], 1.0 - P_F_GIVEN_I[1]],
            [P_F_GIVEN_I[0], P_F_GIVEN_I[1]],
        ],
        evidence=["I"],
        evidence_card=[2],
        state_names={"F": ["No", "Yes"], "I": ["No", "Yes"]},
    )

    cpd_fa = TabularCPD(
        variable="FA",
        variable_card=2,
        values=[
            [1.0 - P_FA_GIVEN_I[0], 1.0 - P_FA_GIVEN_I[1]],
            [P_FA_GIVEN_I[0], P_FA_GIVEN_I[1]],
        ],
        evidence=["I"],
        evidence_card=[2],
        state_names={"FA": ["No", "Yes"], "I": ["No", "Yes"]},
    )

    # Evidence order: ["I", "E"] -> columns: (I=0,E=0), (I=0,E=1), (I=1,E=0), (I=1,E=1)
    combos = [(0, 0), (0, 1), (1, 0), (1, 1)]
    cpd_c = TabularCPD(
        variable="C",
        variable_card=2,
        values=[
            [1.0 - P_C_GIVEN_I_E[k] for k in combos],
            [P_C_GIVEN_I_E[k] for k in combos],
        ],
        evidence=["I", "E"],
        evidence_card=[2, 2],
        state_names={"C": ["No", "Yes"], "I": ["No", "Yes"], "E": ["No", "Yes"]},
    )

    model.add_cpds(cpd_i, cpd_e, cpd_f, cpd_fa, cpd_c)
    assert model.check_model(), "Invalid Bayesian Network CPDs!"
    return model


def run_diagnosis_queries() -> None:
    print("=== Practical 7: Bayesian Network Inference for Diagnosis ===")
    print("Backend:", "pgmpy (VariableElimination)" if PGMPY_AVAILABLE else "Exact Joint Inference Fallback\n")

    scenarios: List[Tuple[str, str, Dict[str, int]]] = [
        ("Prior probability of Infection (no evidence)", "I", {}),
        ("Fever observed (F=Yes)", "I", {"F": 1}),
        ("Fever and Cough observed (F=Yes, C=Yes)", "I", {"F": 1, "C": 1}),
        ("Fever, Cough, and Exposure observed (F=Yes, C=Yes, E=Yes)", "I", {"F": 1, "C": 1, "E": 1}),
        ("Explaining away check: Cough & Exposure observed (C=Yes, E=Yes)", "I", {"C": 1, "E": 1}),
    ]

    if PGMPY_AVAILABLE:
        model = build_pgmpy_network()
        infer = VariableElimination(model)
        state_map = {0: "No", 1: "Yes"}

        for label, target, ev in scenarios:
            mapped_ev = {k: state_map[v] for k, v in ev.items()}
            q = infer.query(variables=[target], evidence=mapped_ev, show_progress=False)
            p_no = float(q.values[0])
            p_yes = float(q.values[1])
            print(f"Scenario: {label}")
            print(f"  P({target}=No  | evidence) = {p_no:.4f}")
            print(f"  P({target}=Yes | evidence) = {p_yes:.4f}\n")
    else:
        for label, target, ev in scenarios:
            post = exact_query_fallback(target, ev)
            print(f"Scenario: {label}")
            print(f"  P({target}=0 | evidence) = {post[0]:.4f}")
            print(f"  P({target}=1 | evidence) = {post[1]:.4f}\n")


if __name__ == "__main__":
    run_diagnosis_queries()
