from typing import Dict, List, Set, Tuple


class Rule:
    """Represents an IF-THEN production rule with a priority and explanation."""

    def __init__(
        self,
        name: str,
        conditions: Set[str],
        conclusion: str,
        recommendation: str,
        priority: int = 1,
    ) -> None:
        self.name = name
        self.conditions = set(conditions)
        self.conclusion = conclusion
        self.recommendation = recommendation
        self.priority = priority


class ForwardChainingExpertSystem:
    """Rule-based inference engine using forward chaining with explanation trace."""

    def __init__(self, rules: List[Rule]) -> None:
        # Higher priority rules fire first when multiple rules are triggered
        self.rules = sorted(rules, key=lambda r: r.priority, reverse=True)
        self.facts: Set[str] = set()
        self.conclusions: List[str] = []
        self.recommendations: List[str] = []
        self.trace: List[Dict[str, str]] = []
        self.justifications: Dict[str, str] = {}

    def assert_facts(self, initial_facts: List[str]) -> None:
        """Load initial observed symptoms/facts into working memory."""
        for fact in initial_facts:
            cleaned = fact.strip().lower()
            if cleaned:
                self.facts.add(cleaned)

    def infer(self) -> None:
        """Iteratively apply rules whose conditions are satisfied until no new facts are derived."""
        fired_rules: Set[str] = set()
        made_progress = True

        while made_progress:
            made_progress = False
            for rule in self.rules:
                if rule.name in fired_rules:
                    continue
                if rule.conditions.issubset(self.facts):
                    fired_rules.add(rule.name)
                    made_progress = True

                    cond_str = " AND ".join(sorted(rule.conditions))
                    self.trace.append(
                        {
                            "rule": rule.name,
                            "matched": cond_str,
                            "derived_fact": rule.conclusion,
                            "advice": rule.recommendation,
                        }
                    )

                    if rule.conclusion not in self.conclusions:
                        self.conclusions.append(rule.conclusion)
                    if rule.recommendation not in self.recommendations:
                        self.recommendations.append(rule.recommendation)

                    self.justifications[rule.conclusion] = (
                        f"Derived by {rule.name} because [{cond_str}] held true."
                    )

                    # Add derived conclusion as a new fact so chained rules can trigger
                    if rule.conclusion not in self.facts:
                        self.facts.add(rule.conclusion)

    def explain(self, target_fact: str) -> str:
        """Return an explanation trace for how a derived conclusion was reached."""
        key = target_fact.strip().lower()
        return self.justifications.get(
            key, f"No derived rule explanation found for '{target_fact}'."
        )


def build_knowledge_base() -> List[Rule]:
    """Define domain rules for diagnosing workstation/environment slowdowns and advising fixes."""
    return [
        Rule(
            name="R1_HighMemoryPressure",
            conditions={"high_ram_usage", "frequent_swap_activity"},
            conclusion="memory_bottleneck",
            recommendation="Close heavy background apps/tabs and increase available RAM or swap headroom.",
            priority=3,
        ),
        Rule(
            name="R2_ThermalThrottle",
            conditions={"high_cpu_usage", "fan_noise_high"},
            conclusion="possible_thermal_throttling",
            recommendation="Check cooling airflow, clear dust vents, and reduce concurrent CPU-heavy tasks.",
            priority=3,
        ),
        Rule(
            name="R3_StorageStall",
            conditions={"slow_file_reads", "disk_io_near_100"},
            conclusion="storage_io_bottleneck",
            recommendation="Avoid running large index/build scans on slow storage and free up disk space.",
            priority=2,
        ),
        Rule(
            name="R4_NetworkLatency",
            conditions={"slow_package_installs", "high_packet_loss"},
            conclusion="unstable_network_connection",
            recommendation="Switch to a more stable network connection or retry with local/cached mirrors.",
            priority=2,
        ),
        Rule(
            name="R5_CascadingSystemLag",
            conditions={"memory_bottleneck", "possible_thermal_throttling"},
            conclusion="severe_system_slowdown",
            recommendation="Pause non-essential workloads immediately and let the system cool and reclaim memory.",
            priority=4,
        ),
        Rule(
            name="R6_GeneralCleanupFallback",
            conditions={"ui_lag_observed"},
            conclusion="general_responsiveness_issue",
            recommendation="Restart stalled processes or check recent background tasks if lag persists.",
            priority=1,
        ),
    ]


def run_demo() -> None:
    available_symptoms = {
        1: "high_ram_usage",
        2: "frequent_swap_activity",
        3: "high_cpu_usage",
        4: "fan_noise_high",
        5: "slow_file_reads",
        6: "disk_io_near_100",
        7: "slow_package_installs",
        8: "high_packet_loss",
        9: "ui_lag_observed",
    }

    print("=== Rule-Based Advisory & Diagnosis Expert System (Forward Chaining) ===")
    print("Select observed symptoms by number (comma-separated), or press Enter for sample case:")
    for num, sym in available_symptoms.items():
        print(f"  {num}. {sym}")

    raw_input = input("\nEnter symptom numbers: ").strip()
    if not raw_input:
        selected_facts = [
            "high_ram_usage",
            "frequent_swap_activity",
            "high_cpu_usage",
            "fan_noise_high",
            "ui_lag_observed",
        ]
        print("Using sample observed facts:", ", ".join(selected_facts))
    else:
        selected_facts = []
        for token in raw_input.split(","):
            token = token.strip()
            if token.isdigit() and int(token) in available_symptoms:
                selected_facts.append(available_symptoms[int(token)])

    engine = ForwardChainingExpertSystem(build_knowledge_base())
    engine.assert_facts(selected_facts)
    engine.infer()

    print("\n--- Inference Trace (Rules Fired) ---")
    if not engine.trace:
        print("No diagnostic rules triggered for the given facts.")
    else:
        for idx, step in enumerate(engine.trace, start=1):
            print(f"{idx}. [{step['rule']}] IF ({step['matched']}) -> THEN {step['derived_fact']}")

    print("\n--- Diagnosed Conclusions ---")
    for conclusion in engine.conclusions:
        print(f"• {conclusion}")
        print(f"  Why: {engine.explain(conclusion)}")

    print("\n--- Recommended Actions ---")
    for rec in engine.recommendations:
        print(f"• {rec}")


if __name__ == "__main__":
    run_demo()
