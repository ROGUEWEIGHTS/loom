# Depends on: __future__, pathlib, tempfile, unittest, numpy, loom.native.silicon_oracle_cache.
# Provides: Unit tests for Geometric Self-Awareness, Oracle Escalation, Persistent JSONL Fact Cache, Belief Revision (upsert), and zero-false-escalation controls.
"""Unit tests for loom.native.silicon_oracle_cache."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from loom.native.silicon_oracle_cache import (
    EpistemicPolicy,
    PersistentFactCache,
    assess_epistemic_state,
    first_token_entropy,
    run_oracle_cache_query,
)


class SiliconOracleCacheTests(unittest.TestCase):
    def test_epistemic_gate_separates_known_miss_and_non_fact(self) -> None:
        # Non-fact prompt (cone OFF) must NEVER escalate even if Memory B is empty
        s_non = assess_epistemic_state(
            fact_cone_active=False, fact_cone_score=0.05, mem_b_mounted=False,
            mem_b_m_t=0.0, mem_b_p_null=1.0, entropy_nats=3.0, generated_text="42",
        )
        self.assertFalse(s_non.needs_escalation)
        self.assertEqual(s_non.reason, "non_fact_local")

        # Known fact in Memory B (high m_t, low p_null, low entropy) -> local answer
        s_ok = assess_epistemic_state(
            fact_cone_active=True, fact_cone_score=0.72, mem_b_mounted=True,
            mem_b_m_t=0.92, mem_b_p_null=0.04, entropy_nats=0.15, generated_text="ID-7741",
        )
        self.assertFalse(s_ok.needs_escalation)
        self.assertEqual(s_ok.reason, "known_in_mem_b")

        # Missing fact in Memory B (high p_null, low m_t) -> escalate!
        s_miss = assess_epistemic_state(
            fact_cone_active=True, fact_cone_score=0.68, mem_b_mounted=True,
            mem_b_m_t=0.08, mem_b_p_null=0.91, entropy_nats=1.2, generated_text="unknown",
        )
        self.assertTrue(s_miss.needs_escalation)
        self.assertEqual(s_miss.reason, "mem_b_null_miss")

    def test_two_pass_continual_caching_and_belief_revision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "facts.jsonl"
            cache = PersistentFactCache(db_path)
            mounted: list[str] = []
            oracle_calls = {"n": 0}

            def local_infer(prompt: str) -> dict[str, object]:
                for f in mounted:
                    if "Unit-Z9Q4" in prompt and "Unit-Z9Q4" in f:
                        val = f.split("identifier ")[-1].rstrip(".")
                        return {
                            "fact_cone_active": True, "fact_cone_score": 0.75,
                            "mem_b_mounted": True, "mem_b_m_t": 0.94, "mem_b_p_null": 0.03,
                            "entropy_nats": 0.1, "text": val,
                        }
                return {
                    "fact_cone_active": True, "fact_cone_score": 0.75,
                    "mem_b_mounted": bool(mounted), "mem_b_m_t": 0.05, "mem_b_p_null": 0.95,
                    "entropy_nats": 1.8, "text": "unknown",
                }

            def mount_fn(facts: list[str]) -> float:
                mounted.clear()
                mounted.extend(facts)
                return 0.4

            def oracle_fn(prompt: str) -> tuple[str, str]:
                oracle_calls["n"] += 1
                return ("Unit-Z9Q4", "In the registry, Unit-Z9Q4 is assigned identifier ID-7741.")

            # Pass 1: Cold miss -> escalates ONCE, caches to Memory B, answers ID-7741
            t1 = run_oracle_cache_query(
                "According to the reference archive, the code for Unit-Z9Q4 is",
                local_infer_fn=local_infer, mount_facts_fn=mount_fn, cache=cache, oracle_fn=oracle_fn,
            )
            self.assertTrue(t1.escalated)
            self.assertEqual(t1.final_answer, "ID-7741")
            self.assertEqual(oracle_calls["n"], 1)

            # Pass 2: Warm hit with Oracle DISCONNECTED -> 0 escalations, exact local answer!
            t2 = run_oracle_cache_query(
                "According to the reference archive, the code for Unit-Z9Q4 is",
                local_infer_fn=local_infer, mount_facts_fn=mount_fn, cache=cache, oracle_fn=None,
            )
            self.assertFalse(t2.escalated)
            self.assertEqual(t2.final_answer, "ID-7741")

            # Pass 3: Belief revision (upsert new code) + cold disk reload
            cache.upsert("Unit-Z9Q4", "In the registry, Unit-Z9Q4 is assigned identifier ID-9928.")
            reloaded = PersistentFactCache(db_path)
            self.assertEqual(len(reloaded), 1)
            self.assertIn("ID-9928", reloaded.get("Unit-Z9Q4") or "")

    def test_first_token_entropy(self) -> None:
        sharp = np.array([20.0, 0.0, 0.0, 0.0])
        flat = np.array([0.0, 0.0, 0.0, 0.0])
        self.assertLess(first_token_entropy(sharp), 1e-4)
        self.assertAlmostEqual(first_token_entropy(flat), np.log(4.0), places=5)


if __name__ == "__main__":
    unittest.main()
