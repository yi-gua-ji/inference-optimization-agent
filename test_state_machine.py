import tempfile
import unittest
from pathlib import Path

from agent.state_machine import (STATES, TRANSITIONS, StateMachineError,
                                 TaskStateMachine)
from agent.trace import TaskTrace, load_events

CHAIN = ["Plan", "Inspect", "Baseline", "Profile", "Hypothesis", "Modify", "Test",
         "Correctness", "Benchmark", "Evaluate", "Memory", "Report"]


class StateMachineTests(unittest.TestCase):
    def test_canonical_chain_is_walkable_and_report_is_always_allowed(self):
        machine = TaskStateMachine()
        for state in CHAIN:
            self.assertTrue(machine.can(state))
            self.assertTrue(machine.can("Report"))
            machine.transition(state)
        self.assertEqual(machine.state, "Report")
        with self.assertRaises(StateMachineError):
            machine.transition("Plan")

    def test_profile_and_modify_are_optional(self):
        machine = TaskStateMachine()
        for state in ("Plan", "Inspect", "Baseline", "Hypothesis", "Test",
                      "Benchmark", "Evaluate", "Report"):
            machine.transition(state)
        self.assertEqual(machine.state, "Report")

    def test_illegal_transitions_are_refused(self):
        machine = TaskStateMachine()
        with self.assertRaises(StateMachineError):
            machine.transition("Benchmark")
        machine.transition("Plan")
        with self.assertRaises(StateMachineError):
            machine.transition("Benchmark")
        with self.assertRaises(StateMachineError):
            machine.transition("Nowhere")

    def test_iteration_limit_counts_evaluate_loops(self):
        machine = TaskStateMachine(max_iterations=2)
        for state in ("Plan", "Inspect", "Baseline"):
            machine.transition(state)
        machine.transition("Hypothesis")
        for _ in range(2):
            for state in ("Test", "Benchmark", "Evaluate"):
                machine.transition(state)
            machine.transition("Hypothesis")
        self.assertEqual(machine.iteration, 2)
        machine.transition("Test")
        machine.transition("Benchmark")
        machine.transition("Evaluate")
        with self.assertRaises(StateMachineError):
            machine.transition("Hypothesis")
        machine.transition("Report")

    def test_state_changes_are_traced(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = TaskTrace(Path(tmp))
            machine = TaskStateMachine(trace=trace)
            machine.transition("Plan")
            events = load_events(trace.path)
            self.assertEqual(events[-1]["event"], "state_changed")
            self.assertEqual(events[-1]["from_state"], "Task")
            self.assertEqual(events[-1]["to_state"], "Plan")


if __name__ == "__main__":
    unittest.main()
