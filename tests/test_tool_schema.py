import unittest

from agent.tool_schema import ToolSpec, validate_inputs

SPEC = ToolSpec("demo", "demo tool", {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "count": {"type": "integer"},
        "ratio": {"type": "number"},
        "flags": {"type": "array"},
    },
    "required": ["path"],
})

FULL = {"path": "a.py", "count": 3, "ratio": 0.5, "flags": ["x"]}


class ToolSchemaTests(unittest.TestCase):
    def test_valid_inputs_are_returned_unchanged(self):
        self.assertEqual(validate_inputs(SPEC, FULL), FULL)

    def test_missing_required_and_unknown_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_inputs(SPEC, {})
        with self.assertRaises(ValueError):
            validate_inputs(SPEC, {"path": "a.py", "extra": 1})

    def test_types_are_strict(self):
        for changes in ({"path": 5}, {"count": "3"}, {"count": True},
                        {"ratio": "0.1"}, {"flags": {}}):
            with self.assertRaises(ValueError):
                validate_inputs(SPEC, FULL | changes)

    def test_inputs_must_be_a_mapping(self):
        with self.assertRaises(ValueError):
            validate_inputs(SPEC, ["a.py"])


if __name__ == "__main__":
    unittest.main()
