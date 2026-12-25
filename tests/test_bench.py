import json
import unittest
from pathlib import Path

from ioa.bench import METRICS, commands, summarize
from ioa.compare import compare


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads(Path("configs/smoke.json").read_text())
        self.rows = [dict(dict.fromkeys(METRICS, n), completed=16, total_output_tokens=512, total_input_tokens=2028)
                     for n in (1, 100, 2)]

    def test_fixed(self):
        server, client = commands(self.c)
        self.assertEqual(commands(self.c), (server, client))
        self.assertEqual(client[client.index("--seed") + 1], "42")
        self.assertIn("--ignore-eos", client)

    def test_bad_configs(self):
        for changes in (dict(output_len=1), dict(input_len=1024), dict(port=70000),
                        dict(concurrency=17), dict(requests=True), dict(repeats=0)):
            with self.assertRaises(ValueError):
                commands(self.c | changes)

    def test_median(self):
        self.assertEqual(summarize(self.c, self.rows), dict.fromkeys(METRICS, 2))

    def test_fixed_workload_checks_per_request_lengths(self):
        inputs = [126] * 15 + [138]
        rows = [dict(row, input_lens=inputs, output_lens=[32] * 16) for row in self.rows]
        self.assertEqual(summarize(self.c, rows, inputs), dict.fromkeys(METRICS, 2))
        with self.assertRaises(ValueError):
            summarize(self.c, rows, [120, 132, *inputs[2:]])

    def test_compare(self):
        meta = dict(config=self.c, gpu="gpu0", server=[], client=[], torch="a", python="b", input_tokens=2028)
        base = meta, self.rows[2]
        self.assertEqual(compare(base, (meta, self.rows[0]))["p95_ttft_ms"], -50)
        with self.assertRaises(ValueError):
            compare(base, (meta | {"gpu": "gpu1"}, self.rows[0]))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            summarize(self.c, self.rows[:-1])
        for changes in (dict(completed=15), dict(failed=1), dict(total_output_tokens=511), dict(total_input_tokens=2048),
                        dict(p95_ttft_ms=float("nan")), dict(output_throughput=0)):
            with self.assertRaises(ValueError):
                summarize(self.c, [self.rows[0] | changes, *self.rows[1:]])


if __name__ == "__main__":
    unittest.main()
