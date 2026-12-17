import collections
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from . import generator as gen
from .benchmark import BUILD, JAR, Worker, compile_worker, wire


class GeneratorTests(unittest.TestCase):
    def test_density_boundaries_and_small_boards(self):
        self.assertEqual(gen.mine_counts(25, "easy"), [2])
        self.assertEqual(gen.density_mode(3, 25), "medium")
        self.assertEqual(gen.density_mode(18, 100), "hard")
        self.assertEqual(gen.density_mode(24, 100), "extreme")
        self.assertEqual(gen.density_mode(30, 100), "extreme")

    def test_connectivity_is_four_neighbor(self):
        self.assertFalse(gen.connected({0, 6}, 5, 5))
        self.assertTrue(gen.connected({0, 1, 6}, 5, 5))

    def test_explicit_configuration_and_carving_shortcut(self):
        config = gen.explicit_configuration(8, 8, 10)
        self.assertEqual((config["size"], config["mode"], config["opening"]), ("small", "medium", 0))
        rng = random.Random(7)
        for _ in range(100):
            mask = {i for i in range(100) if rng.random() < .8}
            if not gen.connected(mask, 10, 10):
                continue
            cell = rng.choice(sorted(mask)); mask.remove(cell)
            self.assertEqual(gen.removal_connected(mask, cell, 10, 10), gen.connected(mask, 10, 10))

    def test_mask_validation_rejects_invalid_geometry(self):
        for mask, w, h in (({0, 24}, 5, 5), (set(range(20)), 5, 5), (set(range(100)), 10, 11)):
            with self.assertRaises(AssertionError):
                gen.validate_mask(mask, w, h)

    def test_manifest_balance_replay_and_hash_integrity(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            gen.generate(a, per_stratum=1, placements=2, seed=19)
            gen.generate(b, per_stratum=1, placements=2, seed=19)
            for name in ("configs.jsonl", "games.jsonl", "manifest.json"):
                self.assertEqual(Path(a, name).read_bytes(), Path(b, name).read_bytes())
            meta, configs, games = gen.load_manifest(a)
            self.assertEqual((meta["configs"], meta["games"]), (48, 96))
            groups = collections.Counter((c["size"], c["mode"], c["method"]) for c in configs.values())
            self.assertEqual(len(groups), 48)
            self.assertEqual(set(groups.values()), {1})
            for game in games:
                c = configs[game["config_id"]]
                candidates = sorted(set(c["mask"]) - {c["opening"]})
                self.assertEqual(game["mines"], sorted(random.Random(game["board_seed"]).sample(candidates, c["mine_count"])))
            with Path(a, "games.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaises(AssertionError):
                gen.load_manifest(a)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compile_worker()

    def test_java_clues_and_flood_against_python_reference(self):
        worker = Worker(inspect=True)
        try:
            rng = random.Random(101)
            for method in gen.METHODS:
                for _ in range(12):
                    mask, w, h, _ = gen.make_mask(rng, "small", method)
                    # Reference supports arbitrary generated masks, independent of
                    # whether a particular sample meets the benchmark bounds.
                    opening = min(mask)
                    mines = set(rng.sample(sorted(mask - {opening}), max(1, len(mask)//8)))
                    c = dict(width=w, height=h, mask=sorted(mask), opening=opening)
                    g = dict(mines=sorted(mines), solver_seed=99)
                    values, bits, status = worker.request(c, g, 10).split("\t")
                    counts = gen.clues(mask, mines, w, h)
                    expected = [counts.get(i, -1 if i in mines else -4) for i in range(w*h)]
                    self.assertEqual(list(map(int, values.split(","))), expected)
                    revealed, hit = gen.reveal(mask, mines, w, h, set(), opening)
                    self.assertFalse(hit)
                    self.assertEqual({i for i, v in enumerate(bits) if v == "1"}, revealed)
                    self.assertEqual(status, "win" if revealed == mask - mines else "active")
        finally:
            worker.close()

    def test_rectangular_adapter_matches_original_csp(self):
        # Put original jar first: unchanged BoardPosition is selected. Both
        # versions otherwise use exactly the same masked environment and RNG.
        original = subprocess.Popen(["java", "-cp", f"{JAR}:{BUILD}", "map.MaskedWorker"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, bufsize=1)
        self.assertEqual(original.stdout.readline().strip(), "READY")
        adapted = Worker()
        try:
            for seed in range(30):
                w, h = ((8, 8), (9, 9), (16, 16))[seed % 3]
                mask = list(range(w*h))
                mines = random.Random(seed).sample(mask[1:], round(w*h*.16))
                c = dict(width=w, height=h, opening=0, mask=mask)
                g = dict(mines=mines, solver_seed=seed)
                original.stdin.write(wire(c, g)); original.stdin.flush()
                baseline = original.stdout.readline().strip().split("\t")
                actual = adapted.request(c, g, 10).split("\t")
                self.assertEqual(actual[0], baseline[0])
                self.assertEqual(actual[2:], baseline[2:])
                self.assertIn(actual[0], ("win", "mine_loss"))
                self.assertEqual(actual[3], "0")
        finally:
            adapted.close()
            original.kill(); original.communicate()

    def test_missing_opening_and_timeout_fail_explicitly(self):
        worker = Worker()
        try:
            c = dict(width=5, height=5, opening=0, mask=list(range(1,25)))
            g = dict(mines=[4,5], solver_seed=1)
            self.assertTrue(worker.request(c, g, 10).startswith("error\t"))
            with self.assertRaises(TimeoutError):
                worker.read(.01)
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
