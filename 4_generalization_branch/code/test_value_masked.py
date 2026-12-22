"""Checks for play_value_masked.py: same answers as learned_guessing on rectangles, exact on irregular boards.

  python code/test_value_masked.py        (the network checks need torch and the HRM checkpoint)
"""
import itertools
import json
from pathlib import Path
import random
import signal
import unittest

import numpy as np

import play_value_masked as V

E = V.E
CKPT = V.LG.parent / "checkpoints" / "hrm_medium_onpolicy_5.7M_4090_7.3h.pt"
RECT = dict(id="rect", width=30, height=16, mask=list(range(480)), mine_count=99, opening=0)


def rect_game(seed):
    mines = E.make_board(30, 16, 99, seed)
    return dict(id=str(seed), config_id="rect", solver_seed=seed, mines=[i for i, m in enumerate(mines) if m])


def small_board(rng):
    w, h = rng.randint(4, 6), rng.randint(3, 5)
    mask = sorted(rng.sample(range(w * h), rng.randint(9, min(14, w * h))))
    return dict(id=f"s{rng.random()}", width=w, height=h, mask=mask, mine_count=rng.randint(2, 4), opening=mask[0])


class SolverTests(unittest.TestCase):
    def setUp(self):
        V.start_worker({"rect": RECT}, 60)

    def tearDown(self):
        signal.setitimer(signal.ITIMER_REAL, 0)

    def test_greedy_repeats_the_recorded_expert_games(self):
        won = json.loads((V.LG / "results/results.json").read_text())["per_board"]
        for player in ("greedy", "two_step"):
            n = 100 if player == "greedy" else 25
            ours = [V.run_whole((rect_game(won[player]["first_seed"] + i), player))[0] == "win" for i in range(n)]
            self.assertEqual(ours, [c == "1" for c in won[player]["won"][:n]])

    def test_probabilities_match_brute_force_on_irregular_boards(self):
        rng, checked = random.Random(0), 0
        for _ in range(150):
            c = small_board(rng)
            nb = V.use_board(c)
            layouts = [set(m) for m in itertools.combinations([i for i in c["mask"] if i != c["opening"]], c["mine_count"])]
            mines = V.hidden(c, dict(mines=rng.choice(layouts)))
            nums = V.fresh(c, mines, nb)
            for _ in range(2):                                  # also after a few extra safe cells were opened
                shown = [i for i in c["mask"] if nums[i] >= 0]
                fits = [m for m in layouts if not any(i in m for i in shown)
                        and all(sum(j in m for j in nb[i]) == nums[i] for i in shown)]
                # the solver does not use "the first click is safe" beyond that cell being open
                pos = E.solve(nums, c["width"], c["height"], c["mine_count"])
                for i in range(c["width"] * c["height"]):
                    p = sum(i in m for m in fits) / len(fits) if i in c["mask"] and nums[i] < 0 else -1
                    self.assertAlmostEqual(pos.probs[i], p, places=9)
                checked += 1
                safe = [i for i in c["mask"] if nums[i] < 0 and not mines[i]]
                if not safe:
                    break
                E.open_cell(nums, mines, rng.choice(safe), nb)
        self.assertGreater(checked, 200)


@unittest.skipUnless(CKPT.exists(), "HRM checkpoint not available")
class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(4)
        cls.torch = torch
        cls.net = V.Network(CKPT, V.LG / "results/heads.pt", "cpu", 60_000)
        V.start_worker({"rect": RECT}, 60)

    def test_values_equal_the_original_on_expert_boards(self):
        import learned_guessing as L
        step = V.run_to_guess((rect_game(30_000_000), None, None))
        self.assertEqual(step[0], "guess")
        s = step[1]
        k = min(12, len(s["child"]))
        ours = self.net.value([(s["child"][i], s["pq"][i], s["sc"][i], 99, np.ones((16, 30), bool)) for i in range(k)])
        torch = self.torch
        nums = torch.from_numpy(s["child"][:k].reshape(k, -1).copy())
        back = L.Backbone(str(CKPT), "cpu")
        with torch.no_grad():
            ref = torch.sigmoid(self.net.head(back.features(nums), L.planes(nums, torch.from_numpy(s["pq"][:k].reshape(k, -1).copy())),
                                              torch.from_numpy(s["sc"][:k]))).numpy()
        np.testing.assert_allclose(ours, ref, atol=2e-5)

    def test_padding_does_not_change_an_irregular_board(self):
        rng = random.Random(1)
        c = small_board(rng)
        V.CONFIGS[c["id"]] = c
        while True:
            g = dict(config_id=c["id"], mines=rng.sample(c["mask"][1:], c["mine_count"]))
            status, s, _ = V.run_to_guess((g, None, None))
            if status == "guess":
                break
        mask = np.zeros(c["width"] * c["height"], bool)
        mask[c["mask"]] = True
        mask = mask.reshape(c["height"], c["width"])
        one = (s["child"][0], s["pq"][0], s["sc"][0], c["mine_count"], mask)
        big = (np.full((16, 30), -1, np.int8), np.full((16, 30), 128, np.uint8), s["sc"][0], 99, np.ones((16, 30), bool))
        np.testing.assert_allclose(self.net.value([one])[0], self.net.value([one, big])[0], atol=2e-5)


if __name__ == "__main__":
    unittest.main()
