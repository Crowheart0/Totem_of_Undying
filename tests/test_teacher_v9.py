"""Sequential teacher regressions for natural-start BC demonstrations."""
import unittest

import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot, vectorize
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.privileged import GRID_CELLS, grid_index
from mc_rl.tasks import TASK_INDEX


class TeacherRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.expert = Expert()
        self.mem = EpisodeMemory()
        self.state = snapshot(MockSurviveEnv(seed=0).reset(), self.mem)
        self.state.update(x=0.5, y=64.0, z=0.5, yaw=0.0, pitch=0.0)
        self.mem.observe(self.state)

    def blocked_steps(self, count):
        actions = []
        for _ in range(count):
            self.state.update(place_fails=self.mem.place_table_fails, stuck=self.mem.stuck,
                              no_progress=self.mem.no_progress)
            action = self.expert.craft_chain(self.state, want_tools=True, sword_first=True)
            self.assertTrue(action_mask(self.state)[MACRO_INDEX[action]])
            actions.append(action)
            if action == "place_table":
                self.mem.record_place_table_fail()
            if action == "turn_right_big":
                self.state["yaw"] += 60
            self.mem.observe(self.state, macro=action)
        return actions

    def test_blocked_back_resumes_placement(self):
        self.state.update(crafting_table=1, planks=5, stick=4)
        self.assertEqual(self.blocked_steps(6), ["place_table", "place_table", "back", "back",
                                                "turn_right_big", "place_table"])

    def test_failed_nearby_craft_repositions(self):
        for sword, macro in [(0, "craft_sword"), (1, "craft_pickaxe")]:
            with self.subTest(macro=macro):
                self.mem = EpisodeMemory()
                self.state.update(table_near=1, planks=5, stick=4, wooden_sword=sword,
                                  hand="wooden_sword" if sword else "air")
                self.mem.observe(self.state)
                self.assertEqual(self.blocked_steps(10), [macro] * 6 + ["back", "back",
                                                                       "turn_right_big", macro])

    def test_ray_first_chop_resets_on_gain(self):
        priv = {"ray": {"hit": "block", "type": "log", "distance": 1.5}}
        for logs in (0, 1):
            self.state["log"] = logs
            for _ in range(6):
                self.assertEqual(self.expert.chop_toward(self.state, priv), "chop")
        self.assertEqual(self.expert.chop_toward(self.state, priv), "turn_right_big")

    def test_hard_hazards_never_cool_down(self):
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        self.expert.avoid_cooldown = 8
        for code in (7, 8, 1):
            grid[grid_index(0, -1, 1)] = code
            for _ in range(20):
                self.assertTrue(self.expert._should_avoid_ahead(self.state, {"grid": grid}))

    def test_near_meat_keeps_downward_gaze(self):
        self.state.update(hand="wooden_sword", wooden_sword=1, pitch=45)
        priv = {"entities": [{"name": "beef", "dx": 0, "dy": 0, "dz": 1.5}]}
        self.assertEqual(self.expert.hunt(self.state, priv), "forward")

    def test_craft_alignment_stops_before_recipe_diverges(self):
        from mc_rl.imitation import survive_align_eligible
        rows = [(1, 0, "craft", "chop"), (1, 8, "craft", "craft_table"),
                (1, 8, "tools", "craft_planks")]
        vec = np.stack([vectorize(dict(self.state, log=n, planks=p), TASK_INDEX[t])
                        for n, p, t, _ in rows])
        labels = np.array([MACRO_INDEX[a] for _, _, _, a in rows])
        self.assertEqual(survive_align_eligible(vec, labels).tolist(), [True, False, True])

    def test_augmented_failed_placement_matches_teacher(self):
        import torch
        from mc_rl.imitation import _augment_scarce_skills
        for stuck, progress, expected in [(0, 0, "back"), (2, 0, "turn_right_big"),
                                          (0, 6, "turn_right_big")]:
            self.state.update(crafting_table=1, stuck=stuck, no_progress=progress)
            vec = vectorize(self.state, TASK_INDEX["tools"])
            obs = {"vec": torch.tensor(vec).repeat(256, 1),
                   "mask": torch.tensor(action_mask(self.state)).repeat(256, 1)}
            labels = np.full(256, MACRO_INDEX["place_table"])
            result = _augment_scarce_skills(obs, labels, np.random.default_rng(42), "cpu")
            retry = np.isclose(obs["vec"][:, 69].numpy(), 2 / 3)
            self.assertTrue(retry.any())
            self.assertTrue(np.all(result[retry] == MACRO_INDEX[expected]))

    def test_dark_cave_below_spawn_climbs_instead_of_jumping_into_wall(self):
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        grid[grid_index(0, 1, 1)] = 5
        grid[grid_index(-1, 0, 1)] = 4
        self.state.update(dy=-18, sky=0, air=300, y=46)
        priv = {"grid": grid}
        self.assertEqual(self.expert.go_home(self.state, self.mem, priv), "turn_right_big")
        self.state["yaw"] = 60
        self.assertEqual(self.expert.go_home(self.state, self.mem, priv), "forward_jump")
        self.state["stuck"] = 3
        self.assertEqual(self.expert.go_home(self.state, self.mem, priv), "turn_right_big")
        self.state["air"] = 220
        self.assertEqual(self.expert.go_home(self.state, self.mem, priv), "forward_jump")

    def test_drop_near_end_of_forward_stride(self):
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        grid[grid_index(0, -1, 1)] = 4
        self.assertTrue(self.expert._hazard_ahead(self.state, {"grid": grid}))

    def test_rotation_changes_scan_without_disabling_avoidance(self):
        from mc_rl.tasks import get_task
        self.expert.reset(get_task("wood"))
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        priv = {"grid": grid, "entities": [], "logs": []}
        actions = []
        for _ in range(12):
            action = self.expert.act(self.state, priv, self.mem, None)
            actions.append(action)
            self.mem.last_macro = action
            self.state["yaw"] += 60 if action == "turn_right_big" else 15
        self.assertEqual(actions, ["turn_right_big"] * 6 + ["turn_right"] * 6)
        grid[:] = 1
        for x in range(-3, 4):
            for z in range(-3, 4):
                grid[grid_index(x, -1, z)] = 4
        self.state["no_progress"] = 8
        self.assertEqual(self.expert.act(self.state, priv, self.mem, None), "forward")

    def test_hunt_avoids_clearing_foliage_without_a_target(self):
        self.state.update(hand="wooden_sword", wooden_sword=1, stuck=2)
        priv = {"ray": {"hit": "block", "type": "leaves", "distance": 1.2}}
        self.assertEqual(self.expert.hunt(self.state, priv), "turn_right_big")

    def test_revisiting_same_walk_pose_changes_heading(self):
        from mc_rl.tasks import get_task
        self.expert.reset(get_task("wood"))
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for z in range(-3, 4):
            grid[grid_index(0, -1, z)] = 4
        priv = {"grid": grid, "logs": [], "entities": []}
        self.state["sky"] = 1
        actions = []
        for z in (0.5, 1.0, 0.5, 1.0, 0.5):
            self.state["z"] = z
            actions.append(self.expert.act(self.state, priv, self.mem, None))
        self.assertEqual(actions, ["forward"] * 4 + ["turn_right"])
        self.expert.reset(get_task("wood"))
        self.assertEqual(self.expert.act(self.state, priv, self.mem, None), "forward")

    def test_return_home_blocked_at_moderate_depth(self):
        self.state.update(x=0.5, z=-26.5, dy=-7, sky=0, stuck=4, no_progress=0)
        self.assertEqual(self.expert.go_home(self.state, self.mem), "turn_right_big")
        self.mem.last_macro = "turn_right_big"
        self.mem.decisions += 1
        self.state.update(yaw=60, stuck=0)
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        grid[grid_index(-1, -1, 1)] = 4
        self.assertEqual(self.expert.go_home(self.state, self.mem, {"grid": grid}), "forward_jump")
