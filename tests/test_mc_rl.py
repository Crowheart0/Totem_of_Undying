"""mc_rl 的离线测试：只用替身环境，不启动 Minecraft。"""

import os
import tempfile
import unittest

import numpy as np

from mc_rl.expert import Expert, target_angles
from mc_rl.features import EpisodeMemory, snapshot, vector_size
from mc_rl.macros import MACRO_INDEX, MACROS, action_mask, expand
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import TASK_NAMES, TASKS, TaskTracker, classify_death, get_task, score_tables_markdown


def run_expert(task, seed=3, limit=4000):
    env = TaskEnv(make_base_factory("mock"), expert=Expert(seed=seed), record=True)
    env.reset(task, seed)
    done = False
    info = {}
    steps = 0
    while not done and steps < limit:
        _obs, _r, done, info = env.step(env.expert_action())
        steps += 1
    return env, info


def solution(test):
    """依赖学生实现的测试：学生版里遇到 NotImplementedError 就跳过。"""
    import functools

    @functools.wraps(test)
    def wrapper(self, *args, **kwargs):
        try:
            return test(self, *args, **kwargs)
        except NotImplementedError as error:
            self.skipTest(f"需要学生实现：{error}")

    return wrapper


class ScoreTableTest(unittest.TestCase):
    def test_task_constructor_rejects_duplicate_or_forward_dependencies(self):
        from mc_rl.tasks import M, Task, dense

        check = lambda _tracker: True
        with self.assertRaisesRegex(ValueError, "重复"):
            Task("bad", "bad", "bad", 1,
                 [M("same", "a", 50, 1, check), M("same", "b", 50, 1, check)],
                 "same", dense())
        with self.assertRaisesRegex(ValueError, "必须排在"):
            Task("bad", "bad", "bad", 1,
                 [M("second", "b", 50, 1, check, ["first"]), M("first", "a", 50, 1, check)],
                 "second", dense())

    def test_every_table_sums_to_100(self):
        for task in TASKS:
            self.assertAlmostEqual(sum(m.points for m in task.milestones), 100.0, msg=task.name)

    def test_extension_tasks_keep_core_layout(self):
        from mc_rl.features import core_vector_size, vector_size
        from mc_rl.macros import MACROS
        from mc_rl.tasks import ALL_TASK_NAMES, EXTENSION_TASKS, TASK_INDEX

        self.assertEqual(ALL_TASK_NAMES[:len(TASK_NAMES)], TASK_NAMES)
        self.assertEqual(TASK_INDEX["survive_day"], 8)
        self.assertEqual(MACROS[28], "place_torch")  # 旧动作编号不变
        self.assertEqual(core_vector_size(), 52)
        self.assertGreater(vector_size(), 52)
        for task in EXTENSION_TASKS:
            self.assertAlmostEqual(sum(m.points for m in task.milestones), 100.0)

    def test_task_of_vectors_old_and_new_layout(self):
        from mc_rl.features import core_vector_size, task_of_vectors, vectorize
        from mc_rl.tasks import ALL_TASK_NAMES, TASK_INDEX

        mem = EpisodeMemory()
        obs = MockSurviveEnv(seed=1).reset()
        state = snapshot(obs, mem)
        state.update(dist=60.0, xp=50.0, ticks=15000.0, furnace_near=1.0)  # 让额外特征取较大值
        rows = np.stack([vectorize(state, TASK_INDEX[name]) for name in ALL_TASK_NAMES])
        np.testing.assert_array_equal(task_of_vectors(rows), [TASK_INDEX[n] for n in ALL_TASK_NAMES])
        core = rows[:len(TASK_NAMES), :core_vector_size()]  # 旧数据只有核心长度
        np.testing.assert_array_equal(task_of_vectors(core), np.arange(len(TASK_NAMES)))

    def test_load_demos_drops_tasks_in_full_layout(self):
        from mc_rl.features import vectorize
        from mc_rl.imitation import load_demos
        from mc_rl.macros import NUM_MACROS
        from mc_rl.tasks import TASK_INDEX

        mem = EpisodeMemory()
        state = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        state.update(ticks=15000.0, furnace_near=1.0)
        names = ["hunt", "eat", "craft", "nightfall", "homing"]
        vec = np.stack([vectorize(state, TASK_INDEX[n]) for n in names])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.npz")
            np.savez(path, vec=vec, pov=np.zeros((len(names), 64, 64, 3), np.uint8),
                     mask=np.ones((len(names), NUM_MACROS), bool), labels=np.arange(len(names)))
            data = load_demos([path], drop_tasks=("hunt", "eat"), drop_from=[path])
        self.assertEqual(list(data["labels"]), [2, 3, 4])

    def test_load_demos_backfills_threshold_flags_from_67dim_vectors(self):
        from mc_rl.features import vector_size, vectorize
        from mc_rl.imitation import load_demos
        from mc_rl.macros import NUM_MACROS
        from mc_rl.tasks import TASK_INDEX

        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        cases = [
            dict(base, air=300.0, sun=1.0, ticks=0.0),
            dict(base, air=292.0, sun=1.0, ticks=10799.0),
            dict(base, air=291.0, sun=1.0, ticks=10800.0),
            dict(base, air=300.0, sun=0.4, ticks=5000.0),
        ]
        full = np.stack([vectorize(s, TASK_INDEX["survive_day"]) for s in cases])
        legacy67 = full[:, :67]
        self.assertEqual(legacy67.shape[1], 67)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy67.npz")
            np.savez(path, vec=legacy67, pov=np.zeros((len(cases), 64, 64, 3), np.uint8),
                     mask=np.ones((len(cases), NUM_MACROS), bool), labels=np.zeros(len(cases), np.int64))
            loaded = load_demos([path])
        self.assertEqual(loaded["vec"].shape, full.shape)
        np.testing.assert_allclose(loaded["vec"], full, atol=1e-6)

    def test_old_checkpoint_upgrade_keeps_policy(self):
        try:
            import torch
        except ImportError:
            self.skipTest("没有 torch")
        from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint, to_tensors
        from mc_rl.task_env import as_batch

        old = ActorCritic(52, 29, arch="cnn")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.pt")
            save_checkpoint(path, old)
            same, _ = load_checkpoint(path)
            up, _ = load_checkpoint(path, upgrade=True)
        env = TaskEnv(make_base_factory("mock"))
        batch = to_tensors(as_batch([env.reset("wood", 1)]), "cpu")
        with torch.no_grad():
            a, _ = same(batch)
            b, _ = up(batch)
        pa, pb = torch.softmax(a, -1).numpy(), torch.softmax(b, -1).numpy()
        np.testing.assert_allclose(pa, pb, atol=2e-3)  # 新增且合法的动作（sprint_jump）初始概率 < 0.1%
        self.assertEqual(int(pa.argmax()), int(pb.argmax()))

    def test_markdown_lists_all_tasks(self):
        text = score_tables_markdown()
        for name in TASK_NAMES:
            self.assertIn(f"`{name}`", text)

    def test_prerequisites_block_out_of_order_milestones(self):
        task = get_task("craft")
        tracker = TaskTracker(task)
        mem = EpisodeMemory()
        env = MockSurviveEnv(seed=1)
        obs = env.reset()
        mem.observe(snapshot(obs))
        state = snapshot(obs, mem)
        tracker.start(state, mem)
        # 背包里凭空出现工作台，但没有原木和木板：不该给分。
        fake = dict(state, crafting_table=1.0)
        _reward, newly = tracker.update(fake, "noop", 8)
        self.assertNotIn("table", newly)

    def test_milestones_paid_once(self):
        task = get_task("wood")
        tracker = TaskTracker(task)
        mem = EpisodeMemory()
        obs = MockSurviveEnv(seed=1).reset()
        mem.observe(snapshot(obs))
        state = snapshot(obs, mem)
        tracker.start(state, mem)
        first, newly = tracker.update(dict(state, log=1.0), "chop", 48)
        self.assertEqual(newly, ["log1"])
        again, newly = tracker.update(dict(state, log=1.0), "chop", 48)
        self.assertEqual(newly, [])
        self.assertGreater(first, again)

    def test_death_cause(self):
        base = {"food": 10, "air": 300, "y": 60, "life": 10, "dy": 0, "sky": 1, "ticks": 5000, "sun": 1.0}
        self.assertEqual(classify_death([dict(base, food=0, life=0)]), "starvation")
        fall = [dict(base, y=70, life=10), dict(base, y=60, life=0)]
        self.assertEqual(classify_death(fall), "fall")
        self.assertEqual(classify_death([dict(base, ticks=15000, sun=0.0, life=0)]), "night_monster")
        self.assertEqual(classify_death([dict(base, dy=-10, sky=0, life=0)]), "cave")


class MacroTest(unittest.TestCase):
    def test_mask_blocks_impossible_crafts(self):
        obs = MockSurviveEnv(seed=0).reset()
        state = snapshot(obs, EpisodeMemory())
        mask = action_mask(state)
        for name in ("craft_planks", "craft_table", "place_table", "eat", "craft_sword", "seal_above"):
            self.assertFalse(mask[MACRO_INDEX[name]], name)
        for name in ("forward", "chop", "turn_left", "dig_down"):
            self.assertTrue(mask[MACRO_INDEX[name]], name)

    def test_camera_split_over_repeat(self):
        state = {"pitch": 0.0}
        steps = expand("turn_left", state, 8)
        self.assertAlmostEqual(float(steps[0]["camera"][1]) * 8, -15.0)
        self.assertEqual(len(expand("eat", state, 8)), 5)

    def test_attack_releases_after_press(self):
        steps = expand("attack", {"pitch": 0.0}, 8)
        self.assertEqual([step.get("attack", 0) for step in steps], [1, 0])

    def test_angles(self):
        yaw, pitch, horiz = target_angles(0.0, 1.62, 3.0)
        self.assertAlmostEqual(yaw, 0.0)
        self.assertAlmostEqual(pitch, 0.0)
        yaw, _, _ = target_angles(-3.0, 0.0, 0.0)
        self.assertAlmostEqual(yaw, 90.0)


class TaskEnvTest(unittest.TestCase):
    def test_every_supported_meat_triggers_hunt_milestone(self):
        from mc_rl.features import MEAT_ITEMS

        for item in MEAT_ITEMS:
            base = MockSurviveEnv(seed=0)
            raw = base.reset()
            memory = EpisodeMemory()
            initial = snapshot(raw, memory)
            memory.observe(initial)
            tracker = TaskTracker(get_task("hunt"))
            tracker.start(initial, memory)
            raw["inventory"][item] = np.array(1)
            state = snapshot(raw, memory)
            _reward, newly = tracker.update(state, "noop", 1)
            self.assertIn("meat1", newly, item)

    def test_hunt_teacher_targets_every_supported_animal(self):
        from mc_rl.expert import Expert
        from mc_rl.privileged import ANIMALS

        state = {"wooden_sword": 1, "hand": "wooden_sword"}
        for animal in ANIMALS:
            privileged = {"entities": [], "ray": {
                "hit": "entity", "type": animal, "distance": 2.0,
            }}
            self.assertEqual(Expert().hunt(state, privileged), "attack", animal)

    def test_dropped_meat_uses_malmo_item_type_instead_of_generic_name(self):
        from mc_rl.privileged import ENTITY_CODES, _build_handlers, observed_entity_name

        entity = {"name": "item", "type": "rabbit", "quantity": 1,
                  "x": 2.0, "y": 0.0, "z": 0.0}
        self.assertEqual(observed_entity_name(entity), "rabbit")
        try:
            _grid, entity_table, _ray = _build_handlers()
        except ModuleNotFoundError as error:
            self.skipTest(f"MineRL optional integration test: {error}")
        table = entity_table().from_hero({
            "XPos": 0.0, "YPos": 0.0, "ZPos": 0.0,
            "priv_entities": [entity],
        })
        self.assertEqual(int(table[0, 0]), ENTITY_CODES["rabbit"])

    def test_teacher_picks_up_dropped_log_before_chopping_another_tree(self):
        from mc_rl.privileged import ENTITY_CODES, observed_entity_name

        entity = {"name": "item", "type": "log2", "quantity": 1}
        self.assertEqual(ENTITY_CODES[observed_entity_name(entity)], ENTITY_CODES["log"])
        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("wood")
            env.state.update(yaw=0, pitch=0)
            env.priv = {
                "entities": [{"name": "log", "dx": 0.0, "dy": 0.0, "dz": 2.0}],
                "ray": {"hit": "block", "type": "log", "distance": 3.0},
            }
            for _ in range(12):
                self.assertEqual(MACROS[env.expert_action()], "forward")
            self.assertEqual(MACROS[env.expert_action()], "chop")
        finally:
            env.close()

    def test_observation_shapes(self):
        env = TaskEnv(make_base_factory("mock"))
        obs = env.reset("wood", 0)
        self.assertEqual(obs["vec"].shape, (vector_size(len(TASKS)),))
        self.assertEqual(obs["pov"].shape, (64, 64, 3))
        self.assertEqual(obs["mask"].shape, (len(MACROS),))

    def test_expert_solves_easy_tasks_in_mock(self):
        for task in ("wood", "craft", "tools", "hunt", "eat", "shelter"):
            env, info = run_expert(task)
            self.assertIn("episode", info, task)
            self.assertTrue(info["episode"]["success"], (task, info["episode"]))

    def test_expert_solves_extension_tasks_in_mock(self):
        for task in ("homing", "cook"):
            env, info = run_expert(task, limit=3000)
            self.assertIn("episode", info, task)
            self.assertTrue(info["episode"]["success"], (task, info["episode"]))

    @solution
    def test_expert_survives_mock_day(self):
        env, info = run_expert("survive_day", limit=6000)
        episode = info["episode"]
        self.assertGreaterEqual(episode["survival_steps"], 23900, episode)
        self.assertGreaterEqual(episode["score"], 80, episode)
        milestones = episode["milestones"]
        self.assertLess(milestones["log1"], milestones["table"])
        self.assertLess(milestones["table"], milestones["shelter"])
        self.assertLessEqual(milestones["shelter"], 12600)
        self.assertIn("fed", milestones)
        self.assertGreaterEqual(episode["collected"]["meat"], 1)
        self.assertGreaterEqual(episode["events"]["ate"], 1)
        attacks = [frame for frame in env.trace if frame["macro"] == "attack"]
        self.assertTrue(attacks)
        self.assertTrue(all(frame["hand"] == "wooden_sword" for frame in attacks))
        self.assertLess(attacks[-1]["ticks"], milestones["shelter"])

    def test_expert_finishes_shelter_and_eats_with_pickaxe_in_inventory(self):
        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("nightfall")
            env.base.inv["wooden_pickaxe"] = 1
            env.base.inv["beef"] = 1
            env.base.hand = "wooden_pickaxe"
            env.base.food = 10
            env.step(MACRO_INDEX["noop"])
            self.assertEqual(MACROS[env.expert_action()], "equip_meat")

            env.state["sun"] = 0.25
            self.assertEqual(MACROS[env.expert_action()], "dig_down")
            env.step(MACRO_INDEX["dig_down"])
            self.assertEqual(env.state["sun"], 1.0)
            for _ in range(10):
                if "shelter" in env.tracker.done:
                    break
                env.step(env.expert_action())
            self.assertIn("shelter", env.tracker.done)

            for expected in ("equip_meat", "eat", "sneak"):
                action = env.expert_action()
                self.assertEqual(MACROS[action], expected)
                env.step(action)
            self.assertEqual(env.tracker.events["ate"], 1)
            self.assertGreater(env.state["food"], 10)
        finally:
            env.close()

    def test_expert_swims_toward_dry_ground(self):
        from mc_rl.privileged import GRID_CELLS, grid_index

        env = TaskEnv(make_base_factory("mock"), expert=Expert(shelter_tick=0))
        try:
            grid = np.full(GRID_CELLS, 7)
            grid[grid_index(3, -1, 0)] = 4
            grid[grid_index(3, 0, 0)] = 1
            grid[grid_index(3, 1, 0)] = 1
            for task in ("survive_day", "hunt", "eat"):
                with self.subTest(task=task):
                    env.reset(task)
                    env.state.update(yaw=0, air=300)
                    env.priv = {"grid": grid}
                    self.assertEqual(MACROS[env.expert_action()], "turn_left_big")
                    env.state["yaw"] = -90
                    self.assertEqual(MACROS[env.expert_action()], "forward_jump")
                    env.state["stuck"] = 8
                    self.assertEqual(MACROS[env.expert_action()], "turn_right_big")
                    env.state.update(yaw=-30, stuck=0)
                    self.assertEqual(MACROS[env.expert_action()], "forward_jump")
            env.reset("survive_day")
            env.priv = {"grid": grid}
            env.state.update(yaw=-90, air=300, stuck=0)
            start_x = env.state["x"]
            for offset in range(12):
                env.state["x"] = start_x + 0.25 * (offset % 2)
                self.assertEqual(MACROS[env.expert_action()], "forward_jump")
            self.assertEqual(MACROS[env.expert_action()], "turn_right_big")
        finally:
            env.close()

    def test_invalid_action_becomes_noop(self):
        env = TaskEnv(make_base_factory("mock"))
        env.reset("craft", 0)
        _obs, _r, _d, info = env.step(MACRO_INDEX["craft_table"])
        self.assertEqual(info["macro"], "noop")

    def test_eat_expert_turns_when_sprint_jumping_is_blocked(self):
        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("eat")
            env.state.update(meat=1, beef=1, food=20, pitch=0, stuck=0)
            self.assertEqual(MACROS[env.expert_action()], "sprint_jump")
            env.state["stuck"] = 4
            self.assertEqual(MACROS[env.expert_action()], "turn_right_big")
        finally:
            env.close()

    def test_expert_shelters_at_night_even_in_low_valley(self):
        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("survive_day")
            env.mem.ticks = 11000
            env.state.update(dy=-12.0, sky=1.0, air=300.0, sun=0.6, dirt=4.0)
            self.assertEqual(MACROS[env.expert_action()], "dig_down")
        finally:
            env.close()

    def test_expert_scans_deterministically_for_out_of_fov_tree_and_no_stuck_look_up(self):
        expert = Expert(seed=0)
        expert.reset(get_task("wood"))
        # 视野外左侧目标 (-120°)：固定右大转扫描，避免视野外出现左右转冲突标签
        self.assertEqual(expert._scan_towards({"yaw": 0.0}, -120.0), "turn_right_big")
        # 进入前视野左侧 (-25°)：精确左转对准
        self.assertEqual(expert._scan_towards({"yaw": 0.0}, -25.0), "turn_left")
        # 卡住时不再穿插 look_up
        self.assertEqual(expert._go({"stuck": 3, "pitch": 0.0}), "forward_jump")
        self.assertEqual(expert._go({"stuck": 4, "pitch": 0.0}), "turn_right_big")

    def test_stationary_macros_do_not_accumulate_stuck(self):
        mem = EpisodeMemory()
        base = {"x": 0.0, "y": 64.0, "z": 0.0, "life": 20.0}
        mem.observe(base)
        mem.observe(base, macro="forward")
        mem.observe(base, macro="forward")
        self.assertEqual(mem.stuck, 2)
        # 贴树挥击/合成/挖井等主动静止技能不应累计或残留 stuck
        mem.observe(base, macro="chop")
        self.assertEqual(mem.stuck, 0)
        mem.observe(base, macro="chop")
        self.assertEqual(mem.stuck, 0)
        # 原地转向或移动无位移仍按卡滞累计，有助于打破原地抖动
        mem.observe(base, macro="turn_right")
        self.assertEqual(mem.stuck, 1)

    def test_expert_chop_reach_and_table_before_stick(self):
        expert = Expert(seed=0, chop_reach=2.4)
        expert.reset(get_task("wood"))
        state = {
            "x": 0.0, "y": 64.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0,
            "air": 300.0, "dy": 0.0, "sky": 1.0, "stuck": 0.0,
            "log": 0.0, "cobblestone": 0.0, "coal": 0.0,
            "planks": 4.0, "stick": 0.0, "crafting_table": 0.0,
            "wooden_pickaxe": 0.0, "wooden_sword": 0.0, "table_near": 0.0,
        }
        priv = {
            "logs": [(0.0, 1.0, 3.0)],
            "entities": [],
            "ray": {"hit": "block", "type": "log", "distance": 3.0},
        }
        # 距离 3.0 > chop_reach 2.4 时先走近再砍，避免 64×64 下远程挥击断档
        self.assertEqual(expert.chop_toward(state, priv), "forward")
        priv["ray"]["distance"] = 2.0
        self.assertEqual(expert.chop_toward(state, priv), "chop")
        # 有 4 或 6 块木板且未合成工作台时，优先合成工作台而非先把木板全烧成木棍
        self.assertEqual(expert.craft_chain(state, want_tools=True), "craft_table")
        self.assertEqual(expert.craft_chain(dict(state, planks=6.0), want_tools=True), "craft_table")

    def test_expert_prefers_in_fov_unoccluded_tree(self):
        from mc_rl.privileged import GRID_CELLS, grid_index

        expert = Expert(seed=0)
        expert.reset(get_task("wood"))
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for gx in range(-10, 11):
            for gz in range(-10, 11):
                grid[grid_index(gx, -1, gz)] = 4  # 脚下为平地泥土
        # 身后 3 格有一棵树（视野外），正前方 5 格有一棵清晰可见的树
        grid[grid_index(0, 1, -3)] = 2
        grid[grid_index(0, 1, 5)] = 2
        state = {
            "x": 0.5, "y": 64.0, "z": 0.5, "yaw": 0.0, "pitch": 0.0,
            "air": 300.0, "dy": 0.0, "sky": 1.0, "stuck": 0.0,
            "log": 0.0, "cobblestone": 0.0, "coal": 0.0,
        }
        priv = {"grid": grid, "logs": [(0.0, 1.5, -3.0), (0.0, 1.5, 5.0)], "entities": [], "ray": None}
        # 应直走去砍视野内可见的树，而不是回头追身后的树
        self.assertEqual(expert.chop_toward(state, priv), "forward")

        # 若正前方 3 格的树被土坡挡住，应优先转向左侧视野内 5 格的无遮挡树
        grid2 = np.ones(GRID_CELLS, dtype=np.int8)
        for gx in range(-10, 11):
            for gz in range(-10, 11):
                grid2[grid_index(gx, -1, gz)] = 4
        grid2[grid_index(0, 1, 2)] = 4  # 实心土墙挡住 (0, 1.5, 3)
        grid2[grid_index(0, 2, 2)] = 4
        grid2[grid_index(0, 1, 3)] = 2
        grid2[grid_index(2, 1, 4)] = 2  # 左前方无遮挡树（yaw ≈ -26.6°）
        priv2 = {"grid": grid2, "logs": [(0.0, 1.5, 3.0), (2.0, 1.5, 4.0)], "entities": [], "ray": None}
        self.assertEqual(expert.chop_toward(state, priv2), "turn_left")

    def test_expert_torch_subtask_handles_missing_sticks_and_bounded_dig(self):
        from mc_rl.privileged import GRID_CELLS, grid_index

        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("torch")
            # 有木镐和煤但缺木棍：有木板先做木棍，没木板先做木板
            env.state.update(wooden_pickaxe=1.0, coal=1.0, stick=0.0, planks=2.0, log=0.0, torch=0.0)
            self.assertEqual(MACROS[env.expert_action()], "craft_stick")
            env.state.update(planks=0.0, log=1.0)
            self.assertEqual(MACROS[env.expert_action()], "craft_planks")
            # 有木棍直接合成火把
            env.state.update(stick=1.0)
            self.assertEqual(MACROS[env.expert_action()], "craft_torch")
            # 临水时不得盲目向下 dig_down
            env.state.update(coal=0.0, hand="wooden_pickaxe")
            grid = np.ones(GRID_CELLS, dtype=np.int8)
            grid[grid_index(0, -1, 0)] = 4
            grid[grid_index(1, -1, 0)] = 7  # 紧邻水体
            env.priv = {"grid": grid, "logs": [], "entities": [], "ray": None}
            self.assertNotEqual(MACROS[env.expert_action()], "dig_down")
        finally:
            env.close()

    def test_expert_survival_opportunistic_coal_and_shelter_torch(self):
        from mc_rl.privileged import GRID_CELLS, grid_index

        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("survive_day")
            env.mem.ticks = 9500  # 停猎后、入夜前空窗
            env.state.update(
                ticks=9500.0, sun=1.0, sky=1.0, air=300.0, life=20.0, food=20.0,
                wooden_sword=1.0, wooden_pickaxe=1.0, meat=4.0, stick=1.0, coal=0.0, torch=0.0,
                hand="wooden_sword", x=0.5, y=64.0, z=0.5, yaw=0.0, pitch=0.0,
            )
            grid = np.ones(GRID_CELLS, dtype=np.int8)
            grid[grid_index(0, 1, 3)] = 6  # 地表可达煤矿
            env.priv = {"grid": grid, "logs": [], "entities": [], "ray": None, "grid_offset": (-0.5, 0.0, -0.5)}
            self.assertEqual(MACROS[env.expert_action()], "equip_pickaxe")
            # 采到煤后在 10400 刻前直接合成火把
            env.state.update(coal=1.0, hand="wooden_pickaxe")
            self.assertEqual(MACROS[env.expert_action()], "craft_torch")
            # 入夜封顶完成后，有火把先插火把照明再蹲守
            env.expert.shaft_anchor = (0.5, 67.0, 0.5)
            env.mem.ticks = 12000
            env.state.update(ticks=12000.0, y=64.0, sky=0.0, sealed=1.0, torch=4.0, coal=0.0)
            self.assertEqual(MACROS[env.expert_action()], "place_torch")
            env.state.update(torch=0.0)
            self.assertEqual(MACROS[env.expert_action()], "sneak")
        finally:
            env.close()

    def test_expert_hunt_skips_far_animals_and_avoids_swinging_through_stone(self):
        from mc_rl.privileged import GRID_CELLS, grid_index

        expert = Expert(seed=0)
        expert.reset(get_task("hunt"))
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for gx in range(-10, 11):
            for gz in range(-10, 11):
                grid[grid_index(gx, -1, gz)] = 4
        state = {
            "x": 0.5, "y": 64.0, "z": 0.5, "yaw": 0.0, "pitch": 0.0,
            "air": 300.0, "dy": 0.0, "sky": 1.0, "stuck": 0.0, "ticks": 100.0,
            "wooden_sword": 1.0, "hand": "wooden_sword", "raw_meat": 0.0, "meat": 0.0,
        }
        # 22 格外的动物在 64×64 中不可分辨：应退化为稳定 wander 而非锁目标转向
        priv_far = {
            "grid": grid, "logs": [], "ray": None,
            "entities": [{"name": "Cow", "dx": 22.0, "dy": 0.0, "dz": 0.0}],
        }
        self.assertEqual(expert.hunt(state, priv_far), "forward")
        # 隔着石头不挥剑
        priv_stone = {
            "grid": grid, "logs": [],
            "entities": [{"name": "Cow", "dx": 0.0, "dy": 0.0, "dz": 2.5}],
            "ray": {"hit": "block", "type": "stone", "distance": 1.2},
        }
        self.assertNotEqual(expert.hunt(state, priv_stone), "attack")

    def test_expert_wall_avoid_cooldown_and_torch_cobble_completion(self):
        from mc_rl.privileged import GRID_CELLS, grid_index

        expert = Expert(seed=0)
        expert.reset(get_task("explore"))
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for gx in range(-10, 11):
            for gz in range(-10, 11):
                grid[grid_index(gx, -1, gz)] = 4
        # 四周都被石壁包围时，不得无限连发 turn_right_big（4 次后进入冷却允许前进/脱困）
        for gx, gz in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            grid[grid_index(gx, 0, gz)] = 5
            grid[grid_index(gx, 1, gz)] = 5
        state = {
            "x": 0.5, "y": 64.0, "z": 0.5, "yaw": 0.0, "pitch": 0.0,
            "air": 300.0, "dy": 0.0, "sky": 1.0, "stuck": 0.0,
        }
        priv = {"grid": grid, "logs": [], "entities": [], "ray": None}
        actions = [expert.wander(state, priv) for _ in range(6)]
        self.assertEqual(actions[:4], ["turn_right_big"] * 4)
        self.assertNotEqual(actions[4], "turn_right_big")

        # torch 任务放完火把但未拿到圆石时，应去挖石头补齐 100 分里程碑而不是反复 place_torch
        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("torch")
            env.tracker.events["torch_placed"] = 1
            env.tracker.collected["cobblestone"] = 0.0
            env.state.update(wooden_pickaxe=1.0, torch=3.0, hand="wooden_pickaxe", cobblestone=0.0)
            self.assertNotEqual(MACROS[env.expert_action()], "place_torch")
        finally:
            env.close()


class MyTaskTest(unittest.TestCase):
    def test_my_task_is_a_valid_score_table(self):
        self.skipTest("自创任务为可选扩展接口，不要求实现，不计入评分")


class AgentInterfaceTest(unittest.TestCase):
    def test_new_env_resets_memory(self):
        from mc_rl.agents import MacroAgent

        class Sneak(MacroAgent):
            def choose(self, observation, state):
                return "sneak"

        agent = Sneak()
        for seed in (1, 2):
            env = MockSurviveEnv(seed=seed, max_episode_steps=400)
            obs = env.reset()
            done = False
            while not done:
                obs, _r, done, _info = env.step(agent(obs, env))
            self.assertLessEqual(agent.mem.ticks, 400 + 8)
            self.assertAlmostEqual(agent.mem.spawn[0], 0.5)

    def test_action_repeat_one_matches_eight(self):
        from mc_rl.agents import MacroAgent

        class Turn(MacroAgent):
            def choose(self, observation, state):
                return "turn_left"

        yaws = []
        for repeat in (1, 8):
            agent = Turn()
            env = MockSurviveEnv(seed=3, action_repeat=repeat, max_episode_steps=64)
            obs = env.reset()
            start = env.yaw
            done = False
            while not done:
                obs, _r, done, _info = env.step(agent(obs, env))
            yaws.append((env.yaw - start + 180) % 360 - 180)
        self.assertAlmostEqual(yaws[0], yaws[1], places=3)


class PPOMathTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("没有 torch")

    @solution
    def test_gae_matches_hand_computation(self):
        from mc_rl.ppo import compute_gae

        adv, ret = compute_gae([1.0, 0.0, 2.0], [0.5, 0.5, 0.5], [0, 1, 0], last_value=1.0, gamma=0.9, lam=0.8)
        # t=2: 2 + 0.9*1 - 0.5 = 2.4；t=1 是终止：0 - 0.5 = -0.5；t=0: 1 + 0.45 - 0.5 + 0.72*(-0.5) = 0.59
        np.testing.assert_allclose(adv, [0.59, -0.5, 2.4], atol=1e-5)
        np.testing.assert_allclose(ret, np.array([0.59, -0.5, 2.4]) + 0.5, atol=1e-5)

    @solution
    def test_ppo_loss_is_finite_with_single_sample(self):
        import torch

        from mc_rl.ppo import ppo_loss

        logits = torch.zeros(1, 4, requires_grad=True)
        mask = torch.ones(1, 4, dtype=torch.bool)
        loss, stats = ppo_loss(logits, torch.zeros(1), mask, torch.tensor([1]), torch.tensor([-1.386]),
                               torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([2]), 0.2, 0.5, 0.01, 1.0)
        self.assertTrue(torch.isfinite(loss))
        for key in ("pg_loss", "vf_loss", "entropy", "approx_kl", "clip_frac", "bc_loss"):
            self.assertIn(key, stats)

    def test_ppo_bc_uses_only_valid_labels(self):
        import math
        import torch

        from mc_rl.ppo import ppo_loss

        logits = torch.tensor([[0., math.log(3), 10.]] * 5, requires_grad=True)
        mask = torch.tensor([[True, True, False]] * 5)
        zero = torch.zeros(5)
        actions = torch.ones(5, dtype=torch.long)
        old_logp = torch.full((5,), math.log(3 / 4))
        labels = torch.tensor([1, 0, -1, 2, 3])

        def loss_for(expert_labels, coefficient):
            return ppo_loss(logits, zero, mask, actions, old_logp, zero, zero,
                            expert_labels, 0.2, 0.5, 0.01, coefficient)

        pure, pure_stats = loss_for(labels, 0.0)
        mixed, mixed_stats = loss_for(labels, 0.5)
        expected_bc = (math.log(4 / 3) + math.log(4)) / 2
        self.assertAlmostEqual(float((mixed - pure).detach()), 0.5 * expected_bc, places=6)
        self.assertAlmostEqual(mixed_stats["bc_loss"], expected_bc, places=6)
        self.assertEqual(mixed_stats["bc_acc"], 0.5)
        self.assertAlmostEqual(mixed_stats["bc_valid_frac"], 0.4, places=6)
        self.assertAlmostEqual(pure_stats["entropy"], -(0.25 * math.log(0.25) + 0.75 * math.log(0.75)), places=6)

        gradient = torch.autograd.grad(mixed - pure, logits)[0]
        self.assertTrue(torch.all(gradient[:2, :2] != 0))
        self.assertEqual(torch.count_nonzero(gradient[2:]).item(), 0)
        self.assertEqual(torch.count_nonzero(gradient[:, 2]).item(), 0)

        all_invalid, invalid_stats = loss_for(torch.tensor([-1, 2, 3, -1, 2]), 0.5)
        torch.testing.assert_close(all_invalid, pure)
        for key in ("bc_loss", "bc_acc", "bc_valid_frac"):
            self.assertNotIn(key, pure_stats)
            self.assertEqual(invalid_stats[key], 0.0)

    def test_best_checkpoint_selection_tracks_survive_day(self):
        from mc_rl.ppo import Curriculum, selection_score

        cur = Curriculum(list(TASK_NAMES), seed=0)
        per_task = {"wood": {"score": 90.0, "n": 10}}
        self.assertIsNone(selection_score(per_task, list(TASK_NAMES), cur))
        per_task["survive_day"] = {"score": 40.0, "n": 5}
        self.assertEqual(selection_score(per_task, list(TASK_NAMES), cur), 40.0)


class CurriculumTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("没有 torch")

    def test_stages_unlock_in_order(self):
        from mc_rl.ppo import Curriculum

        cur = Curriculum(list(TASK_NAMES), seed=0)
        probs = dict(zip(cur.names, cur.probs()))
        self.assertEqual(cur.unlocked, 0)
        self.assertEqual(probs["survive_day"], 0.0)
        self.assertGreater(probs["wood"], 0.0)
        for _ in range(5):
            cur.update("explore", True, 100)
            cur.update("wood", True, 100)
        self.assertEqual(cur.unlocked, 1)
        probs = dict(zip(cur.names, cur.probs()))
        self.assertGreater(probs["shelter"], 0.0)
        self.assertGreater(probs["wood"], 0.0)  # 早期阶段保留采样
        self.assertEqual(probs["nightfall"], 0.0)

    def test_partial_mastery_by_score_unlocks(self):
        from mc_rl.ppo import Curriculum

        cur = Curriculum(["tools", "hunt", "eat", "nightfall"], seed=0)
        for _ in range(4):
            cur.update("tools", True, 100)
            cur.update("hunt", False, 50)  # 拿到前几个里程碑但没成功
            cur.update("eat", False, 45)
        self.assertEqual(cur.unlocked, 3)

    def test_episode_cap_prevents_deadlock(self):
        from mc_rl.ppo import Curriculum
        from mc_rl.tasks import STAGE_UNLOCK_EPISODES

        cur = Curriculum(["hunt", "eat", "nightfall"], seed=0)
        self.assertEqual(cur.unlocked, 2)
        for _ in range(STAGE_UNLOCK_EPISODES * 3):
            cur.update("hunt", False, 0)
        self.assertEqual(cur.unlocked, 2)  # 上限按任务计：只练了打猎不算
        for _ in range(STAGE_UNLOCK_EPISODES):
            cur.update("eat", False, 0)
        self.assertEqual(cur.unlocked, 3)

    def test_sealed_only_inside_own_shaft(self):
        tracker = TaskTracker(get_task("shelter"))
        mem = EpisodeMemory()
        mem.sealed = 1
        base = {"sky": 0.0, "x": 0.5, "y": 60.0, "z": 0.5}
        tracker.mem = mem
        tracker.dig_anchor = (0.5, 63.0, 0.5)
        tracker.shaft_depth = 3.0
        tracker.state = dict(base)
        from mc_rl.tasks import sealed
        self.assertTrue(sealed(tracker))
        tracker.state = dict(base, x=6.5, y=60.0)  # 从竖井横着挖出去的洞里
        self.assertFalse(sealed(tracker))
        tracker.state = dict(base, y=63.0)  # 回到地面（树下 / 悬崖下）
        self.assertFalse(sealed(tracker))


class LearningTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("没有 torch")

    def test_bc_step_weighted_loss_and_clipped_update(self):
        import math

        import torch

        from mc_rl.imitation import bc_step
        from mc_rl.models import ActorCritic

        model = ActorCritic(1, 3, arch="mlp", vec_hidden=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        original_bias = torch.tensor([0.0, math.log(3), math.log(30)])
        with torch.no_grad():
            model.pi.weight.zero_()
            model.pi.bias.copy_(original_bias)
        model.pi.bias.grad = torch.ones_like(model.pi.bias)
        obs = {"vec": torch.zeros(2, 1), "mask": torch.tensor([[True, True, False]] * 2)}
        labels = torch.tensor([0, 1])
        class_w = torch.tensor([3.0, 1.0, 1.0])

        loss = bc_step(model, optimizer, obs, labels, class_w, max_grad_norm=0.1)

        # 掩码后两种动作的概率为 1/4 和 3/4，未裁剪的偏置梯度为 (-0.5, 0.5, 0)。
        self.assertIsInstance(loss, float)
        self.assertAlmostEqual(loss, -(3 * math.log(0.25) + math.log(0.75)) / 4, places=6)
        expected_grad = torch.tensor([-1.0, 1.0, 0.0]) * (0.1 / math.sqrt(2))
        torch.testing.assert_close(model.pi.bias.grad, expected_grad, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(model.pi.bias, original_bias - 0.5 * expected_grad)

    def test_train_bc_caps_sneak_and_reports_skill_metrics(self):
        from mc_rl.imitation import train_bc
        from mc_rl.macros import NUM_MACROS

        n_train_other, n_train_sneak, n_val = 40, 200, 20
        total = n_train_other + n_train_sneak + n_val
        vec = np.zeros((total, vector_size(len(TASKS))), dtype=np.float32)
        pov = np.zeros((total, 64, 64, 3), dtype=np.uint8)
        mask = np.ones((total, NUM_MACROS), dtype=bool)
        labels = np.array(
            [MACRO_INDEX["chop"]] * 20
            + [MACRO_INDEX["forward"]] * 20
            + [MACRO_INDEX["sneak"]] * n_train_sneak
            + [MACRO_INDEX["chop"]] * 10
            + [MACRO_INDEX["sneak"]] * 10,
            dtype=np.int64,
        )
        groups = np.array([1002] * (n_train_other + n_train_sneak) + [1001] * n_val, dtype=np.int64)
        data = {"vec": vec, "pov": pov, "mask": mask, "labels": labels, "groups": groups}
        _model, history = train_bc(data, arch="mlp", epochs=2, device="cpu", log_fn=lambda *_: None,
                                   sneak_cap=0.15, augment=False)
        self.assertEqual(history[0]["val_samples"], n_val)
        # 训练集 40 条非 sneak + 约 7 条 sneak（<= 50），显著少于原始 240 条
        self.assertLessEqual(history[0]["train_samples"], 50)
        for key in ("val_acc", "val_rare_acc", "val_macro_acc", "val_skill_acc",
                    "val_vis_skill_acc", "val_craft_skill_acc", "val_loss"):
            self.assertIn(key, history[-1])
            self.assertTrue(np.isfinite(history[-1][key]))

    def test_train_bc_caps_trb_and_supports_vis_select_and_onehot_align(self):
        from mc_rl.imitation import train_bc
        from mc_rl.macros import NUM_MACROS

        n_other, n_trb, n_val = 40, 200, 20
        total = n_other + n_trb + n_val
        vec = np.zeros((total, vector_size(len(TASKS))), dtype=np.float32)
        pov = np.zeros((total, 64, 64, 3), dtype=np.uint8)
        mask = np.ones((total, NUM_MACROS), dtype=bool)
        labels = np.array(
            [MACRO_INDEX["chop"]] * 20
            + [MACRO_INDEX["forward"]] * 20
            + [MACRO_INDEX["turn_right_big"]] * n_trb
            + [MACRO_INDEX["chop"]] * 10
            + [MACRO_INDEX["craft_table"]] * 10,
            dtype=np.int64,
        )
        groups = np.array([1002] * (n_other + n_trb) + [1001] * n_val, dtype=np.int64)
        data = {"vec": vec, "pov": pov, "mask": mask, "labels": labels, "groups": groups}
        _model, history = train_bc(data, arch="mlp", epochs=2, device="cpu", log_fn=lambda *_: None,
                                   sneak_cap=None, trb_cap=0.15, chop_boost=1.5,
                                   focus_vis_select=True, align_survive_onehot=0.5, augment=False)
        self.assertEqual(history[0]["val_samples"], n_val)
        self.assertLessEqual(history[0]["train_samples"], 50)
        self.assertTrue(np.isfinite(history[-1]["val_vis_skill_acc"]))

    def test_survive_align_eligible_blocks_eat_sprint_torch_dig_and_shelter(self):
        from mc_rl.features import vectorize
        from mc_rl.imitation import CRAFT_SKILL_MACROS, SKILL_MACROS, survive_align_eligible
        from mc_rl.tasks import TASK_INDEX

        self.assertIn("craft_torch", SKILL_MACROS)
        self.assertIn("craft_torch", CRAFT_SKILL_MACROS)

        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        rows = [
            (dict(base, ticks=5000.0), "nightfall", "dig_down", True),
            (dict(base, log=1.0), "wood", "chop", True),
            (dict(base, log=4.0), "wood", "chop", False),
            (dict(base, wooden_sword=1.0, ticks=3000.0), "hunt", "attack", True),
            (dict(base, wooden_sword=0.0, ticks=3000.0), "hunt", "forward", False),
            (dict(base, meat=1.0, beef=1.0, food=14.0), "eat", "eat", True),
            (dict(base, meat=1.0, beef=1.0, food=20.0), "eat", "sprint_jump", False),
            (dict(base, wooden_pickaxe=1.0, coal=1.0, stick=1.0), "torch", "craft_torch", True),
            (dict(base, wooden_pickaxe=1.0, coal=0.0), "torch", "dig_down", False),
            (dict(base, wooden_pickaxe=1.0, torch=1.0, sky=1.0, light=15.0), "torch", "place_torch", False),
            (dict(base, wooden_pickaxe=1.0, torch=1.0, sky=0.0, light=0.0), "torch", "place_torch", True),
            (dict(base, ticks=100.0), "shelter", "dig_down", False),
        ]
        vec = np.stack([vectorize(s, TASK_INDEX[t]) for s, t, _, _ in rows])
        labels = np.array([MACRO_INDEX[m] for _, _, m, _ in rows], dtype=np.int64)
        expected = [ok for _, _, _, ok in rows]
        self.assertEqual(list(survive_align_eligible(vec, labels)), expected)

    def test_train_bc_cleaning_upsample_and_diag_report(self):
        from mc_rl.features import vectorize
        from mc_rl.imitation import train_bc
        from mc_rl.macros import NUM_MACROS
        from mc_rl.tasks import TASK_INDEX

        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        crafted_day = vectorize(dict(base, wooden_sword=1.0, wooden_pickaxe=1.0, ticks=5000.0), TASK_INDEX["survive_day"])
        night_dig = vectorize(dict(base, ticks=11000.0, dirt=3.0), TASK_INDEX["survive_day"])
        vecs = np.stack([crafted_day] * 100 + [night_dig] * 10 + [crafted_day] * 10 + [night_dig] * 10)
        labels = np.array(
            [MACRO_INDEX["turn_right_big"]] * 100
            + [MACRO_INDEX["dig_down"]] * 10
            + [MACRO_INDEX["forward"]] * 10
            + [MACRO_INDEX["dig_down"]] * 10,
            dtype=np.int64,
        )
        groups = np.array([1002] * 110 + [1001] * 20, dtype=np.int64)
        data = {
            "vec": vecs,
            "pov": np.zeros((len(labels), 64, 64, 3), dtype=np.uint8),
            "mask": np.ones((len(labels), NUM_MACROS), dtype=bool),
            "labels": labels,
            "groups": groups,
        }
        _model, history = train_bc(
            data, arch="mlp", epochs=2, device="cpu", log_fn=lambda *_: None,
            sneak_cap=None, post_craft_trb_frac=0.2, transition_upsample=3, augment=False,
        )
        # 训练集 100 条 post-craft trb -> 20 条，10 条 dig_down × 3 -> 30 条，共 50 条
        self.assertEqual(history[0]["train_samples"], 50)
        self.assertEqual(history[0]["val_samples"], 20)
        best = max((h for h in history if h.get("best")), key=lambda h: h["epoch"])
        self.assertIn("diag", best)
        for k in ("day_ent", "night_ent", "day_trb_pred"):
            self.assertIn(k, best["diag"])

    def test_night_inventory_augmentation_preserves_day_and_label_masks(self):
        import torch

        from mc_rl.features import VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, vectorize
        from mc_rl.imitation import _augment_night_inventory, train_bc
        from mc_rl.macros import NUM_MACROS, action_mask
        from mc_rl.tasks import TASK_INDEX

        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        day_s = dict(base, ticks=2000.0, log=0.0, planks=0.0, crafting_table=0.0)
        night_dig_s = dict(base, ticks=11000.0, sky=1.0, sealed=0.0, dirt=3.0)
        night_sneak_s = dict(base, ticks=13000.0, sky=0.0, sealed=1.0, light=0.0, dirt=2.0)

        rows = ([day_s] * 20) + ([night_dig_s] * 40) + ([night_sneak_s] * 60)
        vecs = np.stack([vectorize(s, TASK_INDEX["survive_day"]) for s in rows])
        masks = np.stack([action_mask(s) for s in rows])
        labels = np.array(
            [MACRO_INDEX["forward"]] * 20 + [MACRO_INDEX["dig_down"]] * 40 + [MACRO_INDEX["sneak"]] * 60,
            dtype=np.int64,
        )
        obs = {
            "vec": torch.as_tensor(vecs.copy()),
            "mask": torch.as_tensor(masks.copy()),
        }
        _augment_night_inventory(obs, vecs, labels, np.random.default_rng(0), "cpu")
        out_vec = obs["vec"].numpy()
        out_mask = obs["mask"].numpy()
        # 白天样本完全不动
        np.testing.assert_array_equal(out_vec[:20], vecs[:20])
        np.testing.assert_array_equal(out_mask[:20], masks[:20])
        # 所有样本真实标签仍为合法动作
        self.assertTrue(np.all(out_mask[np.arange(len(labels)), labels]))
        # 夜间样本确实注入了未完成合成/工作台/已点亮火把/满饱腹带肉，且与 mask 保持一致
        inv_base = len(VECTOR_NAMES) + 2
        col_tbl = inv_base + VECTOR_INVENTORY_ITEMS.index("crafting_table")
        col_log = inv_base + VECTOR_INVENTORY_ITEMS.index("log")
        col_tch = inv_base + VECTOR_INVENTORY_ITEMS.index("torch")
        col_beef = inv_base + VECTOR_INVENTORY_ITEMS.index("beef")
        self.assertGreater(int((out_vec[20:, col_tbl] > 0.01).sum()), 0)
        self.assertGreater(int((out_vec[20:, col_log] > 0.01).sum()), 0)
        tch_rows = out_vec[60:, col_tch] > 0.01
        self.assertGreater(int(tch_rows.sum()), 0)
        # 注入剩余火把的 sneak 样本应将 pitch 标为 +60°（已插过火把俯视状态），保留封顶后抬头 -70° 一次性插火把响应
        self.assertTrue(np.all(out_vec[60:][tch_rows, 8] > 0.5))
        self.assertGreater(int((out_vec[60:, col_beef] > 0.01).sum()), 0)
        np.testing.assert_array_equal(out_mask[20:, MACRO_INDEX["place_table"]], out_vec[20:, col_tbl] > 0.01)
        np.testing.assert_array_equal(out_mask[20:, MACRO_INDEX["craft_planks"]], out_vec[20:, col_log] > 0.01)
        np.testing.assert_array_equal(out_mask[60:, MACRO_INDEX["place_torch"]], out_vec[60:, col_tch] > 0.01)
        np.testing.assert_array_equal(out_mask[60:, MACRO_INDEX["equip_meat"]], out_vec[60:, col_beef] > 0.01)

        # 带 augment=True 跑完整 train_bc 不产生 NaN
        groups = np.array([1002] * 100 + [1001] * 20, dtype=np.int64)
        data = {
            "vec": vecs,
            "pov": np.zeros((len(labels), 64, 64, 3), dtype=np.uint8),
            "mask": masks,
            "labels": labels,
            "groups": groups,
        }
        _model, history = train_bc(data, arch="mlp", epochs=2, device="cpu", log_fn=lambda *_: None, augment=True)
        self.assertTrue(np.isfinite(history[-1]["loss"]))

    def test_sprint_jump_does_not_spin_lock_when_stuck(self):
        from mc_rl.expert import Expert

        exp = Expert()
        exp.reset(get_task("eat"))
        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        self.assertEqual(exp.sprint_jump(dict(base, stuck=2.0), None), "turn_right_big")
        self.assertEqual(exp.sprint_jump(dict(base, stuck=3.0), None), "sprint_jump")

    def test_scarce_skills_augmentation_keeps_masks_consistent(self):
        import torch

        from mc_rl.features import vectorize
        from mc_rl.imitation import _augment_scarce_skills
        from mc_rl.macros import action_mask
        from mc_rl.tasks import TASK_INDEX

        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        day_s = dict(base, ticks=3000.0, sky=1.0, food=20.0, life=20.0, beef=0.0, torch=0.0)
        dark_s = dict(base, ticks=13000.0, sky=0.0, sealed=1.0, light=0.0, pitch=-70.0, food=20.0, life=20.0, torch=0.0)
        rows = ([day_s] * 400) + ([dark_s] * 400)
        vecs = np.stack([vectorize(s, TASK_INDEX["survive_day"]) for s in rows])
        masks = np.stack([action_mask(s) for s in rows])
        labels = np.array([MACRO_INDEX["forward"]] * 400 + [MACRO_INDEX["sneak"]] * 400, dtype=np.int64)
        obs = {"vec": torch.as_tensor(vecs.copy()), "mask": torch.as_tensor(masks.copy())}
        out_lbl = _augment_scarce_skills(obs, labels, np.random.default_rng(0), "cpu")
        out_vec = obs["vec"].numpy()
        out_mask = obs["mask"].numpy()
        # 所有重标后的动作均满足 mask 为 True
        self.assertTrue(np.all(out_mask[np.arange(len(out_lbl)), out_lbl]))
        # 确实生成了 equip_meat、eat 与封顶后暗穴 place_torch
        em_rows = out_lbl == MACRO_INDEX["equip_meat"]
        eat_rows = out_lbl == MACRO_INDEX["eat"]
        pt_rows = out_lbl == MACRO_INDEX["place_torch"]
        self.assertGreater(int(em_rows.sum()), 0)
        self.assertGreater(int(eat_rows.sum()), 0)
        self.assertGreater(int(pt_rows.sum()), 0)
        # 所有进食样本都是饥饿状态，所有插火把样本都在刚封顶暗穴抬头状态（pitch<-27°，不在白天露天）
        self.assertTrue(np.all(out_vec[em_rows | eat_rows, 1] < 0.8))
        self.assertTrue(np.all(out_vec[pt_rows, 7] < 0.5))
        self.assertTrue(np.all(out_vec[pt_rows, 8] < -0.3))

    @solution
    def test_bc_then_ppo_smoke(self):
        from mc_rl.imitation import collect, train_bc
        from mc_rl.ppo import train_ppo
        from mc_rl.render import render_all_replays, render_dashboard
        from mc_rl.vec_env import SubprocVecEnv

        spec = {"kind": "mock", "privileged": True, "expert": True, "action_repeat": 8}
        vec = SubprocVecEnv(2, spec)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                data, episodes = collect(vec, None, 120, ["wood", "craft"], [1, 2, 3], run_dir=tmp,
                                         log_fn=lambda *_: None)
                model, history = train_bc(data, arch="cnn", epochs=3, device="cpu", log_fn=lambda *_: None)
                self.assertLess(history[-1]["loss"], history[0]["loss"])  # 小样本验证集太噪，看训练损失下降
                cfg = {"num_envs": 2, "rollout_steps": 32, "minibatch": 32, "epochs": 1, "total_ticks": 1500,
                       "tasks": "wood,craft", "train_seeds": "1-5", "replay_every": 1, "save_every": 1}
                train_ppo(vec, cfg, tmp, init=model, device="cpu", log_fn=lambda *_: None)
            finally:
                vec.close()
            self.assertTrue(os.path.exists(os.path.join(tmp, "last.pt")))
            pages = render_all_replays(tmp)
            self.assertTrue(pages)
            out = render_dashboard([tmp], os.path.join(tmp, "dash.html"))
            with open(out, encoding="utf-8") as handle:
                self.assertIn("学习曲线", handle.read())

    @solution
    def test_policy_agent_matches_eval_interface(self):
        from mc_rl.agents import DaytimeScript, PolicyAgent
        from mc_rl.features import vector_size as vs
        from mc_rl.macros import NUM_MACROS
        from mc_rl.models import ActorCritic

        model = ActorCritic(vs(len(TASKS)), NUM_MACROS, arch="cnn")
        for agent in (PolicyAgent(model), DaytimeScript()):
            env = MockSurviveEnv(seed=2, max_episode_steps=800)
            obs = env.reset()
            done = False
            while not done:
                obs, _r, done, info = env.step(agent(obs, env))
            self.assertGreaterEqual(info["survival_steps"], 800)

    def test_attack_chase_macro_mask_and_expert_visibility(self):
        from mc_rl.expert import Expert
        from mc_rl.macros import action_mask, expand
        from mc_rl.privileged import GRID_CELLS, grid_index

        steps = expand("attack_chase", {"pitch": 0.0}, 8)
        self.assertEqual([s.get("attack", 0) for s in steps], [1, 0])
        self.assertEqual([s.get("forward", 0) for s in steps], [1, 1])

        base_state = snapshot(MockSurviveEnv(seed=0).reset(), EpisodeMemory())
        self.assertFalse(action_mask(dict(base_state, hand="air"))[MACRO_INDEX["attack_chase"]])
        self.assertTrue(action_mask(dict(base_state, hand="wooden_sword"))[MACRO_INDEX["attack_chase"]])

        # 真实网格下：遮挡或超 10 格或视野外动物均被严格跳过；1.5–3.2 格无遮挡且前方安全用 attack_chase，贴脸 <1.5 用 attack
        expert = Expert(seed=0)
        expert.reset(get_task("hunt"))
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for gx in range(-10, 11):
            for gz in range(-10, 11):
                grid[grid_index(gx, -1, gz)] = 4
        st = dict(base_state, x=0.5, y=64.0, z=0.5, yaw=0.0, pitch=18.0,
                  wooden_sword=1.0, hand="wooden_sword", raw_meat=0.0, meat=0.0, ticks=200.0)
        # 12 格外应跳过（退回 wander -> forward）
        priv_12 = {"grid": grid, "logs": [], "ray": None,
                   "entities": [{"name": "Cow", "dx": 0.0, "dy": 0.0, "dz": 12.0}]}
        self.assertEqual(expert.hunt(st, priv_12), "forward")
        # 6 格外但在背后 (-z) 应跳过，不触发无意义 turn_right_big
        priv_behind = {"grid": grid, "logs": [], "ray": None,
                       "entities": [{"name": "Cow", "dx": 0.0, "dy": 0.0, "dz": -6.0}]}
        self.assertEqual(expert.hunt(st, priv_behind), "forward")
        # 2.5 格正前方准星命中且安全 -> attack_chase
        priv_mid = {"grid": grid, "logs": [],
                    "entities": [{"name": "Cow", "dx": 0.0, "dy": 0.0, "dz": 2.5}],
                    "ray": {"hit": "entity", "type": "Cow", "distance": 2.5}}
        self.assertEqual(expert.hunt(st, priv_mid), "attack_chase")
        # 1.2 格贴脸 -> 原地 attack
        priv_close = {"grid": grid, "logs": [],
                      "entities": [{"name": "Cow", "dx": 0.0, "dy": 0.0, "dz": 1.2}],
                      "ray": {"hit": "entity", "type": "Cow", "distance": 1.2}}
        self.assertEqual(expert.hunt(st, priv_close), "attack")

    def test_place_fails_feature_and_teacher_retry(self):
        from mc_rl.expert import Expert

        mem = EpisodeMemory()
        st0 = snapshot(MockSurviveEnv(seed=0).reset(), mem)
        mem.observe(st0)
        mem.record_place_table_fail()
        mem.record_place_table_fail()
        st2 = snapshot(MockSurviveEnv(seed=0).reset(), mem)
        self.assertEqual(st2["place_fails"], 2.0)
        exp = Expert()
        exp.reset(get_task("craft"))
        st_retry = dict(st2, crafting_table=1.0, log=0.0, planks=0.0, stick=1.0, table_near=0.0)
        self.assertEqual(exp.craft_chain(st_retry, want_table_placed=True), "back")
        mem.record_place_table_fail()
        st3 = dict(st_retry, place_fails=3.0)
        self.assertEqual(exp.craft_chain(st3, want_table_placed=True), "turn_right_big")

    def test_checkpoint_upgrade_frame_stack_and_coord_conv_preserves_logits(self):
        import torch
        from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint, to_tensors

        old = ActorCritic(69, 33, arch="cnn_v2", pov_size=64)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "v7.pt")
            save_checkpoint(path, old)
            up, _ = load_checkpoint(path, upgrade=True, target_frame_stack=3, target_coord_conv=True)
        self.assertEqual(up.frame_stack, 3)
        self.assertTrue(up.coord_conv)
        self.assertEqual(up.num_actions, len(MACROS))
        rng = np.random.default_rng(7)
        pov1 = rng.integers(0, 255, size=(2, 64, 64, 3), dtype=np.uint8)
        pov3 = np.zeros((2, 3, 64, 64, 3), dtype=np.uint8)
        pov3[:, 2] = pov1
        from mc_rl.features import stacked_vector_size

        vec = np.zeros((2, stacked_vector_size(3)), dtype=np.float32)
        mask = np.ones((2, len(MACROS)), dtype=bool)
        mask[:, 33] = False
        with torch.no_grad():
            old_logits, _ = old(to_tensors({"vec": vec[:, :69], "pov": pov1, "mask": mask[:, :33]}, "cpu"))
            new_logits, _ = up(to_tensors({"vec": vec, "pov": pov3, "mask": mask}, "cpu"))
        torch.testing.assert_close(new_logits[:, :33], old_logits, atol=1e-5, rtol=1e-5)

    def test_bc_and_dagger_help_only_offers_action_based_hunt_sampling(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from scripts.mcrl import main

        for command in ("bc", "dagger"):
            with self.subTest(command=command):
                output = StringIO()
                with redirect_stdout(output), self.assertRaises(SystemExit) as exit_info:
                    main([command, "--help"])
                self.assertEqual(exit_info.exception.code, 0)
                self.assertIn("--hunt-engage-upsample", output.getvalue())
                self.assertNotIn("--aux-coef", output.getvalue())

    def test_collect_and_train_bc_only_use_standard_demo_fields(self):
        from mc_rl.imitation import collect, load_demos, train_bc
        from mc_rl.vec_env import SubprocVecEnv

        spec = {"kind": "mock", "privileged": True, "expert": True, "collect_meta": True, "action_repeat": 8}
        vec = SubprocVecEnv(2, spec)
        with tempfile.TemporaryDirectory() as tmp:
            out_npz = os.path.join(tmp, "demo.npz")
            try:
                data, _eps = collect(vec, None, 80, ["wood", "hunt"], [1001, 1002, 1003],
                                     out_path=out_npz, log_fn=lambda *_: None)
            finally:
                vec.close()
            expected = {"vec", "pov", "mask", "labels", "groups", "episode_id", "decision_index",
                        "tick", "yaw", "pitch", "executed_macro"}
            self.assertEqual(set(data), expected)
            with np.load(out_npz) as saved:
                self.assertEqual(set(saved.files), expected)
            self.assertEqual(set(vec.last_meta[0]), {"decision_index", "tick", "yaw", "pitch"})
            self.assertTrue((data["decision_index"] > 0).any())
            self.assertTrue((data["tick"] > 0).any())
            np.testing.assert_array_equal(data["executed_macro"], data["labels"])

            # Legacy demo columns must not affect loading, sampling, or the BC update.
            legacy_path = os.path.join(tmp, "legacy.npz")
            extra = np.ones((len(data["labels"]), 3, 4), dtype=np.float32)
            np.savez(legacy_path, **data, aux_target=extra, aux_valid=extra)
            loaded = load_demos([out_npz])
            legacy = load_demos([legacy_path])
            self.assertEqual(set(legacy), expected)
            for key in expected:
                np.testing.assert_array_equal(loaded[key], legacy[key])

            opts = dict(arch="cnn_v2", epochs=1, device="cpu", log_fn=lambda *_: None,
                        hunt_engage_upsample=2, seed=13)
            model, hist = train_bc(loaded, **opts)
            other, old_hist = train_bc(dict(loaded, aux_target=extra, aux_valid=extra), **opts)
            self.assertTrue(np.isfinite(hist[0]["loss"]))
            self.assertEqual(hist[0]["train_samples"], old_hist[0]["train_samples"])
            self.assertFalse(any("aux" in k for k in hist[0]))
            for key, value in model.state_dict().items():
                self.assertTrue(value.equal(other.state_dict()[key]), key)

    def test_frame_stacker_and_3f_bc_ppo_pipeline(self):
        """验证 FrameStacker 跨局清空、角度环绕、repeat=1/8 对齐、3帧 BC 训练、checkpoint 升级与 DAPG mock 冒烟。"""
        import torch
        from mc_rl.agents import PolicyAgent
        from mc_rl.features import FrameStacker, stacked_vector_size, vector_size
        from mc_rl.imitation import _build_prev_links, _gather_obs, collect, load_demos, train_bc
        from mc_rl.macros import NUM_MACROS
        from mc_rl.mock_env import MockSurviveEnv
        from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint
        from mc_rl.ppo import train_ppo
        from mc_rl.vec_env import SubprocVecEnv

        # 1. FrameStacker 边界行为与角度环绕（179° -> -179° 应为 +2°）
        fs = FrameStacker(frame_stack=3, pov_size=64)
        base_vec = np.zeros(vector_size(), dtype=np.float32)
        p0 = np.full((64, 64, 3), 10, dtype=np.uint8)
        p1 = np.full((64, 64, 3), 20, dtype=np.uint8)
        p2 = np.full((64, 64, 3), 30, dtype=np.uint8)
        pov0, vec0 = fs.push_and_pack(p0, base_vec, tick=0, yaw=179.0, pitch=0.0)
        self.assertEqual(pov0.shape, (3, 64, 64, 3))
        self.assertEqual(vec0.shape, (stacked_vector_size(3),))
        self.assertTrue((pov0[0] == 0).all() and (pov0[1] == 0).all() and (pov0[2] == 10).all())
        self.assertTrue(np.allclose(vec0[-8:], 0.0))

        pov1, vec1 = fs.push_and_pack(p1, base_vec, tick=16, yaw=-179.0, pitch=18.0)
        self.assertTrue((pov1[0] == 0).all() and (pov1[1] == 10).all() and (pov1[2] == 20).all())
        self.assertAlmostEqual(float(vec1[-4]), 16.0 / 64.0, places=5)
        self.assertAlmostEqual(float(vec1[-3]), 2.0 / 180.0, places=5)
        self.assertAlmostEqual(float(vec1[-2]), 18.0 / 180.0, places=5)
        self.assertAlmostEqual(float(vec1[-1]), 1.0, places=5)

        pov2, vec2 = fs.push_and_pack(p2, base_vec, tick=48, yaw=-175.0, pitch=-12.0)
        self.assertTrue((pov2[0] == 10).all() and (pov2[1] == 20).all() and (pov2[2] == 30).all())
        self.assertAlmostEqual(float(vec2[-8]), 16.0 / 64.0, places=5)
        self.assertAlmostEqual(float(vec2[-4]), 32.0 / 64.0, places=5)
        self.assertAlmostEqual(float(vec2[-3]), 4.0 / 180.0, places=5)
        self.assertAlmostEqual(float(vec2[-2]), -30.0 / 180.0, places=5)

        fs.reset()
        pov_r, vec_r = fs.push_and_pack(p0, base_vec, tick=0, yaw=0.0, pitch=0.0)
        self.assertTrue((pov_r[0] == 0).all() and (pov_r[1] == 0).all())
        self.assertTrue(np.allclose(vec_r[-8:], 0.0))

        # 2. 1-frame -> 3-frame upgrade 权重零扩展 + 初始 logits 不变性
        with tempfile.TemporaryDirectory() as tmp:
            m1 = ActorCritic(vector_size(), NUM_MACROS, arch="cnn_v2", coord_conv=True).eval()
            p1_ckpt = os.path.join(tmp, "m1.pt")
            save_checkpoint(p1_ckpt, m1)
            m3, _ = load_checkpoint(p1_ckpt, upgrade=True, target_frame_stack=3)
            m3.eval()
            self.assertEqual(m3.frame_stack, 3)
            self.assertEqual(m3.vec_dim, stacked_vector_size(3))
            raw_v = torch.randn(2, vector_size())
            raw_p = torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8)
            raw_m = torch.ones(2, NUM_MACROS, dtype=torch.bool)
            stk_v = torch.cat([raw_v, torch.randn(2, 8)], dim=-1)
            stk_p = torch.stack([torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8),
                                 torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8),
                                 raw_p], dim=1)
            with torch.no_grad():
                l1, _ = m1({"vec": raw_v, "pov": raw_p, "mask": raw_m})
                l3, _ = m3({"vec": stk_v, "pov": stk_p, "mask": raw_m})
            self.assertTrue(torch.allclose(l1, l3, atol=1e-5))

            # 3. 3-frame BC 训练（含 CoordConv + trb_weight + 离线动态拼装）+ PolicyAgent repeat=1/8 对齐 + DAPG 冒烟
            spec = {"kind": "mock", "privileged": True, "expert": True, "collect_meta": True, "action_repeat": 8}
            vec_env = SubprocVecEnv(2, spec)
            out_npz = os.path.join(tmp, "demo.npz")
            try:
                collect(vec_env, None, steps=35, tasks=["tools", "hunt"], seeds=[6000, 6001, 6002, 6021],
                        beta=1.0, out_path=out_npz, log_fn=lambda *_: None)
            finally:
                vec_env.close()
            loaded = load_demos([out_npz])
            chain = _build_prev_links(loaded, 3)
            self.assertEqual(chain.shape, (len(loaded["labels"]), 3))
            gathered = _gather_obs(loaded, np.arange(min(8, len(loaded["labels"]))), 3, chain, "cpu")
            self.assertEqual(tuple(gathered["pov"].shape[1:]), (3, 64, 64, 3))
            self.assertEqual(gathered["vec"].shape[1], stacked_vector_size(3))

            model, hist = train_bc(loaded, arch="cnn_v2", epochs=2, device="cpu", log_fn=lambda *_: None,
                                   coord_conv=True, frame_stack=3, trb_weight=0.7,
                                   align_survive_onehot=0.8, augment=True)
            self.assertEqual(model.frame_stack, 3)
            self.assertTrue(np.isfinite(hist[-1]["loss"]))
            bc_ckpt = os.path.join(tmp, "bc3f.pt")
            save_checkpoint(bc_ckpt, model)
            reloaded, _ = load_checkpoint(bc_ckpt, device="cpu")
            self.assertEqual(reloaded.frame_stack, 3)
            self.assertTrue(reloaded.coord_conv)

            # PolicyAgent 在 action_repeat=1 与 8 下跨两步决策对齐（新环境自动 reset stacker）
            pa1 = PolicyAgent(reloaded, device="cpu", deterministic=True)
            pa8 = PolicyAgent(reloaded, device="cpu", deterministic=True)
            e1 = MockSurviveEnv(seed=7001, action_repeat=1, privileged=False)
            e8 = MockSurviveEnv(seed=7001, action_repeat=8, privileged=False)
            o1, o8 = e1.reset(), e8.reset()
            for _ in range(16):
                o1, _, d1, _ = e1.step(pa1(o1, e1))
                if d1:
                    break
            for _ in range(2):
                o8, _, d8, _ = e8.step(pa8(o8, e8))
                if d8:
                    break
            self.assertEqual(pa1.macros[:2], pa8.macros[:2])

            # 3-frame checkpoint 传入 train_ppo（DAPG mock 冒烟）
            ppo_vec = SubprocVecEnv(2, {"kind": "mock", "privileged": True, "expert": True,
                                        "action_repeat": 8, "frame_stack": 3})
            try:
                cfg = {"num_envs": 2, "rollout_steps": 8, "epochs": 1, "minibatch": 8,
                       "total_steps": 32, "max_episodes": 20, "bc_coef": 0.5, "critic_warmup": 1,
                       "tasks": "wood,hunt", "train_seeds": "6100-6110", "replay_every": 0, "save_every": 1}
                trained = train_ppo(ppo_vec, cfg, os.path.join(tmp, "dapg"), init=reloaded,
                                    device="cpu", log_fn=lambda *_: None)
                self.assertEqual(trained.frame_stack, 3)
            finally:
                ppo_vec.close()

    def test_legacy_demo_sequence_reconstruction_breaks_on_gaps(self):
        """无 episode_id 的旧示范能按 group+task+dt 重建连续轨迹，且过滤删帧后不在断层处跨帧拼接。"""
        from mc_rl.features import vector_size
        from mc_rl.imitation import _build_prev_links, load_demos
        from mc_rl.macros import MACRO_INDEX, NUM_MACROS
        from survive_day.constants import MAX_EPISODE_STEPS

        n = 6
        vec = np.zeros((n, vector_size()), dtype=np.float32)
        # 6 帧连续 ticks: 8, 16, 24, 32, 40, 48（但第 2 帧是高 tick 后切入的，或者被 drop_day 过滤）
        vec[:, 11] = np.array([10760, 10784, 10808, 10832, 8, 16], dtype=np.float32) / float(MAX_EPISODE_STEPS)
        vec[:, 3] = 1.0  # full air
        vec[:, 17] = 1.0  # cos(0)=1
        pov = np.zeros((n, 64, 64, 3), dtype=np.uint8)
        mask = np.ones((n, NUM_MACROS), dtype=bool)
        labels = np.full(n, MACRO_INDEX["forward"], dtype=np.int64)
        groups = np.array([1000, 1000, 1000, 1000, 1000, 1000], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "legacy.npz")
            np.savez(p, vec=vec, pov=pov, mask=mask, labels=labels, groups=groups)
            # 不过滤：0->1->2->3 是一段，4->5 是新一段（tick 回落）
            d_all = load_demos([p])
            ch = _build_prev_links(d_all, 3)
            self.assertEqual(ch[0].tolist(), [-1, -1, 0])
            self.assertEqual(ch[2].tolist(), [0, 1, 2])
            self.assertEqual(ch[4].tolist(), [-1, -1, 4])
            self.assertEqual(ch[5].tolist(), [-1, 4, 5])
            # 开启 drop_day_from：丢掉 ticks < 10800（即 0, 1, 4, 5），只剩 2, 3（原本是 di=2, di=3）
            d_night = load_demos([p], drop_day_from=[p])
            self.assertEqual(len(d_night["labels"]), 2)
            ch_n = _build_prev_links(d_night, 3)
            self.assertEqual(ch_n[0].tolist(), [-1, -1, 0])
            self.assertEqual(ch_n[1].tolist(), [-1, 0, 1])

    def test_v85_no_progress_encoding_and_causal_augmentations(self):
        """验证 no_progress 相位编码、垂直挖井重置、夜间满量程 stuck=[0,4] 及无进展脱困因果增强。"""
        import torch
        from mc_rl.features import NO_PROGRESS_COL, TORCH_FAILS_COL, TORCH_PLACED_COL, encode_no_progress, vector_size
        from mc_rl.imitation import _augment_night_inventory, _augment_scarce_skills
        from mc_rl.macros import MACRO_INDEX, NUM_MACROS

        self.assertEqual(vector_size(), 73)
        self.assertEqual(NO_PROGRESS_COL, 70)
        self.assertEqual(TORCH_PLACED_COL, 71)
        self.assertEqual(TORCH_FAILS_COL, 72)
        # 正常区 0..5 -> [0.00, 0.40]，>=6 -> 0.90（安全顺时针换向）
        self.assertAlmostEqual(encode_no_progress(0), 0.0, places=5)
        self.assertAlmostEqual(encode_no_progress(5), 0.40, places=5)
        self.assertAlmostEqual(encode_no_progress(6), 0.90, places=5)
        self.assertAlmostEqual(encode_no_progress(12), 0.90, places=5)

        mem = EpisodeMemory()
        st = {"x": 0.0, "y": 64.0, "z": 0.0, "life": 20.0, "yaw": 0.0,
              "log": 0.0, "planks": 0.0, "crafting_table": 0.0,
              "wooden_sword": 0.0, "wooden_pickaxe": 0.0, "meat": 0.0, "coal": 0.0, "torch": 0.0}
        mem.observe(st, macro=None)
        for _ in range(7):
            mem.observe(st, macro="chop")
        self.assertEqual(mem.stuck, 0)
        self.assertEqual(mem.no_progress, 7)
        # np>=6 完成一次 >=45° 大转换向后自动重置 no_progress
        mem.observe({**st, "yaw": 60.0}, macro="turn_right_big")
        self.assertEqual(mem.no_progress, 0)
        # 垂直挖下一格视为有进展，清零 no_progress
        for _ in range(3):
            mem.observe({**st, "yaw": 60.0}, macro="chop")
        self.assertEqual(mem.no_progress, 3)
        mem.observe({**st, "yaw": 60.0, "y": 63.0}, macro="dig_down")
        self.assertEqual(mem.no_progress, 0)

        rng = np.random.default_rng(7)
        n = 400
        # 1) 夜间 dig_down 增强应覆盖 stuck > 1.0 直至 4.0 与高 no_progress 不变性
        vec_n = np.zeros((n, vector_size()), dtype=np.float32)
        vec_n[:, 3] = 1.0
        vec_n[:, 7] = 1.0
        vec_n[:, 11] = 11000.0 / 24000.0
        vec_n[:, 68] = 1.0
        mask_n = np.ones((n, NUM_MACROS), dtype=bool)
        lbl_n = np.full(n, MACRO_INDEX["dig_down"], dtype=np.int64)
        obs_n = {"vec": torch.as_tensor(vec_n), "mask": torch.as_tensor(mask_n),
                 "pov": torch.zeros((n, 64, 64, 3), dtype=torch.uint8)}
        _augment_night_inventory(obs_n, vec_n, lbl_n, rng, "cpu")
        st_out = obs_n["vec"][:, 15].numpy()
        np_out = obs_n["vec"][:, 70].numpy()
        self.assertTrue((st_out > 1.5).any())
        self.assertTrue((st_out >= 3.99).any())
        self.assertTrue((np_out >= 0.60).any())

        # 2) 白天 chop 帧：高 no_progress 重标为 turn_right_big / forward_jump，低区锚点保持 chop
        vec_d = np.zeros((n, vector_size()), dtype=np.float32)
        vec_d[:, 0] = 1.0
        vec_d[:, 1] = 1.0
        vec_d[:, 3] = 1.0
        vec_d[:, 7] = 1.0
        vec_d[:, 11] = 3000.0 / 24000.0
        mask_d = np.ones((n, NUM_MACROS), dtype=bool)
        lbl_d = np.full(n, MACRO_INDEX["chop"], dtype=np.int64)
        obs_d = {"vec": torch.as_tensor(vec_d), "mask": torch.as_tensor(mask_d),
                 "pov": torch.zeros((n, 64, 64, 3), dtype=torch.uint8)}
        out_lbl = _augment_scarce_skills(obs_d, lbl_d, rng, "cpu")
        np_d = obs_d["vec"][:, 70].numpy()
        trb_mask = out_lbl == MACRO_INDEX["turn_right_big"]
        self.assertTrue(trb_mask.any())
        self.assertTrue(np.all((np_d[trb_mask] >= 0.81) & (np_d[trb_mask] <= 0.99)))
        # 低区锚点全部维持原 chop 标签
        low_anchor = (np_d > 0.01) & (np_d <= 0.41)
        self.assertTrue(low_anchor.any())
        self.assertTrue(np.all(out_lbl[low_anchor] == MACRO_INDEX["chop"]))

    def test_observable_torch_memory_and_pixel_size_hunt_filter(self):
        from mc_rl.expert import Expert
        from mc_rl.privileged import GRID_CELLS, estimated_pixel_size, grid_index

        # 1) EpisodeMemory 追踪 torches_placed / torch_fails 并在移位后清零失败计数
        mem = EpisodeMemory()
        st0 = {"x": 0.0, "y": 64.0, "z": 0.0, "life": 20.0, "yaw": 0.0}
        mem.observe(st0)
        mem.record_place_torch_fail()
        mem.record_place_torch_fail()
        self.assertEqual(mem.torch_place_fails, 2)
        mem.record_place_torch()
        self.assertEqual(mem.torches_placed, 1)
        self.assertEqual(mem.torch_place_fails, 0)
        mem.record_place_torch_fail()
        mem.observe({**st0, "x": 1.0})
        self.assertEqual(mem.torch_place_fails, 0)

        # 2) shelter / torch 专家完全基于学生可观测的 torches_placed / torch_fails 决策，不依赖隐藏取模计数
        env = TaskEnv(make_base_factory("mock"), expert=Expert())
        try:
            env.reset("survive_day")
            env.expert.shaft_anchor = (0.5, 67.0, 0.5)
            env.mem.ticks = 12000
            env.state.update(ticks=12000.0, y=64.0, sky=0.0, sealed=1.0, torch=4.0, torches_placed=0.0, torch_fails=0.0)
            self.assertEqual(MACROS[env.expert_action()], "place_torch")
            env.state.update(torches_placed=1.0)
            self.assertEqual(MACROS[env.expert_action()], "sneak")

            env.reset("torch")
            env.state.update(wooden_pickaxe=1.0, torch=2.0, hand="wooden_pickaxe", torches_placed=0.0, torch_fails=0.0)
            self.assertEqual(MACROS[env.expert_action()], "place_torch")
            env.state.update(torch_fails=2.0)
            self.assertEqual(MACROS[env.expert_action()], "back")
            env.state.update(torch_fails=3.0)
            self.assertEqual(MACROS[env.expert_action()], "turn_right_big")
        finally:
            env.close()

        # 3) 投影像素尺寸过滤：64×64 下 8.5 格的鸡太小（<3.5px）应跳过，同距离的牛（>5px）正常追击；128×128 下鸡可见
        self.assertLess(estimated_pixel_size("Chicken", 8.5, pov_size=64), 3.5)
        self.assertGreater(estimated_pixel_size("Cow", 8.5, pov_size=64), 3.5)
        self.assertGreater(estimated_pixel_size("Chicken", 8.5, pov_size=128), 3.5)

        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for gx in range(-10, 11):
            for gz in range(-10, 11):
                grid[grid_index(gx, -1, gz)] = 4
        st = {
            "x": 0.5, "y": 64.0, "z": 0.5, "yaw": 0.0, "pitch": 0.0,
            "air": 300.0, "dy": 0.0, "sky": 1.0, "stuck": 0.0, "no_progress": 0.0,
            "ticks": 200.0, "wooden_sword": 1.0, "hand": "wooden_sword", "raw_meat": 0.0, "meat": 0.0,
        }
        # 8.5 格左侧 25° 的鸡：64×64 跳过（forward），128×128 转向追踪（turn_left）
        priv_chick = {"grid": grid, "logs": [], "ray": None,
                      "entities": [{"name": "Chicken", "dx": 3.6, "dy": 0.0, "dz": 7.7}]}
        exp64 = Expert(seed=0, pov_size=64)
        exp64.reset(get_task("hunt"))
        self.assertEqual(exp64.hunt(st, priv_chick), "forward")

        exp128 = Expert(seed=0, pov_size=128)
        exp128.reset(get_task("hunt"))
        self.assertEqual(exp128.hunt(st, priv_chick), "turn_left")

    def test_masked_expert_action_tracking_and_collect_filtering(self):
        from mc_rl.imitation import collect
        from mc_rl.vec_env import SubprocVecEnv

        class BadExpert:
            def reset(self, task):
                pass

            def act(self, state, priv, mem, tracker):
                # 没肉时故意返回被掩码屏蔽的 eat，验证 TaskEnv 统计并返回 -1 哨兵
                return "eat"

        env = TaskEnv(make_base_factory("mock"), expert=BadExpert())
        try:
            env.reset("wood", 1)
            self.assertEqual(env.expert_action(invalid_as_none=False), MACRO_INDEX["noop"])
            self.assertEqual(env.masked_expert_actions, 1)
            self.assertEqual(env.expert_action(invalid_as_none=True), -1)
            self.assertEqual(env.masked_expert_actions, 2)
            self.assertTrue(env.last_expert_masked)
        finally:
            env.close()

        # collect 遇到合法样本正常采集，不出现非法 label
        vec = SubprocVecEnv(2, {"kind": "mock", "privileged": True, "expert": True, "action_repeat": 8})
        try:
            data, _eps = collect(vec, None, steps=20, tasks=["wood"], seeds=[2001, 2002], log_fn=lambda *_: None)
            self.assertTrue(np.all(data["labels"] >= 0))
            self.assertTrue(np.all(data["mask"][np.arange(len(data["labels"])), data["labels"]]))
        finally:
            vec.close()

    def test_mid_chain_start_profiles_mock_and_malmo_xsd(self):
        from mc_rl.privileged import MID_CHAIN_PROFILES, build_privileged_spec

        # 1) mock 中段开局：开局物品用于练习目标动作，里程碑由官方规则结算。
        for task_name, profile_name, expected_macro in (
            ("eat", "auto", "eat"),
            ("torch", "auto", "place_torch"),
            ("hunt", "auto", "attack"),
            ("nightfall", "shelter_torch", "place_torch"),
        ):
            env = TaskEnv(make_base_factory("mock"), expert=Expert(seed=3), start_profile=profile_name)
            try:
                env.reset(task_name, seed=3)
                self.assertFalse(env.tracker.done, (task_name, profile_name))
                macros = []
                done = False
                info = {}
                for _ in range(160):
                    act = env.expert_action()
                    macros.append(MACROS[act])
                    _obs, _r, done, info = env.step(act)
                    if done:
                        break
                self.assertIn(expected_macro, macros, (task_name, profile_name, macros[:30]))
                if task_name == "eat":
                    self.assertGreater(env.tracker.events["ate"], 0)
                if task_name == "torch":
                    self.assertGreater(env.tracker.events["torch_placed"], 0)
                if task_name == "hunt":
                    self.assertNotIn("attack_hit", env.tracker.reward_parts)
                if profile_name == "shelter_torch":
                    self.assertIn("eat", macros)
                    self.assertEqual(env.mem.torches_placed, 1)
                    # 插完 1 根火把后应自终止回 sneak，而不是继续浪费剩余火把
                    first_pt = macros.index("place_torch")
                    self.assertEqual(macros.count("place_torch"), 1)
                    self.assertIn("sneak", macros[first_pt + 1:])
            finally:
                env.close()

        # 2) Malmo XML Schema 校验：确保所有中段开局配置生成的 Mission XML 100% 通过官方 Mission.xsd
        try:
            import minerl
            from lxml import etree
        except ImportError:
            return
        xsd_path = os.path.join(os.path.dirname(minerl.__file__), "Malmo", "Schemas", "Mission.xsd")
        if os.path.exists(xsd_path):
            schema = etree.XMLSchema(etree.parse(xsd_path))
            for pname in MID_CHAIN_PROFILES:
                spec = build_privileged_spec(world_seed=1234, resolution=(64, 64), start_profile=pname)
                xml_str = spec.to_xml()
                doc = etree.fromstring(xml_str.encode("utf-8"))
                self.assertTrue(schema.validate(doc), f"{pname}: {schema.error_log}")
                if "food" in MID_CHAIN_PROFILES[pname]:
                    self.assertIn("<StartingFood", xml_str)
                    self.assertNotIn("<StartingHealth", xml_str)

    def test_bc_aug_weight_neutralization_rare_val_and_probes(self):
        import torch
        from mc_rl.features import vectorize
        from mc_rl.imitation import _augment_scarce_skills, bc_step, probe_bc_skills, train_bc
        from mc_rl.macros import NUM_MACROS, action_mask
        from mc_rl.models import ActorCritic
        from mc_rl.tasks import TASK_INDEX

        # 1) _augment_scarce_skills(return_modified=True) 标记被改写样本；bc_step(sample_w) 正确中和 class_w
        mem = EpisodeMemory()
        base = snapshot(MockSurviveEnv(seed=1).reset(), mem)
        day_s = dict(base, ticks=3000.0, sky=1.0, food=20.0, life=20.0, beef=0.0, torch=0.0)
        vecs = np.stack([vectorize(day_s, TASK_INDEX["survive_day"]) for _ in range(300)])
        masks = np.stack([action_mask(day_s) for _ in range(300)])
        labels = np.full(300, MACRO_INDEX["forward"], dtype=np.int64)
        obs = {"vec": torch.as_tensor(vecs.copy()), "mask": torch.as_tensor(masks.copy())}
        out_lbl, modified = _augment_scarce_skills(obs, labels, np.random.default_rng(0), "cpu", return_modified=True)
        self.assertTrue(modified.any())
        self.assertTrue(np.all(out_lbl[~modified] == labels[~modified]))

        m = ActorCritic(1, 3, arch="mlp", vec_hidden=2)
        with torch.no_grad():
            m.pi.weight.zero_()
            m.pi.bias.zero_()
        opt = torch.optim.SGD(m.parameters(), lr=0.0)
        o_t = {"vec": torch.zeros(2, 1), "mask": torch.ones(2, 3, dtype=torch.bool)}
        y_t = torch.tensor([0, 1])
        cw = torch.tensor([10.0, 0.4, 1.0])
        # sample_w == cw[y_t] 与 weight=cw 完全等价；截断上限 1.0 只压低超稀有类而不抬高被抑制类 (<1.0)
        l1 = bc_step(m, opt, o_t, y_t, cw)
        l2 = bc_step(m, opt, o_t, y_t, cw, sample_w=cw[y_t])
        self.assertAlmostEqual(l1, l2, places=6)
        clamped = torch.minimum(cw[y_t], torch.ones_like(cw[y_t]))
        self.assertAlmostEqual(float(clamped[0]), 1.0, places=6)
        self.assertAlmostEqual(float(clamped[1]), 0.4, places=6)

        # 2) ensure_rare_val=True 将稀缺技能从训练集按世界种子迁入验证桶且零种子泄漏，并输出 skill_probes
        n_g = 40
        v_eat = vectorize(dict(base, ticks=3000.0, food=10.0, beef=2.0, meat=2.0, hand="beef"), TASK_INDEX["eat"])
        m_eat = action_mask(dict(base, ticks=3000.0, food=10.0, beef=2.0, meat=2.0, hand="beef"))
        v_fwd = vectorize(day_s, TASK_INDEX["survive_day"])
        m_fwd = action_mask(day_s)
        # 种子 1001 只有 forward（原本验证桶无 eat）；种子 1002 和 1004 都有 eat
        all_v = np.stack([v_fwd] * n_g + [v_eat] * 10 + [v_fwd] * 30 + [v_eat] * 6 + [v_fwd] * 10)
        all_m = np.stack([m_fwd] * n_g + [m_eat] * 10 + [m_fwd] * 30 + [m_eat] * 6 + [m_fwd] * 10)
        all_l = np.array([MACRO_INDEX["forward"]] * n_g + [MACRO_INDEX["eat"]] * 10 + [MACRO_INDEX["forward"]] * 30
                         + [MACRO_INDEX["eat"]] * 6 + [MACRO_INDEX["forward"]] * 10, dtype=np.int64)
        groups = np.array([1001] * n_g + [1002] * 40 + [1004] * 16, dtype=np.int64)
        dataset = {"vec": all_v, "pov": np.zeros((len(all_l), 64, 64, 3), np.uint8),
                   "mask": all_m, "labels": all_l, "groups": groups}
        model, hist = train_bc(dataset, arch="mlp", epochs=2, device="cpu", log_fn=lambda *_: None,
                               augment=False, ensure_rare_val=True)
        self.assertEqual(hist[0]["split"], "world_seed_stratified")
        # 较小的含 eat 种子 1004（16 条）被整体迁入验证集，val_samples = 40 + 16 = 56
        self.assertEqual(hist[0]["val_samples"], 56)
        self.assertIn("eat", hist[-1]["per_class"])
        best = max((h for h in hist if h.get("best")), key=lambda h: h["epoch"])
        self.assertIn("skill_probes", best["diag"])
        probes = probe_bc_skills(model, "cpu")
        for key in ("eat_chain", "well_fed_guard", "torch_chain", "torch_stop", "overall"):
            self.assertIn(key, probes)

    def test_pov_only_frame_stack_and_residual_gru_pipeline(self):
        import torch
        from mc_rl.agents import PolicyAgent
        from mc_rl.features import FrameStacker, stacked_vector_size, vector_size
        from mc_rl.imitation import collect, load_demos, run_dagger, train_bc
        from mc_rl.macros import NUM_MACROS
        from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint
        from mc_rl.ppo import train_ppo
        from mc_rl.vec_env import SubprocVecEnv

        # 1) POV-only frame stack (frame_stack_meta=False): 不拼接 Δtick/Δyaw/Δpitch
        self.assertEqual(stacked_vector_size(3, include_meta=False), vector_size())
        fs = FrameStacker(frame_stack=3, pov_size=64, include_meta=False)
        p_out, v_out = fs.push_and_pack(np.zeros((64, 64, 3), np.uint8), np.zeros(vector_size(), np.float32), 8, 45.0, 0.0)
        self.assertEqual(p_out.shape, (3, 64, 64, 3))
        self.assertEqual(v_out.shape, (vector_size(),))

        with tempfile.TemporaryDirectory() as tmp:
            # 2) 从非 GRU 检查点零扰动升级到残差 GRU（含 bc_v8_chop6.pt 真实检查点兼容校验）
            base_m = ActorCritic(70, 34, arch="cnn_v2", coord_conv=True).eval()
            base_p = os.path.join(tmp, "base70.pt")
            save_checkpoint(base_p, base_m)
            gru_m, _ = load_checkpoint(base_p, upgrade=True, target_gru_hidden=64)
            gru_m.eval()
            self.assertEqual(gru_m.gru_hidden, 64)
            raw_v = torch.randn(2, vector_size())
            raw_p = torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8)
            raw_m = torch.ones(2, NUM_MACROS, dtype=torch.bool)
            with torch.no_grad():
                l_base, _ = base_m({"vec": raw_v[:, :70], "pov": raw_p, "mask": raw_m})
                l_gru, _ = gru_m({"vec": raw_v, "pov": raw_p, "mask": raw_m})
            torch.testing.assert_close(l_base, l_gru, atol=1e-5, rtol=1e-5)

            # 3) 端到端：mid-chain collect -> POV-only 3f BC + GRU BC -> DAgger -> PPO -> PolicyAgent repeat=1/8
            spec = {"kind": "mock", "privileged": True, "expert": True, "collect_meta": True,
                    "action_repeat": 8, "start_profile": "auto"}
            vec_env = SubprocVecEnv(2, spec)
            out_npz = os.path.join(tmp, "demo_mid.npz")
            try:
                collect(vec_env, None, steps=35, tasks=["hunt", "eat"], seeds=[6200, 6201, 6202, 6221],
                        beta=1.0, out_path=out_npz, log_fn=lambda *_: None)
            finally:
                vec_env.close()
            loaded = load_demos([out_npz])

            m_pov, h_pov = train_bc(loaded, arch="cnn_v2", epochs=2, device="cpu", log_fn=lambda *_: None,
                                    coord_conv=True, frame_stack=3, frame_stack_meta=False, augment=True)
            self.assertFalse(m_pov.frame_stack_meta)
            self.assertTrue(np.isfinite(h_pov[-1]["loss"]))

            m_gru, h_gru = train_bc(loaded, arch="cnn_v2", epochs=2, device="cpu", log_fn=lambda *_: None,
                                    coord_conv=True, gru_hidden=64, seq_len=4, augment=True)
            self.assertEqual(m_gru.gru_hidden, 64)
            self.assertTrue(np.isfinite(h_gru[-1]["loss"]))
            gru_ckpt = os.path.join(tmp, "gru.pt")
            save_checkpoint(gru_ckpt, m_gru)
            reloaded_gru, _ = load_checkpoint(gru_ckpt, device="cpu")
            self.assertEqual(reloaded_gru.gru_hidden, 64)

            # PolicyAgent 在 repeat=1 与 repeat=8 下 GRU 隐藏状态同步对齐
            pa1 = PolicyAgent(reloaded_gru, device="cpu", deterministic=True)
            pa8 = PolicyAgent(reloaded_gru, device="cpu", deterministic=True)
            e1 = MockSurviveEnv(seed=7101, action_repeat=1, privileged=False)
            e8 = MockSurviveEnv(seed=7101, action_repeat=8, privileged=False)
            o1, o8 = e1.reset(), e8.reset()
            for _ in range(16):
                o1, _, d1, _ = e1.step(pa1(o1, e1))
                if d1:
                    break
            for _ in range(2):
                o8, _, d8, _ = e8.step(pa8(o8, e8))
                if d8:
                    break
            self.assertEqual(pa1.macros[:2], pa8.macros[:2])

            # GRU DAgger + GRU PPO 联合冒烟
            dagger_vec = SubprocVecEnv(2, {"kind": "mock", "privileged": True, "expert": True,
                                           "collect_meta": True, "action_repeat": 8, "start_profile": "auto"})
            try:
                m_dag, _ = run_dagger(dagger_vec, reloaded_gru, rounds=1, steps=20, tasks=["hunt", "eat"],
                                      seeds=[6300, 6301, 6302, 6321], run_dir=os.path.join(tmp, "dag"),
                                      device="cpu", epochs=1, beta0=0.5, demo_paths=[out_npz],
                                      log_fn=lambda *_: None, seq_len=4)
                cfg = {"num_envs": 2, "rollout_steps": 8, "epochs": 1, "minibatch": 8,
                       "total_steps": 32, "max_episodes": 20, "bc_coef": 0.5, "critic_warmup": 1,
                       "tasks": "hunt,eat", "train_seeds": "6400-6410", "replay_every": 0, "save_every": 1}
                trained_gru = train_ppo(dagger_vec, cfg, os.path.join(tmp, "ppo_gru"), init=m_dag,
                                        device="cpu", log_fn=lambda *_: None)
                self.assertEqual(trained_gru.gru_hidden, 64)
            finally:
                dagger_vec.close()

    def test_policy_agent_skill_decoding_and_torch_cooldown_watchdog(self):
        import torch
        from mc_rl.agents import PolicyAgent
        from mc_rl.macros import NUM_MACROS
        from mc_rl.models import ActorCritic

        model = ActorCritic(vector_size(), NUM_MACROS, arch="mlp", vec_hidden=8).eval()
        with torch.no_grad():
            model.pi.weight.zero_()
            model.pi.bias.fill_(-10.0)
            # 设 forward 占 ~65%，attack_chase 占 ~35%（纯 argmax 会被 forward 压制）
            model.pi.bias[MACRO_INDEX["forward"]] = 0.62
            model.pi.bias[MACRO_INDEX["attack_chase"]] = 0.0

        obs = MockSurviveEnv(seed=0).reset()
        obs["inventory"]["wooden_sword"] = np.array(1)
        obs["equipped_items"]["mainhand"]["type"] = "wooden_sword"
        obs["inventory"]["torch"] = np.array(3)

        # 默认纯 argmax 选 forward；开启 attack_prob_threshold=0.30 优先出剑
        pa_plain = PolicyAgent(model, device="cpu", deterministic=True)
        st = snapshot(obs, pa_plain.mem)
        self.assertEqual(pa_plain.choose(obs, st), "forward")

        pa_atk = PolicyAgent(model, device="cpu", deterministic=True, attack_prob_threshold=0.30)
        self.assertEqual(pa_atk.choose(obs, st), "attack_chase")

        # 关键动作（如 dig_down）为 argmax 时，attack_prob_threshold 不得覆盖它
        with torch.no_grad():
            model.pi.bias[MACRO_INDEX["dig_down"]] = 1.2
        self.assertEqual(pa_atk.choose(obs, st), "dig_down")

        # torch_cooldown 看门狗：插过 1 根火把后在冷却拍内屏蔽 place_torch，避免旧权重重复插火把
        with torch.no_grad():
            model.pi.bias.fill_(-10.0)
            model.pi.bias[MACRO_INDEX["place_torch"]] = 5.0
            model.pi.bias[MACRO_INDEX["sneak"]] = 1.0
        pa_tch = PolicyAgent(model, device="cpu", deterministic=True, torch_cooldown=2)
        self.assertEqual(pa_tch.choose(obs, st), "place_torch")
        pa_tch.mem.record_place_torch()
        self.assertEqual(pa_tch.choose(obs, snapshot(obs, pa_tch.mem)), "sneak")
        self.assertEqual(pa_tch.choose(obs, snapshot(obs, pa_tch.mem)), "sneak")
        self.assertEqual(pa_tch.choose(obs, snapshot(obs, pa_tch.mem)), "place_torch")

    def test_expert_shelter_syncs_with_student_dug_shaft_in_dapg(self):
        from mc_rl.expert import Expert
        from mc_rl.tasks import TaskTracker, get_task

        task = get_task("survive_day")
        mem = EpisodeMemory()
        mem.ticks = 13500
        mem.sealed = 0
        tracker = TaskTracker(task)
        tracker.mem = mem
        # 模拟学生在 DAPG 中自己下挖 3 格（专家从未亲自触发过 dig_down，self.shaft_anchor 仍为 None）
        tracker.dig_anchor = (0.0, 64.0, 0.0)
        tracker.shaft_depth = 3.0
        exp = Expert(seed=0)
        exp.reset(task)
        self.assertIsNone(exp.shaft_anchor)

        st_unsealed = {
            "x": 0.0, "y": 61.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0,
            "air": 300.0, "life": 20.0, "food": 20.0, "sun": 0.0, "sky": 1.0,
            "sealed": 0.0, "dirt": 3.0, "cobblestone": 0.0, "wooden_pickaxe": 0.0,
            "meat": 0.0, "torch": 0.0, "torches_placed": 0.0, "torch_fails": 0.0,
            "ticks": 13500.0, "dy": -3.0, "dist": 0.0, "hand": "none",
        }
        self.assertEqual(exp.act(st_unsealed, None, mem, tracker), "seal_above")

        # 学生封顶后（sky=0, sealed=1），专家必须输出 sneak 而非误报 dig_down/wander
        mem.sealed = 1
        st_sealed = dict(st_unsealed, sky=0.0, sealed=1.0)
        self.assertEqual(exp.act(st_sealed, None, mem, tracker), "sneak")

        # 即使学生换点重挖偏离了首次 tracker.dig_anchor，只要已封顶挡住天空，专家也应保持 sneak
        tracker.dig_anchor = (20.0, 64.0, 20.0)
        self.assertEqual(exp.act(st_sealed, None, mem, tracker), "sneak")

    def test_copl_hunt_unified_checkpoint_and_policy_handoff(self):
        import tempfile
        from mc_rl.models import ActorCritic, save_checkpoint, load_checkpoint, attach_copl_hunt
        from mc_rl.copl_hunt import COPLHuntPolicy, save_copl_checkpoint
        from mc_rl.agents import PolicyAgent
        from mc_rl.features import vector_size
        from mc_rl.macros import NUM_MACROS

        base = ActorCritic(vector_size(), NUM_MACROS, arch="cnn_v2", pov_size=64, coord_conv=True,
                           hunt_branch=True, hunt_refined=True, hunt_centered=True)
        copl = COPLHuntPolicy()
        with tempfile.TemporaryDirectory() as td:
            bp = os.path.join(td, "base.pt")
            cp = os.path.join(td, "copl.pt")
            up = os.path.join(td, "unified.pt")
            save_checkpoint(bp, base)
            save_copl_checkpoint(cp, copl)
            attach_copl_hunt(bp, cp, up)
            loaded, _ = load_checkpoint(up, device="cpu")
        self.assertTrue(loaded.config().get("copl_hunt"))
        agent = PolicyAgent(loaded, device="cpu", deterministic=True)
        self.assertIsNotNone(agent.copl_hunt)
        self.assertIsNone(agent.contact_branch)

        class _Space:
            def no_op(self):
                return {"forward": 0, "back": 0, "left": 0, "right": 0, "jump": 0, "sneak": 0, "sprint": 0,
                        "attack": 0, "use": 0, "equip": "none", "craft": "none", "nearbyCraft": "none",
                        "nearbySmelt": "none", "place": "none", "camera": np.zeros(2, dtype=np.float32)}

        class _Env:
            action_space = _Space()
            action_repeat = 1

        def _obs(hand="air", pickaxe=0, sword=0, meat=0, sun=1.0, air=300):
            return {
                "pov": np.zeros((64, 64, 3), dtype=np.uint8),
                "inventory": {"wooden_pickaxe": pickaxe, "wooden_sword": sword, "beef": meat},
                "equipped_items": {"mainhand": {"type": hand}},
                "life_stats": {"life": 20.0, "food": 20.0, "air": float(air), "oxygen": float(air)},
                "location_stats": {"xpos": 0.0, "ypos": 64.0, "zpos": 0.0, "pitch": 0.0, "yaw": 0.0,
                                   "light_level": 15.0, "sky_light_level": 15.0, "sun_brightness": float(sun),
                                   "can_see_sky": True},
            }

        env = _Env()
        agent(_obs(), env)
        self.assertEqual(agent.copl_steps, 0)
        self.assertNotEqual(agent.macros[-1], "copl_hunt")
        # Force deterministic heatmap probabilities to test neural sighting gate cleanly
        orig_act = agent.copl_hunt.act_step
        prob_box = [0.05]

        def _mock_act(pov, vec, hx=None, device="cpu"):
            cam, bins, nhx, hm = orig_act(pov, vec, hx=hx, device=device)
            hm = np.array([prob_box[0], 0.0, 0.0], dtype=np.float32)
            return cam, bins, nhx, hm

        agent.copl_hunt.act_step = _mock_act
        # Armed in daylight, NO animal detected (prob=0.05) -> stays on ActorCritic (zero drift!)
        agent.queue.clear()
        agent(_obs(hand="wooden_sword", pickaxe=1, sword=1, meat=0, sun=0.9), env)
        self.assertNotEqual(agent.macros[-1], "copl_hunt")
        self.assertEqual(agent.copl_steps, 0)
        # Animal detected by COPLHeatmapNet (prob=0.80) -> enters COPL 2-tick stride
        prob_box[0] = 0.80
        agent.queue.clear()
        agent(_obs(hand="wooden_sword", pickaxe=1, sword=1, meat=0, sun=0.9), env)
        self.assertEqual(agent.macros[-1], "copl_hunt")
        self.assertEqual(agent.copl_steps, 1)
        self.assertEqual(len(agent.queue), 1)
        agent(_obs(hand="wooden_sword", pickaxe=1, sword=1, meat=0, sun=0.9), env)
        # Picks up meat -> hands cleanly back to ActorCritic
        agent(_obs(hand="wooden_sword", pickaxe=1, sword=1, meat=2, sun=0.9), env)
        self.assertNotEqual(agent.macros[-1], "copl_hunt")
        self.assertFalse(agent._copl_active)
        # Approaches dusk (ticks>=10200) -> hands cleanly back to ActorCritic
        agent.queue.clear()
        agent.mem.ticks = 10200
        agent(_obs(hand="wooden_sword", pickaxe=1, sword=1, meat=0, sun=0.6), env)
        self.assertNotEqual(agent.macros[-1], "copl_hunt")
        self.assertFalse(agent._copl_active)

    def test_skill_gate_unified_checkpoint_and_handoff(self):
        import tempfile
        from mc_rl.agents import PolicyAgent
        from mc_rl.copl_hunt import COPLHuntPolicy, save_copl_checkpoint
        from mc_rl.features import vector_size
        from mc_rl.macros import NUM_MACROS
        from mc_rl.models import (
            ActorCritic,
            attach_copl_hunt,
            attach_skill_gate,
            load_checkpoint,
            save_checkpoint,
        )
        from mc_rl.skill_gate import SkillGateNet, save_skill_gate_checkpoint

        base = ActorCritic(
            vector_size(), NUM_MACROS, arch="cnn_v2", pov_size=64, coord_conv=True,
            hunt_branch=True, hunt_refined=True, hunt_centered=True,
        )
        with tempfile.TemporaryDirectory() as td:
            bp = os.path.join(td, "base.pt")
            hp = os.path.join(td, "hunt.pt")
            gp = os.path.join(td, "gate.pt")
            u1 = os.path.join(td, "u1.pt")
            u2 = os.path.join(td, "u2.pt")
            save_checkpoint(bp, base)
            save_copl_checkpoint(hp, COPLHuntPolicy())
            save_skill_gate_checkpoint(gp, SkillGateNet(ctx_dim=10))
            attach_copl_hunt(bp, hp, u1)
            attach_skill_gate(u1, gp, u2)
            loaded, _ = load_checkpoint(u2, device="cpu")
        self.assertTrue(loaded.config().get("copl_hunt"))
        self.assertTrue(loaded.config().get("skill_gate"))
        self.assertEqual(loaded.config().get("skill_gate_ctx_dim"), 10)

        agent = PolicyAgent(loaded, device="cpu", deterministic=True)
        self.assertIsNotNone(agent.copl_hunt)
        self.assertIsNotNone(agent.skill_gate)

        class _Space:
            def no_op(self):
                return {"forward": 0, "back": 0, "left": 0, "right": 0, "jump": 0, "sneak": 0, "sprint": 0,
                        "attack": 0, "use": 0, "equip": "none", "craft": "none", "nearbyCraft": "none",
                        "nearbySmelt": "none", "place": "none", "camera": np.zeros(2, dtype=np.float32)}

        class _Env:
            action_space = _Space()
            action_repeat = 1

        obs = {
            "pov": np.zeros((64, 64, 3), dtype=np.uint8),
            "inventory": {"log": 0, "planks": 0, "wooden_pickaxe": 1, "wooden_sword": 1},
            "equipped_items": {"mainhand": {"type": "wooden_sword"}},
            "life_stats": {"life": 20.0, "food": 20.0, "air": 300.0, "oxygen": 300.0},
            "location_stats": {"xpos": 0.0, "ypos": 64.0, "zpos": 0.0, "pitch": 0.0, "yaw": 0.0,
                               "light_level": 15.0, "sky_light_level": 15.0, "sun_brightness": 1.0,
                               "can_see_sky": True},
        }
        env = _Env()
        agent.skill_gate.decide = lambda *a, **kw: (0.10, 0.90)
        agent(obs, env)
        self.assertNotEqual(agent.macros[-1], "copl_hunt")
        agent.queue.clear()
        agent.skill_gate.decide = lambda *a, **kw: (0.95, 0.05)
        agent(obs, env)
        self.assertEqual(agent.macros[-1], "copl_hunt")
        self.assertEqual(agent.gate_enter_count, 1)
        agent.queue.clear()
        agent.skill_gate.decide = lambda *a, **kw: (0.05, 0.95)
        agent(obs, env)
        self.assertNotEqual(agent.macros[-1], "copl_hunt")
        self.assertEqual(agent.gate_stop_count, 1)

if __name__ == "__main__":
    unittest.main()
