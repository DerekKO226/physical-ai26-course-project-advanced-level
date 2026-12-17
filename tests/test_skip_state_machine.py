"""Timeline of the Color Matching state machine when blocks have no box: they are left out, then the arm goes home.

The modules are loaded with stand-ins for IsaacLab; the arm motion of the parent class is replaced by a marker.
"""
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
SIM = Path(__file__).resolve().parents[1] / "packages/simulator/src/simulator"


@pytest.fixture
def sm_module(monkeypatch):
    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, name, m)

    f = lambda *a, **k: None
    for name in ("isaaclab", "isaaclab.utils", "leisaac", "leisaac.datagen", "leisaac.datagen.state_machine", "simulator",
                 "simulator.tasks", "simulator.tasks.toy_blocks_color_sorting", "simulator.tasks.toy_blocks_color_matching",
                 "smpkg"):
        stub(name)
    stub("isaaclab.managers", EventTermCfg=SimpleNamespace, ManagerTermBase=object)
    stub("isaaclab.utils.math", **{k: f for k in ("axis_angle_from_quat", "matrix_from_quat", "quat_apply", "quat_from_euler_xyz",
                                                 "quat_inv", "quat_mul", "quat_apply_inverse")})
    stub("leisaac.datagen.state_machine.base", StateMachineBase=object)
    stub("smpkg.toy_blocks_collection", _clamp_delta=f, _find_body_index=f, _shortest_quat=f, _yaw_from_quat_wxyz=f)
    inside = dict(BIN_INSIDE_X=(-1, 1), BIN_INSIDE_Y=(-1, 1), BIN_INSIDE_Z=(0, 1))
    stub("simulator.tasks.toy_blocks_color_sorting.toy_blocks_color_sorting_env_cfg", **inside)
    stub("simulator.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg", **inside)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, m)
        spec.loader.exec_module(m)
        return m

    load("simulator.tasks.toy_blocks_color_sorting.sorting", SIM / "tasks/toy_blocks_color_sorting/sorting.py")
    parent = load("smpkg.toy_blocks_color_sorting", SIM / "datagen/state_machine/toy_blocks_color_sorting.py")
    monkeypatch.setattr(parent.ToyBlocksColorSortingStateMachine, "get_action",
                        lambda self, env: (self._current_object_idx, self.phase_name))
    monkeypatch.setattr(parent.ToyBlocksColorSortingStateMachine, "_ee_pos_w", lambda self, robot: torch.zeros(1, 3))
    return load("smpkg.toy_blocks_color_matching", SIM / "datagen/state_machine/toy_blocks_color_matching.py")


def _run(sm, target):
    names = [f"panda_joint{i}" for i in range(1, 8)]
    robot = SimpleNamespace(data=SimpleNamespace(joint_names=names, joint_pos_target=torch.ones(len(target), 7)))
    env = SimpleNamespace(scene={"robot": robot}, num_envs=len(target), device="cpu", sorting_target_bin=torch.tensor(target))
    sm._arm_joint_ids = list(range(7))
    sm.reset()
    out = []
    while not sm.is_episode_done:
        sm.pre_step(env)
        out.append(sm.get_action(env))
        sm.advance()
        assert len(out) < 4000
    return out


@pytest.mark.parametrize("target, blocks", [([2, 0, 1], [0, 1, 2]), ([-1, 0, 1], [1, 2]), ([2, -1, 1], [0, 2]),
                                            ([2, 0, -1], [0, 1]), ([-1, -1, 1], [2]), ([0, -1, -1], [0]), ([-1, -1, -1], [])])
def test_timeline(sm_module, target, blocks):
    sm = sm_module.ToyBlocksColorMatchingStateMachine()
    for _ in range(2):  # the second episode starts clean
        out = _run(sm, [target] * 4)
        moves = [a for a in out if isinstance(a, tuple)]
        home = [a for a in out if not isinstance(a, tuple)]
        assert [b for k, (b, _) in enumerate(moves) if k == 0 or moves[k - 1][0] != b] == blocks
        assert len(moves) == 720 * len(blocks) and all(m[1] == "hover" for m in moves[::720])
        hold, back = sm_module._HOLD_STEPS, sm_module._HOME_STEPS
        assert len(home) == (0 if len(blocks) == 3 else hold + (back if blocks else 0))
        if home:
            rest = torch.tensor([sm_module._FRANKA_REST_JOINT_POS[f"panda_joint{i}"] for i in range(1, 8)])
            assert all(torch.allclose(h[:, :7], rest.expand(4, 7)) and bool((h[:, 7] == 1).all()) for h in home[-hold:])
            if blocks:
                assert (home[0][:, :7] - 1).abs().max() < 0.01  # starts where the arm is


def test_envs_must_leave_out_the_same_blocks(sm_module):
    sm = sm_module.ToyBlocksColorMatchingStateMachine()
    with pytest.raises(RuntimeError):
        _run(sm, [[-1, 0, 1], [0, 1, 2]])
