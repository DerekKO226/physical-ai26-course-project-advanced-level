"""Research runner. Keep course rollout and SmolVLA inference, skip unused inputs."""
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["COURSE_ROOT"]) / "scripts"))
import rollout as course
import torch


class CachedPolicy(course.LeRobotSyncPolicy):
    verified = 0

    def get_action(self, observation_dict):
        p = self.policy
        if (p.config.type != "smolvla" or p.config.adapt_to_pi_aloha
                or set(p._queues) != {"action"} or p.config.n_action_steps != 50):
            raise RuntimeError("Requires standard SmolVLA with only a 50-step action queue")
        q = p._queues["action"]
        if not q:
            return super().get_action(observation_dict)
        if self.verified < 49:
            # Replay one cached step with empty input, then restore the queue
            # and use the original course action. Verify every slot exactly.
            saved = q.copy()
            candidate = self._predict_lerobot_actions({})
            p._queues["action"] = saved
            actual = super().get_action(observation_dict)
            torch.testing.assert_close(candidate.cpu(), actual, rtol=0, atol=0)
            self.verified += 1
            if self.verified == 49:
                print("Verified 49 queued steps against original course actions", flush=True)
            return actual
        return torch.from_numpy(self._convert_actions_to_leisaac(self._predict_lerobot_actions({})))


if __name__ == "__main__":
    course.LeRobotSyncPolicy = CachedPolicy
    try:
        course.main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
