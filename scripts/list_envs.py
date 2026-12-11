"""List Gymnasium tasks provided by the Go2 torque extension."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PACKAGE_ROOT = os.path.join(_REPO_ROOT, "source", "go2_torque_ctrl")
for _path in (_PACKAGE_ROOT, _REPO_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from isaaclab.app import AppLauncher


def main():
    launcher = AppLauncher(headless=True)
    try:
        import gymnasium as gym

        import go2_torque_ctrl  # noqa: F401

        for spec in sorted(gym.registry.values(), key=lambda spec: spec.id):
            env_cfg = spec.kwargs.get("env_cfg_entry_point", "")
            if isinstance(env_cfg, str) and env_cfg.startswith("go2_torque_ctrl.tasks."):
                print(f"{spec.id:<52} {env_cfg}")
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
