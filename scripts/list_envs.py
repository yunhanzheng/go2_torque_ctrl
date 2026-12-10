"""List Gymnasium tasks provided by the Go2 torque extension."""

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
