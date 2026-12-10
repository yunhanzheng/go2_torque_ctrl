"""Build and install the Go2 torque-control Isaac Lab extension package."""

from pathlib import Path

import toml
from setuptools import find_packages, setup

EXTENSION_ROOT = Path(__file__).resolve().parent
PACKAGE = toml.loads((EXTENSION_ROOT / "config" / "extension.toml").read_text())["package"]

setup(
    name="go2_torque_ctrl",
    packages=find_packages(),
    version=PACKAGE["version"],
    description=PACKAGE["description"],
    author=PACKAGE["author"],
    maintainer=PACKAGE["maintainer"],
    url=PACKAGE.get("repository") or None,
    keywords=PACKAGE["keywords"],
    python_requires=">=3.10",
    include_package_data=True,
    zip_safe=False,
)
