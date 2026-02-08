"""
PySpaceDyn - Python and MuJoCo Based Spacecraft Dynamics Simulation Framework
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

# Read requirements
def read_requirements(filename):
    requirements_file = this_directory / filename
    if requirements_file.exists():
        return [
            line.strip()
            for line in requirements_file.read_text().splitlines()
            if line.strip() and not line.startswith('#')
        ]
    return []

setup(
    name="pyspacedyn",
    version="0.1.0",
    author="Your Name",
    author_email="pyspacedyn@example.com",
    description="A Python and MuJoCo based spacecraft dynamics simulation framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/PySpaceDyn",
    packages=find_packages(exclude=["tests*", "examples*", "docs*"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements("requirements.txt"),
    extras_require={
        "optional": read_requirements("requirements-optional.txt"),
        "dev": read_requirements("requirements-dev.txt"),
        "all": read_requirements("requirements.txt") +
               read_requirements("requirements-optional.txt") +
               read_requirements("requirements-dev.txt"),
    },
    entry_points={
        "console_scripts": [
            "pyspacedyn=spacedyn.cli:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    keywords="spacecraft dynamics simulation mujoco robotics control",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/PySpaceDyn/issues",
        "Source": "https://github.com/yourusername/PySpaceDyn",
        "Documentation": "https://pyspacedyn.readthedocs.io/",
    },
)
