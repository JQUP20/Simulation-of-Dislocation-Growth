"""
Setup script for Dislocation Growth Simulation package
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="dislocation-growth-simulation",
    version="1.0.0",
    author="Dislocation Simulation Team",
    author_email="",
    description="Deep learning-based simulation and analysis of dislocation growth in materials",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/Simulation-of-Dislocation-Growth",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.9",
        ],
    },
    entry_points={
        "console_scripts": [
            "dislocation-simulate=examples.run_simulation:main",
            "dislocation-train=examples.train_model:main",
            "dislocation-visualize=examples.visualize_results:main",
        ],
    },
)
