from setuptools import setup

setup(
    name="discontinuation-risk-model",
    version="1.0.0",
    description="Discontinuation Risk Worklist — Training & Scoring Pipeline",
    py_modules=["utils", "train", "predict"],
    python_requires=">=3.11",
    install_requires=[
        "numpy>=2.0.0",
        "pandas>=2.2.2",
        "scikit-learn>=1.5.0",
        "pyyaml>=6.0.1",
        "matplotlib>=3.9.0",
    ],
    extras_require={
        "test": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
        ],
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "ruff>=0.4.0",
        ],
    },
)
