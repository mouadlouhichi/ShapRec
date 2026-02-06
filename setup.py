from setuptools import setup, find_packages

setup(
    name="shapleyrec",
    version="0.1.0",
    description="Shapley value based explainable recommender system",
    packages=find_packages(exclude=["notebooks", "paper", "results", "datasets"]),
    python_requires=">=3.8",
    install_requires=[
        "torch",
        "numpy",
        "pandas",
        "tqdm",
        "matplotlib",
        "seaborn",
        "scipy",
        "scikit-learn",
    ],
)
