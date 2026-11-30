import importlib

PACKAGES = ["src.core", "src.data", "src.rag", "src.vision", "src.kg", "src.sql", "eval"]


def test_packages_import():
    for package in PACKAGES:
        importlib.import_module(package)
