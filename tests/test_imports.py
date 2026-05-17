"""Smoke test: package imports cleanly with new dependencies."""


def test_package_imports():
    import rodbn_transformer  # noqa: F401


def test_third_party_imports():
    import transformers  # noqa: F401
    import peft  # noqa: F401
    import accelerate  # noqa: F401
    import matplotlib  # noqa: F401
