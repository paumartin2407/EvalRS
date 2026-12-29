from importlib.metadata import version

import evalrs


def test_installed_version_matches_native_version():
    assert evalrs.__version__ == version("evalrs")
