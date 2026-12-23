"""Shared fixtures for the Syndirella test suite.

The working directory is suite-wide state, and placement code moves it:
``SlipperFitter.setup_Fragmenstein`` does ``os.chdir(output_path)`` and never
comes back, so any test that reaches placement -- directly, or through
``run_pipeline`` -- leaves the whole process somewhere else. Tests that resolve
fixtures relative to ``os.getcwd()`` then read from the wrong directory, and
tests whose temp directory has since been deleted fail even earlier, because
``os.getcwd()`` itself raises ``FileNotFoundError`` when the directory it names
is gone.

Both faults are ordering-dependent and neither is the fault of the test that
reports them, which makes them expensive to diagnose: a file can pass on its
own and fail in the suite. The fixture below returns every test to the
directory the suite started in, so no test can be sabotaged by one that ran
before it.
"""

import os

import pytest


@pytest.fixture(scope="session")
def suite_start_cwd() -> str:
    """The directory pytest was started from, captured before any test runs."""
    return os.getcwd()


@pytest.fixture(autouse=True)
def _restore_cwd(suite_start_cwd: str):
    """Put the working directory back after every test.

    The restore is unconditional rather than conditional on having moved,
    because the check itself can fail: if a test left the process inside a
    directory that was then deleted, ``os.getcwd()`` raises instead of
    returning a path to compare.
    """
    yield
    try:
        if os.getcwd() == suite_start_cwd:
            return
    except OSError:
        pass  # cwd is gone; chdir back regardless
    os.chdir(suite_start_cwd)
