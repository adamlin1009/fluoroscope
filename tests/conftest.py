"""Keep routine tests away from the reviewer's held-out study split."""

from functools import wraps
from inspect import signature

import pytest

from fluoroscope.reviewer import data


def pytest_configure(config):
    # Install before collection so direct imports in tests and Study share the guard.
    make_cases = data.make_cases
    params = signature(make_cases)

    @wraps(make_cases)
    def guarded(*args, **kwargs):
        call = params.bind(*args, **kwargs)
        call.apply_defaults()
        if call.arguments["seed"] in (1701, -1701) and not call.arguments["dev_only"]:
            pytest.fail("Use dev_only=True or a fixture data seed in reviewer tests")
        return make_cases(*args, **kwargs)

    patch = pytest.MonkeyPatch()
    patch.setattr(data, "make_cases", guarded)
    config.add_cleanup(patch.undo)
