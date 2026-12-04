"""Every test's temp files live under one directory that is removed when the session ends (they piled up in /tmp)."""
import _tmpdir  # noqa: F401


import os, pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_environ():
    # tests set PLAN_* with os.environ.update; without this they leak into every later test file
    saved = dict(os.environ)
    yield
    os.environ.clear(); os.environ.update(saved)
