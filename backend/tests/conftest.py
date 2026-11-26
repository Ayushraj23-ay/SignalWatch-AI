import os
import sys
import tempfile
from pathlib import Path

import pytest

_tmp = tempfile.mkdtemp(prefix="signalwatch-test-")
os.environ["SIGNALWATCH_DATABASE_URL"] = f"sqlite:///{Path(_tmp) / 'test.db'}"
os.environ["SIGNALWATCH_CACHE_DIR"] = str(Path(_tmp) / "cache")
os.environ.setdefault("SIGNALWATCH_MAX_UPLOAD_BYTES", "200000")
os.environ.setdefault("SIGNALWATCH_MAX_ROWS", "2000")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


def make_csv(rows, header="text,timestamp,source") -> bytes:
    return ("\n".join([header] + rows) + "\n").encode("utf-8")


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
