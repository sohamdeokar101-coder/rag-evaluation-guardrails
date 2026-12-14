import hashlib

import numpy as np
import pytest

from src.text import tokenize


def _fake_embed(texts):
    """Offline stand-in for a sentence embedder: hashed bag of words, L2-normalised."""
    out = []
    for t in texts:
        v = np.zeros(256)
        for tok in tokenize(t):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
        n = np.linalg.norm(v)
        out.append((v / n if n else v).tolist())
    return out


@pytest.fixture
def fake_embed():
    return _fake_embed


@pytest.fixture
def chunks():
    return [
        {
            "chunk_id": "c1",
            "source": "ops.txt",
            "page": 1,
            "text": "Error ERR-9021 triggers automatic database failover within 30 seconds.",
        },
        {
            "chunk_id": "c2",
            "source": "ops.txt",
            "page": 2,
            "text": "Restart the acme-service deployment when memory use exceeds 85 percent.",
        },
        {
            "chunk_id": "c3",
            "source": "hr.txt",
            "page": 1,
            "text": "Holiday requests must be approved by a manager two weeks in advance.",
        },
    ]
