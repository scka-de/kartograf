from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest

from cartograph.core import embeddings


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "EMBEDDING_CACHE_DIR", tmp_path)
    monkeypatch.setattr(embeddings, "load_dotenv", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    return tmp_path


def test_local_cache_cannot_mask_gemini_after_key_is_configured(
    isolated_cache, monkeypatch
):
    remote_matrix = np.ones((1, embeddings.EMBEDDING_DIM))
    remote = AsyncMock(return_value=remote_matrix)
    monkeypatch.setattr(embeddings, "_embed_with_gemini", remote)

    local = asyncio.run(embeddings.embed_texts(["sample text"], "same"))
    np.testing.assert_array_equal(
        asyncio.run(embeddings.embed_texts(["sample text"], "same")), local
    )
    remote.assert_not_awaited()

    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-key")
    np.testing.assert_array_equal(
        asyncio.run(embeddings.embed_texts(["sample text"], "same")), remote_matrix
    )
    np.testing.assert_array_equal(
        asyncio.run(embeddings.embed_texts(["sample text"], "same")), remote_matrix
    )
    remote.assert_awaited_once()

    monkeypatch.delenv("GOOGLE_API_KEY")
    np.testing.assert_array_equal(
        asyncio.run(embeddings.embed_texts(["sample text"], "same")), local
    )


def test_remote_failure_is_not_cached_and_legacy_cache_is_not_reused(
    isolated_cache, monkeypatch
):
    legacy_path = isolated_cache / "same.npy"
    legacy_matrix = np.full((1, embeddings.EMBEDDING_DIM), 42.0)
    np.save(legacy_path, legacy_matrix)
    remote_matrix = np.ones((1, embeddings.EMBEDDING_DIM))
    remote = AsyncMock(side_effect=[RuntimeError("temporary failure"), remote_matrix])
    monkeypatch.setattr(embeddings, "_embed_with_gemini", remote)
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-key")

    fallback = asyncio.run(embeddings.embed_texts(["sample text"], "same"))
    np.testing.assert_array_equal(fallback, embeddings._embed_locally(["sample text"]))
    np.testing.assert_array_equal(
        asyncio.run(embeddings.embed_texts(["sample text"], "same")), remote_matrix
    )
    np.testing.assert_array_equal(
        asyncio.run(embeddings.embed_texts(["sample text"], "same")), remote_matrix
    )
    assert remote.await_count == 2
    np.testing.assert_array_equal(np.load(legacy_path), legacy_matrix)
