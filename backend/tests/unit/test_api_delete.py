"""Delete guards: shared-checkpoint refusal, loaded/pinned refusal, dry-run.

Modelled on the real incident: the stray `Gemma-4-26B-A4B-it-GGUF` and prod
`Gemma-4-26B-A4B-it-MTP-GGUF` share the weights file
`unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M`. Delete must never remove a file
another registration uses.
"""
from __future__ import annotations

import pytest
from starlette.testclient import TestClient

SHARED_CK = "unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M"


class StubClient:
    def __init__(self):
        self._admin = True
        self.deleted: list[str] = []
        # Registry: the shared pair + a standalone model + a loaded/pinned one.
        self.catalog = [
            {"id": "Gemma-4-26B-A4B-it-GGUF", "checkpoint": SHARED_CK, "size": 16.9, "downloaded": True},
            {"id": "Gemma-4-26B-A4B-it-MTP-GGUF", "checkpoint": SHARED_CK, "size": 17.3, "downloaded": True},
            {"id": "Solo-7B-GGUF", "checkpoint": "org/solo:Q4", "size": 4.2, "downloaded": True},
            {"id": "Loaded-3B", "checkpoint": "org/loaded:Q4", "size": 2.0, "downloaded": True},
        ]
        self.loaded = [{"model_name": "Loaded-3B", "loaded": True, "pinned": False}]
        #: When True, delete returns success but does NOT remove the registration
        #: (models whose files live outside Lemonade's managed storage). The
        #: read-back must catch this and report deleted:false.
        self.delete_noops = False
        #: When set, /delete raises Lemonade's extra-models refusal.
        self.delete_extra_models_error = False

    @property
    def has_admin_key(self) -> bool:
        return self._admin

    async def request(self, method, path, *, admin=False, timeout=None, json_body=None, params=None):
        if "/models" in path:
            return {"data": self.catalog}
        if path.endswith("/health"):
            return {"all_models_loaded": self.loaded}
        if path.endswith("/api/v1/delete"):
            name = (json_body or {}).get("model_name")
            self.deleted.append(name)
            if self.delete_extra_models_error:
                from kblocallm.upstream.client import UpstreamError, UpstreamErrorKind
                raise UpstreamError(kind=UpstreamErrorKind.REJECTED, status_code=502,
                                    message="Cannot delete extra models via API. Models in "
                                            "--extra-models-dir are user-managed.")
            if not self.delete_noops:
                # A real delete removes the registration (so the read-back sees it gone).
                self.catalog = [m for m in self.catalog if m.get("id") != name]
            return {"ok": True}
        return {"ok": True}

    async def aclose(self):
        pass


@pytest.fixture
def client(data_dir):
    from kblocallm.main import create_app
    app = create_app()
    with TestClient(app) as c:
        app.state.lemonade = StubClient()
        c.post("/api/v1/auth/setup", json={"password": "a-long-enough-pw"})
        c.stub = app.state.lemonade
        yield c


def _delete(client, name, **kw):
    return client.post("/api/v1/library/delete", json={"model_name": name, **kw})


def test_shared_checkpoint_is_refused_and_deletes_nothing(client):
    r = _delete(client, "Gemma-4-26B-A4B-it-GGUF", confirm=True)
    assert r.status_code == 409
    d = r.json()["detail"]
    assert d["code"] == "shared_checkpoint"
    assert d["blockers"][0]["shared_with"] == ["Gemma-4-26B-A4B-it-MTP-GGUF"]
    assert client.stub.deleted == []          # nothing removed


def test_dry_run_shows_the_plan_without_deleting(client):
    r = _delete(client, "Gemma-4-26B-A4B-it-GGUF", dry_run=True)
    assert r.status_code == 200
    j = r.json()
    assert j["dry_run"] is True and j["blocked"] is True
    assert j["plan"]["shared_with"] == ["Gemma-4-26B-A4B-it-MTP-GGUF"]
    assert j["plan"]["would_remove_weights"] is False   # shared -> file kept
    assert j["plan"]["size_gb"] == 16.9
    assert client.stub.deleted == []


def test_loaded_model_is_refused(client):
    r = _delete(client, "Loaded-3B", confirm=True)
    assert r.status_code == 409 and r.json()["detail"]["code"] == "loaded"
    assert client.stub.deleted == []


def test_pinned_model_is_refused(client):
    client.stub.loaded = [{"model_name": "Loaded-3B", "loaded": True, "pinned": True}]
    r = _delete(client, "Loaded-3B", confirm=True)
    codes = {b["code"] for b in r.json()["detail"]["blockers"]}
    assert r.status_code == 409 and "pinned" in codes


def test_unregistered_model_is_404(client):
    r = _delete(client, "does-not-exist", confirm=True)
    assert r.status_code == 404 and r.json()["detail"]["code"] == "not_registered"


def test_standalone_model_needs_confirm_then_deletes(client):
    # No sharers, not loaded: the only gate is confirm.
    assert _delete(client, "Solo-7B-GGUF").status_code == 409   # needs_confirmation
    assert client.stub.deleted == []
    r = _delete(client, "Solo-7B-GGUF", confirm=True)
    assert r.status_code == 200 and r.json()["deleted"] is True
    assert client.stub.deleted == ["Solo-7B-GGUF"]


def test_standalone_dry_run_would_remove_weights(client):
    j = _delete(client, "Solo-7B-GGUF", dry_run=True).json()
    assert j["blocked"] is False
    assert j["plan"]["would_remove_weights"] is True and j["plan"]["size_gb"] == 4.2


def test_extra_models_dir_refusal_is_a_clean_message_not_a_502(client):
    """Lemonade refuses extra-models-dir deletes by design. HELM surfaces the
    reason + path, not a raw 502."""
    client.stub.delete_extra_models_error = True
    r = _delete(client, "Solo-7B-GGUF", confirm=True)
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] is False and body.get("extra_models_dir") is True
    assert "extra-models" in body["note"].lower() or "extra models" in body["note"].lower()


def test_a_noop_delete_is_reported_honestly_not_as_deleted(client):
    """The silent-failure bug: Lemonade accepts the delete (external-path model)
    but removes nothing, so the model is still registered. HELM must read back
    and report deleted:false with a reason — never a false 'deleted'."""
    client.stub.delete_noops = True
    r = _delete(client, "Solo-7B-GGUF", confirm=True)
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] is False
    assert "still" in body["note"].lower() and "Solo-7B-GGUF" in body["note"]
