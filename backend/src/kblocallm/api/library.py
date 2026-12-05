"""Phase 3: the model library + downloads. Spec §5.2, §5.3a, §5.5.

Reads are cheap and cacheable; the catalog is 162 entries on this box and
changes only when something is pulled or deleted.

**Downloads are server-owned on purpose.** `POST /api/v1/pull` with
`stream: true, subscribe: false` hands the job to Lemonade and returns; HELM
then polls `GET /v1/pull/jobs`. That is what makes a 6GB pull survive a
browser refresh — the entire point of §5.5. HELM does NOT proxy the download
stream through itself: doing so would tie the job's life to one HTTP
connection through NPM and Cloudflare, which is precisely the thing that 524s.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from ..advisor_service import HFMetadataService, ModelSourceStore
from ..domain.advisor import compute_fit, decode_quant
from ..domain.drift import DriftReport
from ..domain.hf_quants import group_gguf_files
from ..domain.hf_resolve import RepoConfidence, resolve_repo
from ..domain.library import LabelJoin, build_library, search, unmatched_loaded_models
from ..domain.pool import extract_pool
from ..storage.metadata import MetadataStore
from ..upstream.client import CONTROL, FAST, TRANSFER, LemonadeClient, UpstreamError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/library", tags=["library"])

#: The catalog is 162 entries of mostly-static metadata. It changes on pull
#: and delete, both of which invalidate it explicitly, so a short TTL is just
#: insurance against a change made outside HELM (the CLI).
CATALOG_TTL_SECONDS = 60.0


class DriftFieldOut(BaseModel):
    field: str
    kind: str
    saved: Any = None
    running: Any = None
    benign: bool = False
    note: str | None = None


class DriftOut(BaseModel):
    has_drift: bool
    has_unpersisted: bool
    fields: list[DriftFieldOut] = Field(default_factory=list)


class SettingsOut(BaseModel):
    """One side of §5.3's editor, in the operator's units.

    `ctx_per_slot` is derived server-side by the same code that powers the
    dashboard's Concurrency column. The frontend prefills the form from this
    and never divides anything itself (F4: one implementation, one test table).
    """

    slots: int | None = None
    ctx_per_slot: int | None = None
    ctx_size: int | None = None
    backend: str | None = None
    #: Sampling params lifted out of llamacpp_args into their own fields, so the
    #: editor shows them as labeled inputs and `extra_args` is what remains.
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    extra_args: str = ""


class EntryOut(BaseModel):
    model_id: str
    recipe: str | None = None
    checkpoint: str | None = None
    downloaded: bool = False
    suggested: bool = False
    update_available: bool = False
    size: int | None = None
    max_context_window: int | None = None

    labels: list[str] = Field(default_factory=list)
    raw_labels: list[str] = Field(default_factory=list)
    #: matched / no_labels / unknown. The UI renders "capabilities unknown"
    #: for `unknown` and NEVER an empty badge row (F9).
    label_join: str = LabelJoin.UNKNOWN.value
    #: True when wiring an agent to this model fails SILENTLY (Rule 10).
    strips_tools_silently: bool = False

    loaded: bool = False
    pinned: bool = False
    device: str | None = None

    description: str = ""
    favorite: bool = False
    archived: bool = False
    tags: list[str] = Field(default_factory=list)

    drift: DriftOut | None = None
    saved_settings: SettingsOut | None = None
    running_settings: SettingsOut | None = None


class LibraryOut(BaseModel):
    entries: list[EntryOut] = Field(default_factory=list)
    known_tags: list[str] = Field(default_factory=list)
    total: int = 0
    #: Loaded models with no catalog row — the F9 join failing in the wild.
    #: Surfaced so the operator knows which rows HELM cannot vouch for.
    unmatched_loaded: list[str] = Field(default_factory=list)


def _drift_out(report: DriftReport | None) -> DriftOut | None:
    if report is None:
        return None
    return DriftOut(
        has_drift=report.has_drift,
        has_unpersisted=report.has_unpersisted,
        fields=[
            DriftFieldOut(
                field=f.field, kind=f.kind.value, saved=f.saved,
                running=f.running, benign=f.benign, note=f.note,
            )
            for f in report.fields
        ],
    )


class _CatalogCache:
    def __init__(self) -> None:
        self._value: dict | None = None
        self._at: float = 0.0

    def get(self) -> dict | None:
        if self._value is not None and (time.monotonic() - self._at) < CATALOG_TTL_SECONDS:
            return self._value
        return None

    def put(self, value: dict) -> None:
        self._value, self._at = value, time.monotonic()

    def invalidate(self) -> None:
        self._at = 0.0


def _cache(request: Request) -> _CatalogCache:
    cache = getattr(request.app.state, "catalog_cache", None)
    if cache is None:
        cache = _CatalogCache()
        request.app.state.catalog_cache = cache
    return cache


async def _catalog(request: Request, force: bool = False) -> dict:
    client: LemonadeClient = request.app.state.lemonade
    cache = _cache(request)
    if not force:
        cached = cache.get()
        if cached is not None:
            return cached
    try:
        # NOTE: include_paths is NOT passed (F11). It publishes the host's
        # filesystem layout, and a control plane should not leak that as a
        # side effect of listing models. It is an explicit per-request
        # operator action on the files endpoint only.
        payload = await client.request(
            "GET", "/api/v1/models", params={"show_all": "true"}, timeout=FAST,
        )
    except UpstreamError as e:
        raise HTTPException(status_code=502, detail=f"{e.kind}: {e}")
    cache.put(payload)
    return payload


@router.get("", response_model=LibraryOut)
async def library(
    request: Request,
    text: str = "",
    labels: str = "",
    tags: str = "",
    recipes: str = "",
    downloaded: bool | None = None,
    favorite: bool | None = None,
    loaded: bool | None = None,
    include_archived: bool = False,
) -> LibraryOut:
    """The catalog, joined with loaded state and the operator's own metadata.

    Filtering happens server-side because `domain.library.search` is where the
    §5.3a query semantics are tested. The UI sends intent, not predicates.
    """
    client: LemonadeClient = request.app.state.lemonade
    catalog = await _catalog(request)
    try:
        health = await client.request("GET", "/api/v1/health", timeout=FAST)
    except UpstreamError:
        # Losing health costs the loaded/pinned columns and the drift report.
        # The catalog is still worth showing.
        health = None

    store = MetadataStore(request.app.state.db)
    metadata = store.all()
    entries = build_library(catalog, health, metadata)

    def _split(value: str) -> set[str]:
        return {v.strip() for v in value.split(",") if v.strip()}

    results = search(
        entries,
        text=text,
        labels=_split(labels),
        tags=_split(tags),
        recipes=_split(recipes),
        downloaded=downloaded,
        favorite=favorite,
        loaded=loaded,
        include_archived=include_archived,
    )
    return LibraryOut(
        entries=[
            EntryOut(
                **{
                    k: v for k, v in e.__dict__.items()
                    if k not in ("drift", "label_join", "saved_settings", "running_settings")
                },
                label_join=e.label_join.value,
                strips_tools_silently=e.strips_tools_silently,
                drift=_drift_out(e.drift),
                saved_settings=(
                    SettingsOut(**e.saved_settings.__dict__) if e.saved_settings else None
                ),
                running_settings=(
                    SettingsOut(**e.running_settings.__dict__) if e.running_settings else None
                ),
            )
            for e in results
        ],
        known_tags=store.known_tags(),
        total=len(entries),
        unmatched_loaded=unmatched_loaded_models(catalog, health),
    )


class MetadataBody(BaseModel):
    """All fields optional. Omitted means "leave alone", not "clear"."""

    description: str | None = None
    favorite: bool | None = None
    archived: bool | None = None
    tags: list[str] | None = None


@router.patch("/{model_id:path}/metadata")
def update_metadata(model_id: str, body: MetadataBody, request: Request) -> dict:
    """§5.3a. HELM-local; needs no admin key and touches Lemonade not at all.

    Note this is NOT gated on `has_admin_key`: it writes to HELM's own
    database, not the fleet. A read-only HELM (no admin key) can still be the
    operator's notebook, and refusing that would be gatekeeping for no reason.
    """
    store = MetadataStore(request.app.state.db)
    return store.update(
        model_id,
        description=body.description,
        favorite=body.favorite,
        archived=body.archived,
        tags=body.tags,
    )


@router.get("/export")
def export_metadata(request: Request) -> dict:
    """§5.3a: portable, backup-able. The only copy of the operator's own
    thinking about 161 models — it must be possible to get it out."""
    return MetadataStore(request.app.state.db).export()


@router.post("/import")
def import_metadata(payload: dict, request: Request) -> dict:
    """Additive merge. Deliberately does not delete anything absent from the
    payload — an import is not a restore-to-snapshot, and treating it as one
    would silently destroy tags added since the export."""
    count = MetadataStore(request.app.state.db).import_(payload)
    return {"imported": count}


# ── downloads (§5.5) ────────────────────────────────────────────────────────


def _require_admin(request: Request) -> LemonadeClient:
    client: LemonadeClient = request.app.state.lemonade
    if not client.has_admin_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "HELM has no Lemonade admin key, so pull and delete are unavailable. "
                "Set HELM_LEMONADE_ADMIN_API_KEY in the stack's .env and restart HELM."
            ),
        )
    return client


class PullBody(BaseModel):
    model_name: str
    checkpoint: str | None = None
    recipe: str | None = None
    #: For a split GGUF: every shard's `org/repo:file.gguf` checkpoint, so HELM
    #: downloads them ALL (not just `checkpoint`). Empty/one = ordinary pull.
    shards: list[str] = Field(default_factory=list)
    #: The download's total size in GB, from the quant picker's own fit math.
    #: Drives the pre-download size + disk-space guards. None = unknown (a
    #: built-in pulled by name, where Lemonade resolves the size itself).
    estimated_gb: float | None = None
    #: The explicit second confirm required above the large-download threshold.
    confirm_large: bool = False


HF_MODELS_API = "https://huggingface.co/api/models"


#: A model with at least this many downloads in the last 30 days gets the
#: "popular" 🔥 flag. Absolute (not relative to the result set) so it means the
#: same thing across searches.
_POPULAR_MONTHLY_DOWNLOADS = 10_000


class HFHit(BaseModel):
    id: str
    #: HuggingFace's `downloads` field = downloads in the LAST 30 DAYS (not all
    #: time). That is the "downloads last month" the UI shows.
    downloads: int | None = None
    likes: int | None = None
    updated: str | None = None
    url: str
    #: True when downloads-last-month clears the popularity bar (for the 🔥 flag).
    popular: bool = False
    #: Default `user.`-prefixed name HELM would pull this under (Lemonade
    #: reserves non-user names for its own catalog).
    suggested_name: str


class HFSearchOut(BaseModel):
    query: str
    results: list[HFHit] = Field(default_factory=list)
    #: A network/HF failure is "could not search", not "no results" — the UI
    #: must not render an error as an empty catalog.
    error: str | None = None


@router.get("/hf-search", response_model=HFSearchOut)
async def hf_search(query: str, sort: str = "downloads") -> HFSearchOut:
    """Discover downloadable GGUF models on HuggingFace — parity with Lemonade's
    own search, which HELM's catalog-only search doesn't cover.

    Lemonade exposes no proxy for this (probed: all 404), so — exactly like the
    Advisor's model-card fetch — HELM queries HuggingFace's public API directly.
    Read-only, no admin key. `filter=gguf` keeps it to models Lemonade can
    actually run. `sort` is "downloads" (Popular, default) or "lastModified"
    (Recently updated).
    """
    q = query.strip()
    if len(q) < 2:
        return HFSearchOut(query=query)
    hf_sort = "lastModified" if sort == "lastModified" else "downloads"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            resp = await client.get(
                HF_MODELS_API,
                params={"search": q, "filter": "gguf", "sort": hf_sort,
                        "direction": -1, "limit": 25},
                headers={"User-Agent": "HELM-control-plane"},
            )
    except httpx.HTTPError as e:
        return HFSearchOut(query=query, error=f"Could not reach HuggingFace: {e}")
    if resp.status_code != 200:
        return HFSearchOut(query=query, error=f"HuggingFace returned {resp.status_code}.")

    hits: list[HFHit] = []
    for m in resp.json():
        rid = m.get("id") or m.get("modelId")
        if not rid:
            continue
        base = rid.split("/")[-1]
        dl = m.get("downloads")
        hits.append(HFHit(
            id=rid,
            downloads=dl,
            likes=m.get("likes"),
            updated=m.get("lastModified"),
            url=f"https://huggingface.co/{rid}",
            popular=isinstance(dl, int) and dl >= _POPULAR_MONTHLY_DOWNLOADS,
            suggested_name=f"user.{base}",
        ))
    return HFSearchOut(query=query, results=hits)


def _sanitize_name(s: str) -> str:
    """A Lemonade model name — keep it to [A-Za-z0-9._-]."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", s).strip("-") or "model"


class HFFile(BaseModel):
    filename: str
    quant: str | None = None
    size_gb: float | None = None
    #: Grounded fit against the DETECTED pool (same math the Advisor uses on your
    #: own models), so you can decide before downloading. None when unknowable.
    fit_verdict: str | None = None
    fit_detail: str | None = None
    #: Everything needed to actually pull THIS quant. Lemonade needs a
    #: user.-prefixed name, a `checkpoint` of the form org/repo:filename.gguf
    #: (unambiguous — resolves the exact file), and recipe=llamacpp. Missing the
    #: recipe/variant is why the plain Download 500'd.
    pull_name: str
    checkpoint: str
    recipe: str = "llamacpp"
    #: All files to download for this quant. One for a normal quant; several for
    #: a split GGUF (`-00001-of-00002`), where every shard must be present or the
    #: load fails and evicts the fleet. `checkpoint` points at the first shard;
    #: llama.cpp finds the rest in the same directory once they're all pulled.
    shards: list[str] = Field(default_factory=list)


class HFDetailOut(BaseModel):
    repo: str
    #: The HF README — the model's own words, not an invented description.
    card: str | None = None
    card_note: str | None = None
    files: list[HFFile] = Field(default_factory=list)
    pool_gb: float | None = None
    used_gb: float | None = None


@router.get("/hf-detail", response_model=HFDetailOut)
async def hf_detail(repo: str, request: Request) -> HFDetailOut:
    """Pre-download read for a HuggingFace hit — the honest, grounded subset of
    the Library's per-model capability that CAN apply before you own the model:
    the HF model card (its own README) plus, per GGUF quant, the file size and a
    fit verdict against your detected pool (the same `compute_fit` math used on
    your resident models). No LLM synthesis on ungrounded metadata — quant + fit
    are deterministic, and the card is the model's own text.
    """
    client: LemonadeClient = request.app.state.lemonade

    card: str | None = None
    try:
        card = await HFMetadataService(request.app.state.db).fetch_card(repo)
    except Exception:  # noqa: BLE001 — card is best-effort enrichment
        card = None
    card_note = None if card else "No README published on HuggingFace for this repo."

    # GGUF files + sizes from the repo tree. `recursive=true` is load-bearing:
    # many repos (ISTA Flash-Next, others) organise quants in subdirectories
    # (`IQ3_XXS/...gguf`), and a flat read sees none of them — the "no quants
    # shown, card only" bug.
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as hc:
            resp = await hc.get(
                f"https://huggingface.co/api/models/{repo}/tree/main",
                params={"recursive": "true"},
                headers={"User-Agent": "HELM-control-plane"},
            )
        tree = resp.json() if resp.status_code == 200 else []
    except httpx.HTTPError:
        tree = []

    # Detected pool, for the same fit math the Advisor uses.
    pool_gb = used_gb = None
    try:
        info = await client.request("GET", "/api/v1/system-info", timeout=FAST)
        stats = await client.request("GET", "/api/v1/system-stats", timeout=FAST)
        pool = extract_pool(info, stats)
        pool_gb, used_gb = pool.capacity_gb, pool.used_gb
    except UpstreamError:
        pass

    # Group into real quants: companions dropped, split shards collapsed into one
    # option (summed size, primary = shard 00001). Pure + tested in domain.
    entries: list[tuple[str, int | None]] = []
    for f in tree if isinstance(tree, list) else []:
        if not isinstance(f, dict):
            continue
        path = f.get("path", "")
        size_b = f.get("size")
        entries.append((path, size_b if isinstance(size_b, int) else None))

    base = repo.split("/")[-1]
    files: list[HFFile] = []
    for g in group_gguf_files(entries):
        size_gb = round(g.size_bytes / 1e9, 2) if g.size_bytes else None
        q = decode_quant(g.primary)
        fit = compute_fit(size_gb=size_gb, pool_gb=pool_gb, used_gb=used_gb) if size_gb else None
        tag = q.label if q else g.fallback_label
        files.append(HFFile(
            filename=g.primary,
            quant=q.label if q else None,
            size_gb=size_gb,
            fit_verdict=fit.verdict.value if fit else None,
            fit_detail=fit.detail if fit else None,
            # Unambiguous: org/repo:filename.gguf resolves the exact file. Distinct
            # pull name per quant so two quants of one repo don't collide. For a
            # split, checkpoint is shard 00001 and `shards` carries all of them.
            pull_name=f"user.{_sanitize_name(f'{base}-{tag}')}",
            checkpoint=f"{repo}:{g.primary}",
            shards=[f"{repo}:{s}" for s in g.shards],
        ))
    files.sort(key=lambda x: x.size_gb or 0.0)

    return HFDetailOut(repo=repo, card=card, card_note=card_note,
                       files=files, pool_gb=pool_gb, used_gb=used_gb)


# A pull this big is almost never a single quant — show it and make the operator
# say yes a second time. The 433GB whole-repo incident is the reason.
_LARGE_DOWNLOAD_GB = 50.0
# Refuse a pull that would leave the model-cache disk under this fraction free.
_MIN_FREE_FRACTION = 0.20


async def _guard_download_size(client: LemonadeClient, body: "PullBody") -> None:
    """Refuse/confirm a download by its size and the disk it lands on. Raises a
    409 the UI turns into a second confirm (large) or a clear stop (disk)."""
    gb = body.estimated_gb
    if gb is None or gb <= 0:
        return  # unknown size (built-in by name) — Lemonade resolves it; nothing to guard on

    if gb >= _LARGE_DOWNLOAD_GB and not body.confirm_large:
        raise HTTPException(status_code=409, detail={
            "code": "large_download", "estimated_gb": round(gb, 1),
            "message": (
                f"This download is ~{gb:.1f} GB — that is large, and a whole-repo pull is how 433GB "
                f"once landed on the box. Confirm you want exactly this ({body.model_name}); send "
                f"confirm_large=true to proceed.")})

    # Disk: read the model-cache storage live; refuse if the pull would drop it
    # below the free floor. A read failure does not block (we don't invent a
    # refusal), but it is noted.
    try:
        info = await client.request("GET", "/api/v1/system-info", timeout=FAST)
        store = info.get("model_storage") if isinstance(info, dict) else None
        free = (store or {}).get("free_bytes")
        total = (store or {}).get("total_bytes")
    except UpstreamError:
        return
    if not (isinstance(free, (int, float)) and isinstance(total, (int, float)) and total > 0):
        return
    need = gb * 1e9
    free_after = free - need
    if free_after < _MIN_FREE_FRACTION * total:
        raise HTTPException(status_code=409, detail={
            "code": "insufficient_disk",
            "message": (
                f"Refusing: ~{gb:.1f} GB would leave the model disk under {int(_MIN_FREE_FRACTION*100)}% "
                f"free ({free_after/1e9:.0f} GB of {total/1e9:.0f} GB after the pull). Free space first.")})


@router.post("/pull")
async def pull(body: PullBody, request: Request) -> dict:
    """Start a download. Server-owned, so it survives a browser refresh.

    `stream: true, subscribe: false` is the load-bearing combination (§4.2):
    the job becomes Lemonade's, queryable via /v1/pull/jobs, and it keeps
    running when this request returns and when the operator closes the tab.

    Custom models must use the `user.` namespace (§4.2) to avoid colliding
    with built-ins. We warn rather than rewrite the name: silently renaming
    what the operator typed is its own surprise.
    """
    client = _require_admin(request)
    warnings: list[str] = []

    # --- download guards (HALO, after the 433GB incident) -----------------
    # Size + space, BEFORE the pull starts. HELM only pulls specific checkpoints
    # into Lemonade's managed cache (never a whole repo, never root's cache), but
    # these stop a big pull from filling the disk or going through unannounced.
    await _guard_download_size(client, body)

    # Lemonade's rule (verified against the box): `checkpoint`/`recipe` are ONLY
    # accepted when the model name is `user.`-prefixed — a pull that sends them
    # for a built-in catalog model is a hard 400. So for a built-in (the common
    # case: the Library's Download button on a catalog row), pull BY NAME and let
    # Lemonade resolve the checkpoint from its own catalog. Sending the
    # catalog-provided checkpoint back to Lemonade is exactly what broke the
    # Download button (the 400 surfaced as a 502).
    is_custom = body.model_name.startswith("user.")

    # Which checkpoints to download. A split GGUF needs ALL its shards present or
    # the load fails on the missing one and evicts the fleet, so we pull every
    # shard — primary (00001) LAST, so the final registration lands on the file
    # llama.cpp is handed. A single-shard quant is just `[checkpoint]`.
    #   SAFE to do here: a pull is a DOWNLOAD, not a load — it never evicts. The
    #   worst case of a wrong sequence is a spare registration the operator
    #   deletes, not a fleet wipe (that only happens on a deliberate load).
    #   NOTE: confirm Lemonade's re-pull-same-name semantics in the live test.
    def _order_shards() -> list[str]:
        others = [s for s in body.shards if s and s != body.checkpoint]
        return [*others, body.checkpoint] if body.checkpoint else others

    if is_custom and len(body.shards) > 1:
        checkpoints = _order_shards()
    elif is_custom and body.checkpoint:
        checkpoints = [body.checkpoint]
    else:
        checkpoints = [None]  # built-in: pull by name, no checkpoint
        if not is_custom and (body.checkpoint or body.recipe):
            # A built-in was given a checkpoint/recipe (the frontend passes the
            # catalog checkpoint for convenience). Drop them — Lemonade owns the
            # built-in's checkpoint — and say so rather than 400.
            warnings.append(
                "Pulling the built-in by name; ignored the supplied checkpoint/recipe "
                "(Lemonade resolves those from its own catalog for built-ins). To pull "
                "a custom model with your own checkpoint, prefix the name with 'user.'."
            )

    results: list[Any] = []
    for checkpoint in checkpoints:
        payload: dict[str, Any] = {
            "model_name": body.model_name, "stream": True, "subscribe": False,
        }
        if is_custom and checkpoint:
            payload["checkpoint"] = checkpoint
            if body.recipe:
                payload["recipe"] = body.recipe
        try:
            results.append(await client.request(
                "POST", "/api/v1/pull", admin=True, json_body=payload, timeout=TRANSFER,
            ))
        except UpstreamError as e:
            # Name which shard failed — "shard 2 of 3 failed" is far more
            # actionable than a bare 502 on a multi-file download.
            where = f" (checkpoint {checkpoint})" if checkpoint else ""
            raise HTTPException(status_code=502, detail={"kind": e.kind, "detail": f"{e}{where}"})
    result = results[-1] if len(results) == 1 else {"shards": results}
    if len(checkpoints) > 1:
        warnings.append(
            f"Split GGUF: downloaded {len(checkpoints)} shards. All must finish before this "
            f"model will load; the dashboard shows the download progress for each."
        )

    # Remember where this model came from. Lemonade will report a local file path
    # for it after the download, losing the HF origin; recording the pull-time
    # checkpoint lets the advisor still resolve the real repo (migration 11).
    if body.checkpoint:
        from ..advisor_service import ModelSourceStore
        ModelSourceStore(request.app.state.db).set(
            body.model_name, body.checkpoint, body.recipe)

    _cache(request).invalidate()
    return {"started": True, "result": result, "warnings": warnings}


@router.get("/jobs")
async def jobs(request: Request) -> dict:
    """Download jobs — what makes a server-owned pull survive a browser reload,
    and what the header download indicator polls.

    The live endpoint is `GET /api/v1/downloads` (the spec's `/v1/pull/jobs`
    404s on the shipped Lemonade — verified against the box). Each job carries
    `model_name`, `percent`, `running`, `status`, `error`, and byte counters
    (`overall_bytes_downloaded` / `total_download_size`). We return the raw jobs
    plus a normalized `active` view (running, not complete, no error) so the UI
    does not have to re-derive "what's downloading right now" from a mixed list
    that also holds finished and failed jobs. Download SPEED is not in the
    payload; the client derives it from byte deltas between polls.
    """
    client: LemonadeClient = request.app.state.lemonade
    try:
        raw = await client.request("GET", "/api/v1/downloads", timeout=FAST)
    except UpstreamError as e:
        raise HTTPException(status_code=502, detail={"kind": e.kind, "detail": str(e)})

    jobs_list = raw if isinstance(raw, list) else (raw.get("downloads") or raw.get("jobs") or [])
    active = [
        {
            "id": j.get("id"),
            "model_name": j.get("model_name") or j.get("id"),
            "percent": j.get("percent"),
            "bytes_downloaded": j.get("overall_bytes_downloaded") or j.get("bytes_downloaded"),
            "bytes_total": j.get("total_download_size") or j.get("bytes_total"),
            "status": j.get("status"),
        }
        for j in jobs_list
        if isinstance(j, dict) and j.get("running") and not j.get("complete") and not j.get("error")
    ]
    return {"jobs": jobs_list, "active": active, "active_count": len(active)}


@router.get("/card/{model_id:path}")
async def model_card(model_id: str, request: Request) -> dict:
    """The HuggingFace model card (README) for the download/update preview, so the
    operator can see what a model IS before pulling gigabytes of it.

    HF's JSON metadata carries no usable description; the card README does. We
    resolve the repo the same way Analyze does — from the catalog checkpoint, or
    the checkpoint HELM remembered at pull time when Lemonade now reports a local
    path — then fetch and cache the card. Honest about absence: a custom/local
    model with no HF repo returns no card, not an invented one.
    """
    client: LemonadeClient = request.app.state.lemonade
    # Find the model's checkpoint from the catalog.
    checkpoint = None
    try:
        payload = await client.request(
            "GET", "/api/v1/models", params={"show_all": "true"}, timeout=FAST)
        for m in payload.get("data", []):
            if isinstance(m, dict) and m.get("id") == model_id:
                checkpoint = m.get("checkpoint")
                break
    except UpstreamError:
        pass

    resolution = resolve_repo(checkpoint, model_id)
    if not (resolution.confidence is RepoConfidence.EXPLICIT and resolution.repo_id):
        remembered = ModelSourceStore(request.app.state.db).get(model_id)
        if remembered:
            resolution = resolve_repo(remembered, model_id)
    if not (resolution.confidence is RepoConfidence.EXPLICIT and resolution.repo_id):
        return {"repo_id": None, "card": None,
                "note": "No HuggingFace repo for this model, so there is no card to show "
                        "(a custom or local-file model)."}

    card = await HFMetadataService(request.app.state.db).fetch_card(resolution.repo_id)
    return {
        "repo_id": resolution.repo_id,
        "card": card,
        "note": None if card else "HuggingFace has no README card for this repo.",
    }


class DeleteBody(BaseModel):
    model_name: str
    #: Deleting weights is irreversible and can be 20GB of re-download over a
    #: home link. An explicit confirm is the cheapest possible guard.
    confirm: bool = False
    #: Show what deletion WOULD remove (and what would block it) without
    #: touching anything. The safe way to answer "is this safe to delete?".
    dry_run: bool = False


@router.post("/delete")
async def delete(body: DeleteBody, request: Request) -> dict:
    """Delete a registered model. Irreversible, so it is guarded hard.

    Lemonade's delete removes the WEIGHTS FILE, not just the registration — and
    two registrations can point at the SAME checkpoint (the live case: the stray
    `Gemma-4-26B-A4B-it-GGUF` and prod `-MTP-GGUF` both use
    `unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M`). So before deleting anything HELM
    cross-checks the checkpoint against every other registration and REFUSES when
    it is shared — deleting it would pull the weights out from under the other
    model. It also refuses a loaded or pinned model, and `dry_run` reports exactly
    what would happen without touching a thing.
    """
    # A real delete is a management write — refuse early and clearly without the
    # key, like every other write. A DRY-RUN only reads (catalog + health), so it
    # is allowed on a read-only HELM: that is the safe preview.
    if not body.dry_run:
        _require_admin(request)
    client: LemonadeClient = request.app.state.lemonade

    # Registry: the target plus everything that could share its checkpoint.
    try:
        catalog = await client.request(
            "GET", "/api/v1/models", params={"show_all": "true"}, timeout=FAST)
    except UpstreamError as e:
        raise HTTPException(status_code=502, detail={"kind": e.kind, "detail": str(e)})
    entries = catalog.get("data", catalog) if isinstance(catalog, dict) else catalog
    entries = [m for m in (entries or []) if isinstance(m, dict)]
    target = next((m for m in entries if m.get("id") == body.model_name), None)
    if target is None:
        raise HTTPException(status_code=404, detail={
            "code": "not_registered",
            "message": f"{body.model_name} is not a registered model; nothing to delete."})

    checkpoint = target.get("checkpoint")
    size_gb = target.get("size")
    # Other registrations on the SAME checkpoint file. Deleting the file breaks
    # every one of them, so a shared checkpoint is a hard refusal.
    shared_with = sorted(
        m.get("id") for m in entries
        if m.get("id") != body.model_name and checkpoint and m.get("checkpoint") == checkpoint
    )

    # Loaded / pinned state, from health (best-effort; a read failure must not
    # let a delete through, so a loaded check that can't run becomes a blocker).
    is_loaded = is_pinned = False
    health_read_failed = False
    try:
        health = await client.request("GET", "/api/v1/health", timeout=FAST)
        rec = next((m for m in (health.get("all_models_loaded") or [])
                    if isinstance(m, dict) and m.get("model_name") == body.model_name), None)
        if rec is not None and rec.get("loaded") is not False:
            is_loaded = True
            is_pinned = rec.get("pinned") is True
    except UpstreamError:
        health_read_failed = True
        logger.warning("Could not read loaded state before delete of %s", body.model_name)

    # Blockers, most-severe first. Each is a hard refusal (shared/loaded/pinned
    # can never be overridden by confirm) — confirm only gates the file removal.
    blockers: list[dict[str, Any]] = []
    if shared_with:
        blockers.append({"code": "shared_checkpoint", "shared_with": shared_with,
                         "message": (
            f"The weights file {checkpoint} is also used by: {', '.join(shared_with)}. Deleting "
            f"would remove files those models need, so HELM refuses — and Lemonade has no "
            f"delete-registration-only option. Note this registration frees NO disk if deleted "
            f"(the file is shared), so to declutter the list, archive it instead of deleting.")})
    if is_loaded:
        blockers.append({"code": "loaded", "message":
            f"{body.model_name} is currently LOADED. Unload it before deleting its weights."})
    if is_pinned:
        blockers.append({"code": "pinned", "message":
            f"{body.model_name} is PINNED. Unpin (and unload) it before deleting."})
    if health_read_failed:
        blockers.append({"code": "state_unknown", "message":
            "HELM could not read the fleet state, so it cannot confirm this model is not "
            "loaded or pinned. Refusing to delete blind."})

    plan = {
        "model_name": body.model_name,
        "checkpoint": checkpoint,
        "size_gb": size_gb,
        "shared_with": shared_with,
        "loaded": is_loaded,
        "pinned": is_pinned,
        # With no sharers and no blockers, the weights file is what goes.
        "would_remove_weights": not shared_with,
    }

    if body.dry_run:
        return {"dry_run": True, "blocked": bool(blockers), "blockers": blockers, "plan": plan}

    if blockers:
        # 409: a gate, not a 500. The body carries every reason + the plan.
        raise HTTPException(status_code=409, detail={
            "code": blockers[0]["code"], "blockers": blockers, "plan": plan,
            "message": blockers[0]["message"]})

    if not body.confirm:
        raise HTTPException(status_code=409, detail={
            "code": "needs_confirmation", "plan": plan,
            "message": (
                f"Deleting {body.model_name} removes its weights ({size_gb} GB) from disk. This "
                f"cannot be undone and re-downloading may be many GB. Send confirm=true to proceed.")})

    # The actual removal is a management write — now the admin key is required.
    client = _require_admin(request)
    try:
        result = await client.request(
            "POST", "/api/v1/delete", admin=True,
            json_body={"model_name": body.model_name}, timeout=CONTROL,
        )
    except UpstreamError as e:
        # Extra-models-dir models are user-managed; Lemonade refuses them by
        # design ("Cannot delete extra models via API"). That is not a HELM
        # failure — surface the reason + the path, not a raw 502.
        msg = str(e).lower()
        if "extra models" in msg or "user-managed" in msg or "extra-models" in msg:
            return {"deleted": False, "model_name": body.model_name, "extra_models_dir": True,
                    "note": (
                        f"{body.model_name} lives in Lemonade's extra-models-dir (user-managed: "
                        f"{checkpoint}). Lemonade won't delete it via its API — remove the file on "
                        f"the box, in the extra models directory.")}
        raise HTTPException(status_code=502, detail={"kind": e.kind, "detail": str(e)})

    _cache(request).invalidate()

    # Read-back: trust nothing (house rule). Lemonade can return success and
    # still leave the model registered — its delete removes files from its OWN
    # managed storage, so a model whose weights live elsewhere (a localai path
    # like /mnt/nvme-apps/.../localai/models/...) is accepted but not removed.
    # Reporting a false "deleted" is the exact confident-wrong this avoids.
    try:
        after = await client.request(
            "GET", "/api/v1/models", params={"show_all": "true"}, timeout=FAST)
        a_entries = after.get("data", after) if isinstance(after, dict) else after
        still_registered = any(
            isinstance(m, dict) and m.get("id") == body.model_name for m in (a_entries or []))
    except UpstreamError:
        still_registered = False  # can't verify; don't manufacture a failure either

    if still_registered:
        return {"deleted": False, "model_name": body.model_name,
                "note": (
                    f"Lemonade accepted the delete but {body.model_name} is STILL registered. Its "
                    f"weights are outside Lemonade's managed storage (checkpoint: {checkpoint}), so "
                    f"Lemonade's delete can't remove them — it only deletes files it owns. Remove it "
                    f"at the source (e.g. the localai models directory), or leave it: an external "
                    f"registration costs no Lemonade disk."),
                "result": result}
    return {"deleted": True, "removed": {"checkpoint": checkpoint, "size_gb": size_gb},
            "result": result}
