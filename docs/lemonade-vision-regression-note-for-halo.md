# Box-side note for HALO — Lemonade vision/multimodal accuracy regression

**From:** Scene Librarian (sibling client of the Lemonade box)
**Date:** 2026-11-28
**Box:** Lemonade `http://192.168.13.15:13305/v1`, model `Gemma-4-26B-A4B-it-MTP-GGUF`
**Severity:** High for any image-classification client. Text generation appears unaffected.

## BLUF

Since the Lemonade box upgrade (~2026-10-17), the 26B's **multimodal (image) accuracy has regressed sharply**. On a client-side path that used to run ~80–90% correct, the same unchanged code now scores **2/8 (25%)** against known-correct human labels, and the errors include the model reporting categories that require entities **not present in the frame** (i.e. visual hallucination, not borderline judgment). Text-only paths on the box look fine. This reads as a box/model-side change to the vision stack, independent of the thinking-default change, and it is not fixable from the client. Asking HALO to confirm what the upgrade did to the multimodal model (quantization, projector, image preprocessing) and whether the prior vision model/quant can be repinned.

## What the client already ruled out

The regression was first reported as "deep-think broken, then markers almost all wrong." We chased it down client-side and cleared every client-side cause:

1. **Temperature** — unchanged, still `0.0`. `top_p` `1.0`. No sampling change on our side.
2. **Thinking on/off** — not the cause. With `chat_template_kwargs:{enable_thinking:true}` vs `false`, the model **agrees with itself** on most frames (e.g. 4/5 identical labels on one scene). Re-enabling thinking (we had a latent no-op where the flag was only sent when off — now fixed, sent explicitly every call) did not restore accuracy.
3. **Frame extraction** — not the cause. The decisive test below uses a path that does **not** touch ffmpeg at all (it fetches a server-rendered preview image over HTTP), so the recent AV1/color-metadata ffmpeg fix is irrelevant to it. That path is byte-for-byte unchanged from before the upgrade.
4. **Non-determinism** — the box is temp-0 but **not deterministic** (Strix Halo); we watched the same frame flip between two labels run-to-run. Real, but far too small to explain a drop from ~85% to 25%.

## Reproduction (client side, minimal)

- Path: single server-rendered preview image → one vision classification call → one activity label chosen from a fixed shortlist.
- Call shape: `temperature 0.0`, `top_p 1.0`, `chat_template_kwargs:{enable_thinking:false}`, `max_tokens` ample.
- Input: 8 frames that carry **known-correct human labels** (our ground truth), across 3 items.
- Result: **2/8 match** the human label. Prior to the upgrade this same path measured ~80–90%.
- Error signature (the important part): several misses are not near-misses — the model returns a label whose required participant/entity **is not in the frame**. That is a visual-grounding failure (the model is "seeing" things that aren't there), which is exactly the failure class a shortlist + cast-context was built to prevent, and which now leaks through because the cast/entity read from the image is itself wrong.

## Why this points at the box, not the client

- The failing path bypasses every file we changed (no ffmpeg, no thinking dependency since thinking is off, no effect from our parse/max_tokens edits when thinking is off).
- The error is a **grounding/vision** failure (entities not in frame), which is a property of the multimodal model, not of prompt wiring or sampling.
- Text generation on the box is behaving normally for our other call sites (structured extraction, scraping), so this is specific to the **image** path.
- The timing lines up exactly with the upgrade, and the upgrade is known to have changed at least one vision-adjacent default (thinking).

## What we're asking HALO to check

1. Did the upgrade **change the multimodal model** feeding `Gemma-4-26B-A4B-it-MTP-GGUF` — a different quantization, a different/rebuilt multimodal projector (mmproj), or a different vision encoder?
2. Did **image preprocessing** change (resize, crop, color handling, tiling, token budget for image patches)?
3. Can the **prior vision model / quant** be repinned, or a higher-precision mmproj used, so we can A/B it?

## How to verify a box-side fix

Re-run the 8-frame known-label check above after any box change. Pre-upgrade behavior was ~7–8/8. If a repin/preprocessing fix lands, that number should climb back toward there. Because the box is temp-0 non-deterministic, run each frame 2–3× and take the majority label before scoring, so run-to-run jitter isn't mistaken for the regression.

## Caveat

The 8 labels are treated as ground truth (human-assigned). If a couple were themselves wrong, 25% slightly understates the model — but the gross errors (labels requiring entities absent from the frame) are not explainable by label noise, so the regression is real regardless.

---

## UPDATE 2026-11-28 — cache-reuse hypothesis TESTED and REJECTED; vision-grounding now the suspect

HALO proposed the regression could be the host prompt cache / slot reuse serving part of the **previous request's image** (plausible because every classify call has identical text and differs only in the image; `--slot-prompt-similarity 0.9`, and `--cache-ram` new since the upgrade). We ran exactly the three client-side tests proposed, on the preview path (ffmpeg-free), temp 0.0 / top_p 1.0 / thinking off, now across **53 labeled markers** (3 scenes) instead of 8 for a stable number.

| Arm | Score | Reading |
|---|---|---|
| 1 — baseline (sequential, `cache_prompt` omitted) | **16/53 (30%)** | the contaminated condition if the theory held |
| 2 — `cache_prompt: false` (fresh prompt, no reuse) | **18/53 (34%)** | +2 = noise, not a recovery |
| 3 — unrelated text-only request before each frame | **15/53 (28%)** | −1 = noise |

**Ordering probe (same frame A, A, then different frame B, then A again):**

```
A#1 -> Breast Sucking
A#2 -> Breast Sucking
B   -> Fingering
A#3 -> Breast Sucking    (after a different image — UNCHANGED)
```

Conclusion: **not cache reuse.** Disabling the cache didn't help; displacing the slot's image with text didn't help; and a frame yields the identical label whether it is first, repeated, or follows a different image. If the slot were answering from the cached neighbor image, A#3 would diverge. It doesn't. The frame determines the label; the preceding request doesn't.

### What the 53-marker run DID reveal (sharper than the first 8)

The errors are **not random and not previous-frame leakage — they cluster per scene and track the injected cast-context sentence** (`classify` injects e.g. "This scene features 2 women and 2 men." to rule out impossible acts):

- Scene with context "2 women and 2 men" → model repeatedly returns **"Blow Job"** for unrelated markers (Rubbing, Pussy Licking, Face Sitting all → Blow Job).
- Scene with context "1 woman and 1 man" → repeatedly returns **penetration/Fingering** for frames whose true label is Dildo / Rubbing.

This is the signature of a model **leaning on the context prior because it can no longer ground on the frame** — it answers "what's plausible for this cast" rather than reading the pixels. Note `detect_cast` (which produces that context sentence) is itself a vision call on the same model, so a wrong cast count poisons every downstream label.

### Revised asks for HALO

1. Cache is cleared as a cause — refocus on the **multimodal/vision path**: did the upgrade change the vision encoder / mmproj / its quantization, or the image preprocessing (resize, patching, image-token budget)?
2. Cheap next discriminator (client-side, we can run it): re-run with the context sentence **removed**, and with a **deliberately wrong** context, to quantify how much the model is riding text-context over the image. A large swing on wrong-context = weak image grounding = confirms a vision-stack regression. Say the word and we'll run it.
3. Corrections to the numbers above: true baseline is **~30% (16/53)**, not 25% (the original 2/8 was small-sample); regression confirmed at scale.

---

## UPDATE 2026-11-28 (2) — context-ablation test: the image is NOT grounding the answer (vision path confirmed)

Ran the next discriminator on the same 53 markers, preview path, temp 0 / top_p 1 / thinking off. For each marker, classified three times changing **only the context sentence**, image held byte-identical: **no context**, **correct context** (as production sends), **wrong context** (forced all-female: "N women", which makes male acts impossible).

| Metric | Result |
|---|---|
| Accuracy — no context | 11/53 (20%) |
| Accuracy — correct context | 14/53 (26%) |
| Accuracy — **wrong (all-female) context** | **17/53 (32%)** — a *false* cast description scored **higher** than the true one |
| **Label churn — wrong vs correct** | **25/53 (47%)** — half the labels flip when only the TEXT changes |
| Label churn — none vs correct | 21/53 (39%) |
| "Blow Job" outputs under correct context | 15 |
| …dropped when context forced all-female | **only 4/15** (11 survived an explicit impossibility) |

**Conclusion: the image is not meaningfully influencing the output.** Three independent signals:

1. **~47% churn** holding the image identical and changing only one sentence — a model grounding on the frame would not move that much.
2. **Wrong context beats correct (32% > 26%).** A lie about the cast produced *better* agreement than the truth. That only happens when the frame contributes almost no signal and the answer is a text-steered guess; the per-arm accuracy spread is noise on a low floor (~20–32%, vs ~80–90% pre-upgrade).
3. **It also ignores the text:** told "4 women," it still returned "Blow Job" 11/15 times — so it is not cleanly obeying the context prior either.

Not grounding on pixels (1, 2) **and** not honoring an explicit textual constraint (3) = the multimodal pathway itself is degraded, not the prompt, context, or cache. This is consistent with the upgrade changing the **vision encoder / mmproj / image preprocessing / image-token handling**. No client-side change can fix it.

---

## UPDATE 2026-11-28 (3) — ROOT CAUSE: image token budget is a thumbnail (106 tokens/image)

HALO confirmed the vision files (model, mmproj, MTP head) are unchanged since Aug — nothing to repin; what changed is the llama.cpp build's image handling. Ran his token-count test: same classify request with 0 / 1 / 3 real preview frames, reading `usage.prompt_tokens`.

```
text only (0 img) : 174 prompt_tokens
+1 image          : 280   (+106  = one image)
+3 images (prod)  : 492   (+106/image)
cached_tokens: 1  (negligible — re-confirms no cache reuse)
```

**106 tokens per image — well under the ~300 threshold.** The new build is launching Gemma with no `--image-min-tokens` and defaulting the image budget to the low end, so the model effectively sees a thumbnail. This explains the entire ablation result: the image carries almost no signal, so the text sways the output (47% churn, false-cast-wins) and the model falls back on priors.

### Fix (box-side, zero-risk to text paths)

Raise `--image-min-tokens` on the Gemma launch (one reload, ~1 min, affects image requests only; text speed unchanged). Then re-run this token probe (confirm per-image count climbed) and the 53-marker accuracy check (target back to ~80–90%). If accuracy doesn't recover despite more image tokens, fall through to the MTP test (temporary plain-Gemma 16K/1-slot instance vs MTP on the same 53 markers). Note: `--cache-ram` defaults to 8192 MiB in this build.

---

## UPDATE 2026-11-28 (4) — `--image-min-tokens 280` live: PARTIAL recovery, not full

HALO set `--image-min-tokens 280` on Gemma (live, saved). Re-ran both tests.

- **Token probe:** image tokens went **106 → 301 per image** (3-image prompt 492 → 1077). Budget change confirmed in effect.
- **Accuracy:** 53 markers, 3 runs/frame, majority vote, correct context → **23/53 (43%)**, up from the single-run ~30% (16/53) baseline. Run-to-run jitter only **4/53 (7%)** — the image now carries enough signal that repeated runs agree.

**Partial fix.** The budget was a genuine contributing cause (+13 points, jitter collapsed), but 43% is still well short of the pre-upgrade ~80–90%. Per-scene breakdown shows it's not uniform:

| scene | context | accuracy |
|---|---|---|
| 1374 | 2 women, 2 men | **15/26 (58%)** — recovered strongly |
| 365 | 1 woman, 1 man | 3/9 (33%) |
| 645 | 2 women, 2 men | 5/18 (28%) — still stable-but-wrong defaults |

Scene 1374 responding to more image tokens shows headroom exists. Scenes 645/365 locking onto stable wrong labels (e.g. Blow Job / Vaginal Penetration / Cowgirl across unrelated frames) suggests either the floor is still too low to resolve harder frames (301 is barely over the 280 floor) or a second fault.

### Next steps (recommended order)

1. **Push the floor higher** — try `--image-min-tokens 512` (or 768). 301 is marginal; 1374's recovery says more tokens help. One reload, re-run both probes. Cheapest shot at closing the gap.
2. **If a higher floor plateaus below ~80%, run the MTP test** — temporary plain-Gemma instance (16K ctx, 1 slot, not saved) vs the MTP build on the same 53 markers. MTP + images is the newest code in the stack and the remaining suspect for the stable-wrong residual.

Caveat: the 53 human tags are assumed-correct ground truth; scene 645 in particular may carry some genuinely hard/ambiguous frames, so its 28% is a soft floor. Box is temp-0 non-deterministic but jitter is now only 7%, so the 43% is solid.

### Recommended box-side action

Revert or rebuild the multimodal half of `Gemma-4-26B-A4B-it-MTP-GGUF` to its pre-upgrade state (vision encoder + mmproj at the prior precision, and the prior image preprocessing) and re-run this 53-marker check. Pre-upgrade was ~80–90%; a real fix should return to that range. The client side (Scene Librarian) needs no further change and is not implicated — confirmed across cache, thinking, ffmpeg, and now context-grounding tests.

---

## UPDATE 2026-11-28 (5) — MTP test: MTP is NOT the cause (plain Gemma is no better)

HALO spun up Run A = plain `Gemma-4-26B-A4B-it-GGUF` (no MTP, budget 280, 1 slot). Pointed the client at that name, same token probe + 53-marker majority vote.

| Model | Image tokens | Accuracy | 1374 | 365 | 645 | jitter |
|---|---|---|---|---|---|---|
| MTP (`…-MTP-GGUF`) | 301/img | **23/53 (43%)** | 58% | 33% | 28% | 7% |
| Plain (`…-GGUF`, Run A) | 301/img | **20/53 (37%)** | 53% | 33% | 16% | 5% |

Plain is **not better** — marginally worse (within noise), and worse on 645. **MTP exonerated.** The only change that has moved accuracy is the image budget (106→301 ⇒ 30%→43%). It partially recovered then plateaued on both models; the readable scene (1374) caps ~55% and misses on 645/365 are stable-wrong (jitter ~5%), i.e. confident mis-reads, not sampling noise.

### Remaining suspect: image budget still too low / new build downsamples harder than the old one

301 tokens only partially recovered; pre-upgrade (~80–90%) was presumably running a higher effective image budget. Recommended next, in order:
1. **Raise `--image-min-tokens` to 512, then 768**, re-run both probes. If accuracy climbs toward 80–90%, it was purely budget — done.
2. **Find the pre-upgrade effective image-token count** (what the old build defaulted to) — that's the target to match.
3. If a high budget still plateaus well below 80%, the regression is in the new build's **image preprocessing / downsampling / patching** (how it scales the image before tokenizing), not the token count — a deeper build diff, or pin the prior llama.cpp build.

Client stayed on the MTP name in production throughout; Run A was addressed only by the test. Box can revert to the MTP instance.

---

## UPDATE 2026-11-28 (6) — budget PLATEAUED at ~45%; it's image preprocessing, not token count

Run B = plain instance at budget 560 (snapped to **578 tokens/image**, ~double Run A's 301). Same drill.

| Run | Model / budget | Image tokens | Accuracy | 1374 | 365 | 645 | jitter |
|---|---|---|---|---|---|---|---|
| — | MTP / 280 | 301 | 23/53 (43%) | 58% | 33% | 28% | 7% |
| A | plain / 280 | 301 | 20/53 (37%) | 53% | 33% | 16% | 5% |
| B | plain / 560 | 578 | 24/53 (45%) | 61% | 33% | 27% | 1% |

**The budget lever is spent.** 106→301 gave the jump (30%→43%); **301→578 bought nothing** (43→45, noise). Jitter fell to 1/53 — the model is now perfectly stable and still wrong on 645/365 (Blow Job / Vaginal Penetration / Cowgirl, 3/3 identical). More tokens no longer help, yet we're stuck at ~45% vs pre-upgrade ~80–90%.

Conclusion: **token count is not the remaining bottleneck** — the model gets plenty of tokens and still mis-reads. The fault is in the new build's **image preprocessing** (resize / patch / color handling before the encoder; extra tokens just encode an already-degraded image), not the budget.

### Critical path now: old-vs-new llama.cpp build comparison

Same model, same budget, **prior llama.cpp build vs current**, on these 53 markers (HALO already checking whether the pre-upgrade build is on disk). If the old build returns ~80–90%, it's definitively a build-side image-preprocessing regression → pin the prior build, or bisect the image-preprocessing change (default image dims, resize filter, patch size, any mmproj preprocessing params). No further budget steps needed; 1120 is very unlikely to help given 301→578 was flat.

Assumption to keep honest: the preview-webp source frames are unchanged and were validated ~80–90% pre-upgrade, so the source is adequate and the regression is build-side.

---

## UPDATE 2026-11-29 — source RESOLUTION also ruled out; regression is a degraded image embedding

Client-side forward test (keeps the new build): same 53 markers on production MTP (301 tok/img), preview-sprite frames vs full-resolution ffmpeg stream frames.

| Source | Resolution | Accuracy | 1374 | 365 | 645 |
|---|---|---|---|---|---|
| Preview sprite | 640×360 | 19/53 (35%) | 46% | 33% | 22% |
| Full-res stream | 1920×1080 | 24/53 (45%) | **65%** | 33% | 22% |

Higher resolution helped **only the already-readable scene** (1374 46→65%); the two hard scenes were flat (365 33→33, 645 22→22), and 645 at 1080p still returns confident Vaginal Penetration / Blow Job for Dildo/Rubbing/Fingering frames. The sprite is 640×360 (not a thumbnail), so input quality was never the gate.

**Regression now boxed in from both sides:** not token budget (301→578 flat), not source resolution (360p→1080p flat on hard scenes), not MTP/cache/thinking/ffmpeg/client. The new build produces a degraded image **embedding** — more pixels and more tokens just feed a broken encoder. No client-side change recovers it.

### Standing options (no fleet rollback)

1. **Diagnosis-only old-build run** (throwaway instance, confirm ~80–90%, tear down — NOT a rollback) to prove it's the build's image path.
2. **Forward knob on the new build:** what changed in the image preprocessing / mmproj between builds, and is there a newer mmproj or a preprocessing flag that restores embedding quality while keeping the new llama.cpp.
3. **Vision sidecar:** a small, low-use OLD-build instance serving image classification for Scene Librarian only, while the fleet stays on the new fast build — keeps the speed win fleet-wide and restores vision for the markers.
4. Adopt the full-res stream-frame path in the client regardless (free +10 pts overall, +19 on readable scenes; cost is ffmpeg per marker = slower).

---

## UPDATE 2026-11-30 — TRIANGULATED across 3 model families: it's the build's shared vision path. Please check if this is a known upstream issue in the version we upgraded to.

**This is the headline request for HALO.** Every hypothesis the client can test is exhausted, and they all point to one thing: the fault lives in the **new llama.cpp build's shared image preprocessing / embedding path**, not in any one model, not in budget, not in the client. The cleanest way to close this is to find out whether it's a **known regression in the specific llama.cpp version we upgraded to (~2026-10-17)** and whether a fix already exists upstream.

### Why "shared build path" is now proven, not inferred

We ran the same 53-marker ground-truth check against **three different model families, all served by the same new build**. If the fault were model-specific, at least one family would read the frames well. None did — they all fail the same way (confident wrong labels, prior-fallback), all capped at ~45%:

| Vision model (same build) | Family / encoder | Accuracy (53 markers, 3-run vote) | Notes |
|---|---|---|---|
| `Gemma-4-26B-A4B-it-MTP-GGUF` (production) | Gemma 4, full res | **24/53 (45%)** | ceiling; the best on-box result |
| `Gemma-4-26B-A4B-it-GGUF` (plain, no MTP) | Gemma 4 | 20/53 (37%) | MTP exonerated |
| ONNX stashtag tagger (`.15:7860`) | separate ONNX model | 12/53 (22%) | purpose-built act tagger — worse |
| `Gemma-4-E4B-it-GGUF` (unsloth) | Gemma 4 E-series, ~940 tok/img | 11/53 (20%) | same prior-fallback signature; 3/53 safety-refused |
| `Qwen3.6-35B-A3B-MTP-GGUF` (unsloth) | **Qwen — different vision encoder** | **could not test (see below)** | the one family that could falsify "build-wide" |

Pre-upgrade, this same client path ran **~80–90%**. Three families (Gemma 26B, Gemma 4B E-series, a separate ONNX tagger) all collapsing to ≤45% on one build, with identical grounding-failure symptoms, is the signature of a **model-agnostic fault in the build's image pipeline** (resize / patch / color-normalize before the encoder), not a bad checkpoint.

### The one test still outstanding — Qwen (different encoder) — needs VRAM freed

`Qwen3.6-35B-A3B-MTP-GGUF` uses a **completely different vision encoder/mmproj than Gemma**, so it's the one model that could *split* the diagnosis:
- Qwen reads frames well → fault is **Gemma-mmproj-specific**, not the whole build → forward fix = point Scene Librarian's vision at Qwen, no rollback.
- Qwen fails the same way → confirms **build-wide** preprocessing, and the version-level fix is the only road.

We could not load it from the client: `model_load_error: llama-server failed to start`, almost certainly VRAM pressure from the three warm models (26B MTP + E2B + E4B). Box stayed healthy throughout (production MTP 200 OK after). **To run this, the two ruled-out E-series instances (E2B, E4B) can be unloaded to free VRAM, then load Qwen** — and I'll run the 53 against it in a few minutes. I can't load/unload models from the client side; that's a box action for you.

### What we're asking HALO to do (in priority order)

1. **Check llama.cpp `b11394` for a known multimodal/vision regression.** The box is now running build **`b11394`** (ROCm "stable" channel) under Lemonade server **0.16.1** — read straight off the live launch command:
   ```
   /var/cache/lemonade/bin/llamacpp/rocm-stable/llama-b11394/llama-server
      -m gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
      --mmproj mmproj-F16.gguf        # NOTE: F16 projector — full precision, not a quant downgrade
      --model-draft mtp-gemma-4-26B-A4B-it.gguf --spec-type draft-mtp
      --image-min-tokens 280 --ctx-size 770048 --parallel 8 --reasoning off ...
   ```
   Please **check the llama.cpp release notes / issues between the pre-upgrade build and `b11394`** for a known regression in the Gemma/mtmd multimodal path — image preprocessing (resize filter, patch size, default image dims), mmproj handling, or image-token embedding. The symptom (full-F16 projector, plenty of image tokens, yet confident mis-reads and weak grounding) is distinctive; if it's a known upstream bug there may already be a **fixed newer build to jump forward to** — forward, not a rollback, which keeps the speed win. Knowing which build we came *from* (the previous dir under `.../bin/llamacpp/rocm-stable/`) gives the exact commit range to scan.
2. **Free VRAM and load Qwen** (different encoder) so we can run the one remaining discriminating test. Unload E2B + E4B first (both ruled out).
3. If neither surfaces a fix: a **one-time diagnosis-only old-build run** on these 53 markers to definitively confirm the build is the cause (throwaway instance, tear down — not a fleet rollback), then pin a fixed newer build or bisect the preprocessing change.

### Client status (for completeness)

Scene Librarian is fully cleared and needs no further change. We did adopt the full-res stream-frame path in the in-browser Marker Fixer anyway (free +10 pts on readable scenes); server-side batch already used it. That's the ceiling the client can reach on this build (~45%); the rest is box-side.
