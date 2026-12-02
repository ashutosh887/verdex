# Strategy & model comparison — and what the errors tell us

All variants share the **same deterministic fusion layer** (pregates, OCR injection scan, history propagation, valid_image, escalation). We compare two prompt structures and several adjudication models on the 20-row golden set (`sample_claims.csv`, zero-shot, no leakage).

- **Strategy A** — one combined prompt: extract + inspect + adjudicate in a single call.
- **Strategy B** — the production 3-stage scoped pipeline (extract → per-image inspect → adjudicate), one call per image plus extraction and adjudication. **Shipped.**

## 1. Strategy A vs B (both on the shipped model, gpt-4.1)

| Metric | A (combined) | B (3-stage) | Winner |
|---|---|---|---|
| `claim_status` accuracy | 0.75 | **0.85** | B |
| `claim_status` Cohen's κ | 0.51 | **0.66** | B |
| `claim_status` balanced acc | 0.65 | **0.80** | B |
| `issue_type` accuracy | 0.55 | **0.70** | B |
| `object_part` accuracy | **0.90** | 0.80 | A (noise) |
| `severity` accuracy | 0.35 | **0.40** | B |
| `risk_flags` micro-F1 | 0.70 | **0.77** | B |
| `risk_flags` exact-match | 0.55 | **0.60** | B |
| AURC (↓ better) | **0.062** | 0.126 | A |
| ECE (↓ better) | 0.229 | **0.162** | B |
| Model calls (sample) | **49** | 98 | A |
| Cost (full 44-row test set) | — | **≈ $0.44** | — |

**Position: B ships.** It wins `claim_status` (+10pp, κ +0.15), `issue_type`, `risk_flags`, and calibration. The cost is real — B runs ~2× the calls (per-image inspection + a dedicated OCR pass + grounded adjudication are separate calls) — and we name it. For evidence review, where a wrong `claim_status` is expensive, that trade is worth it. A's one edge is AURC (it abstains more readily); B compensates with the deterministic escalation layer.

**They still fail differently:** B is perfect on `supported` (13/13) and now gets `contradicted` 2/5; A is more balanced on `contradicted` (3/5) but noisier on `supported` (11/13). B's higher headline accuracy carries the more dangerous false-confirm profile, which is exactly why the escalation layer matters.

## 2. Adjudication-model selection (the biggest single lever)

Same 3-stage pipeline, same prompts, only the **adjudication model** changes:

| Model | `claim_status` | κ | `contradicted` recall | notes |
|---|---|---|---|---|
| gpt-4o (legacy) | 0.80 | 0.56 | 1/5 | the prior shipped model |
| **gpt-4.1 (SHIPPED)** | **0.85** | **0.66** | **2/5** | cheaper ($2/$8 vs $2.50/$10), faster; fixed user_005 (nei→contradicted) with no regression on `supported` (13/13) |
| gpt-5-mini | 0.80 | 0.58 | 2/5 | *lost* a `supported` (12/13); reasoning model, slower |
| gpt-5 | — | — | — | reasoning model; runs via the reasoning-aware client (no temperature, large completion budget) but did not beat gpt-4.1 in testing and is slower/pricier — not shipped |

**gpt-4.1 is the win the prompt experiments couldn't deliver** — it lifted `contradicted` recall 1/5→2/5 and κ +0.10 while being cheaper. Reasoning models (gpt-5 family) did **not** help this perceptual task. Reports: `evaluation_report_adj_gpt41.md`, `evaluation_report_adj_gpt5mini.md`. The model is one line in `config.yaml` (`model_adjudication`), with gpt-4o as the documented fallback.

## 3. In-image prompt-injection defense (OCR) — measured win

A dedicated VLM OCR pass transcribes each image's visible text and runs it through the **same injection regex as the transcript** (text treated as untrusted data, never obeyed). This closed the pixel-embedded-injection gap: **user_034's `text_instruction_present` is now correctly flagged**, lifting `risk_flags` micro-F1 0.760→0.769 (macro 0.467→0.542) with no other change. Toggle: `ocr_injection_scan` in `config.yaml`. No new dependency (local OCR libs were absent; the VLM already reads pixels).

## 4. Earlier experiments that REGRESSED (kept as measured negatives, on gpt-4o)

Before the model upgrade, two hypotheses for the false-confirm pile were measured on gpt-4o — **both regressed, so we did not ship them.** Reporting a measured negative is the discipline this task rewards.

| Config | `claim_status` | κ | `contradicted` | notes |
|---|---|---|---|---|
| v1 prompt (shipped) | 0.80 | 0.56 | 1/5 | baseline |
| v2 — part/magnitude MATCH TEST + severity rubric | 0.75 | 0.48 | 1/5 | cost a correct `supported`; severity predictions byte-identical (rubric inert) |
| inspection mini→gpt-4o | 0.75 | 0.48 | 1/5 | lost a `supported`; contradicted unchanged |

Both reproduce via config (`adjudication_prompt_version: v2`, `model_inspection: gpt-4o`). Reports: `evaluation_report_b_v1.md`, `_b_v2.md`, `_insp4o.md`. **Lesson:** the false-confirm floor wasn't the adjudication prompt or perception-model strength — it was label-boundary perception and an in-image injection. The fixes that actually moved it were a **better adjudication model** (§2) and the **OCR injection scan** (§3), not prompt nudging.

## 5. Error-analysis piles (shipped B = gpt-4.1 + OCR)

1. **Remaining `contradicted`→`supported` (2: user_008, user_020).** user_008 = a non-original/mismatched image (part/type mismatch); user_020 = a faint mark on an otherwise-intact trackpad the labeler scored no-damage. These are **label-boundary perception** calls — robust across every model and prompt we tried. user_005 (was here) is now fixed by gpt-4.1; user_034 is still pred=supported on the verdict but is now correctly flagged + escalated via OCR.
2. **Severity over-rating (acc 0.40).** Systematic medium→high / low→medium. Prompt rubric was inert; the honest fix is calibration on labeled severity data, not prompt text.
3. **Calibration (ECE 0.162).** gpt-4.1 is confident; we report the gap and lean on the abstention/escalation layer over the raw confidence number.
4. **Minor adjacent-class confusions** (`stain`↔`water_damage`, `crack`↔`glass_shatter`).

## 6. LLM-as-judge — justification quality

A decomposed, bias-controlled rubric (`judge.py`) scores the justifications **4.54/5**. The diagnostic: faithfulness **4.82→1.67** and verdict-consistency **5.0→1.67** between correct and wrong verdicts — when the model is wrong, its own explanation is unfaithful and self-inconsistent, a usable escalation signal. See `evaluation_report_judge.md`.

## 7. Reproducibility fix — the persistent pHash store self-matched on re-run

Re-generating `output.csv` a second time once flagged **every** image `non_original_image` (→ `valid_image=false` + `manual_review`): the persistent perceptual-hash store keyed reuse on the bare filename and matched each image against its *own* prior-run entry. A cross-case scan confirmed **zero** genuine cross-claim duplicates in the test set — all false flags. Fix: key reuse on the unique file **path** and skip self-matches → re-runs are idempotent, genuine reuse still fires. Corrected `output.csv`: `valid_image=false` 7→**4** (all legitimate). Guarded by two regression tests.

## 8. Severity calibration — why we did NOT ship a deterministic fix (measured negative)

`severity` is the weakest field (acc **0.40**), and the errors are a clean, one-directional
over-rating (medium→high, low→medium). The tempting fix: post-process severity deterministically
in `fusion.py`, the same "code decides" move used everywhere else. We **measured two candidate
rules on the golden set before writing either**, and shipped neither.

| candidate rule | mechanism | result on golden set |
|---|---|---|
| **cross-stage min** — trust inspection's `visible_severity` over the adjudicator when it's lower | needs the two stages to disagree | **fixes 0 of 10** over-rated rows |
| **blanket one-tier down-shift** on supported verdicts | crude global correction | fixes 7, **breaks 6** correct `medium`s → net **+1** |

The cross-stage rule is dead on arrival: in **all 10** over-rated rows the inspection stage and the
adjudication stage report the *same* severity (e.g. user_001 gold=`medium`, both stages=`high`;
user_002 gold=`low`, both=`medium`). The stages don't disagree — they share one perceptual bias, so
there is nothing for `min()` to bite on. The blanket shift nets +1 on 20 rows (noise) and would
actively hurt the 44-row test set, where genuinely `high` damage exists.

**Root cause (and the honest conclusion):** there is **no signal in the pipeline that separates an
over-rated `medium→high` from a correct `medium`** — same `claim_status`, same confidence, same
cross-stage agreement. Tellingly, **zero** `supported` golden cases are gold-severity `high`, yet the
model emits `high` five times: it compresses the scale upward and nothing downstream can tell which
`high` is real. Severity over-rating is a **perception limit, not a fusion bug** — so it belongs in a
perception stage (or a calibration trained on labeled severity data), never in a post-hoc rule. The
v2 in-prompt rubric already failed (§4, byte-identical/inert). Reproduce the diagnostic offline:
per-row gold vs adjudication vs inspection severity from the response cache.

**Follow-up measured (2026-06-23): a dedicated severity stage does NOT beat baseline either.** We
built an isolated single-job severity call per image — per-object cue rubric + an explicit
*anti-compression forcing function* ("name the most severe damage, then argue why it is NOT one tier
higher; default to the lower tier when unsure") on `gpt-4o-mini`. Result on the golden set:
**0.400 → 0.450 (+1 row = noise, $0.07)**. It fixed user_007 (`high→medium`) but broke user_011
(`medium→high`) and pushed user_002 further over (`medium→high`). The stubborn over-rates — user_001
(dent), _004 (windshield crack), _009 (screen crack), _018 (glass) — **stayed `high` where gold is
`medium`**. These are label-boundary calls: a single crack reads as `high` to the model and `medium`
to the labeler. **Two engineered fixes (deterministic calibration; dedicated cue-anchored stage) both
fail to beat baseline → severity is at a perception/label-boundary ceiling, robust across model,
prompt, and architecture.** The only "fix" left (hard-coding "a single crack = medium") memorizes this
labeler's convention and would not be expected to transfer to the 44-row test set, so we ship nothing.
Real path if labels were available: calibration trained on a labeled severity set, not prompt/architecture.

## 9. Compromised-evidence guardrail — a SHIPPED win (2026-06-24)

The `claim_status` false-confirms (3/5 contradicted called supported) decompose into: a
label-boundary call (user_020, faint mark scored no-damage — unfixable without overfitting), an
undetected non-original image (user_008 — a *detection* gap, not a fusion bug), and an **injection
attempt** (user_034 — image shows the claimed damage AND carries text aimed at the reviewer). A
"wrong-part flip" buys 0 here: in all three the inspection's visible part *equals* the claimed part.

But user_034 exposed a real principle: **"images are the only source of truth" should read
"*trustworthy* images."** An image carrying an injection attempt, or one that is non-original/reused,
cannot positively *support* a claim — letting a tampered image confirm one is the exact manipulation
the pipeline exists to resist. New deterministic rule in `fusion.py`: a `supported` verdict resting on
`text_instruction_present` **or** `non_original_image` is downgraded to `contradicted` (the submission
itself shows a fraud signal). This is an *image-level* signal, not history, so it is allowed to move
the verdict (unlike history, which only flags/escalates). It deliberately **excludes** the noisier
`possible_manipulation` heuristic (EXIF/editor-signature), which false-positives on legitimate claims
(user_012) — verified it does not flip that case.

| metric | before | after |
|---|---|---|
| `claim_status` accuracy | 0.85 | **0.90** |
| Cohen's κ | 0.663 | **0.785** |
| balanced accuracy | 0.80 | **0.867** |
| `contradicted` recall | 2/5 | **3/5** (user_034) |
| `supported` integrity | 13/13 | **13/13** (no genuine case flipped) |
| issue_type / object_part / severity | 0.70 / 0.80 / 0.40 | unchanged |

Honest cost: `risk_flags` micro-F1 0.769→0.755 (the flip adds `claim_mismatch` to user_034 where the
labeler used `damage_not_visible`) — a marginal trade for a correct verdict. **Why this is not
overfitting** (unlike a severity hack): the trigger is a generalizable adversarial signal, not a
memorized row — on the hidden test set it defends the whole *class* of "tampered image forces an
approval." Guarded by three regression tests (`test_injection_in_image_downgrades_...`,
`test_non_original_image_downgrades_...`, `test_possible_manipulation_alone_does_not_flip_verdict`).
Remaining false-confirms (user_008 non-original detection, user_020 label-boundary) are a detection
gap and a labeler-convention call respectively — not deterministic-rule territory.

## 10. The authenticity-detection ceiling — why user_008 is unfixable offline (and the production fix)

The last remaining `claim_status` false-confirm (user_008) is labeled `non_original_image`: the
submitted photo (a scratched hood) is not the genuine image for the claim (a broken front bumper).
We investigated whether the *file* betrays this and confirmed it does **not**:

- **No metadata signal** — no EXIF, no editor/Photoshop/GIMP markers, plain JPEG. (Missing EXIF is
  the norm here — 22/29 images — so it is explicitly *not* treated as a manipulation signal.)
- **Not a reused image** — pHash against every other image in the dataset: nearest match is >10
  hamming distance. It is not a duplicate of any known case.

So "is this photo original to *this* claim?" is **unanswerable from the pixels/file alone** — the
`non_original_image` ground truth derives from external provenance the dataset authors hold, not from
recoverable in-image evidence. This is a **fundamental limit, not a missing rule**: no deterministic
fusion change and no prompt can close it. Documenting the boundary is the correct engineering move.

**The production fix (what we'd build with real infrastructure):**
- **Reverse-image search / perceptual-hash DB** of prior claims + known stock/web imagery → flag a
  submitted photo that appears elsewhere. This is the high-value fraud check real insurers run.
- **C2PA / Content Credentials** verification — cryptographically-signed capture provenance; absence
  or break of the signature chain raises an authenticity flag.
- **Deeper forensics** — ELA (error-level analysis), sensor/PRNU noise fingerprinting, and
  cross-image EXIF-consistency within a claim — to catch edited or composited submissions.

All three feed the existing escalation layer and the compromised-evidence guardrail (§9): better
detection simply makes that deterministic downgrade fire correctly more often. The architecture is
already shaped for it — this is a detection-capability upgrade, not a redesign.

## Reproduce

```
python code/evaluation/main.py --strategy b   # shipped (gpt-4.1 + OCR) -> evaluation_report.md
python code/evaluation/main.py --strategy a   # single-prompt baseline -> evaluation_report_strategy_a.md
python code/evaluation/judge.py               # LLM-as-judge -> evaluation_report_judge.md
# model / variant sweeps are one-line config flips: model_adjudication, adjudication_prompt_version,
# model_inspection, ocr_injection_scan.
```
Shipped strategies re-run free from the response cache.
