# ChainPilot — Observation 3.2

**What this is:** a plain-language, one-file summary of every use case: what it does, the method we use, the accuracy we received (clean numbers), and what we found.
**Status as of:** Phase 24 (origin/HADES-v4-ml-pipeline). Test year = 2025.
**Replaces nothing:** observation1 / 2 / 3 / 3.1 are untouched. Where this file disagrees with them, this file is newer.

---

## 0. How to read the numbers

- **Clean** means: measured after we removed the data leak found in Phase 21–22 (nine columns that secretly carried future outcomes). Every "published" number from before Phase 22 that touched those columns is superseded.
- **Base rate** = how often the event happens anyway. **Majority accuracy** = accuracy of a model that always says the common answer. Plain accuracy is only meaningful next to it. On most of our use cases accuracy *cannot* beat the majority baseline, which is why we lead with precision at a coverage (e.g. "of the top 5% we flag, how many are really right") and lift (precision ÷ base rate).
- **Precision** = of what we flag, how much is right. **Recall** = of all real events, how many we catch. **F1** = balance of the two. **AUC** = how well the model ranks bad cases above good ones (0.5 = coin flip, 1.0 = perfect).
- **Classes (Phase 15 rule):** ALERT = trustworthy enough to act on; WATCHLIST = useful signal, not decision-grade; RETIRED = dropped.
- Ranges in brackets are 5-seed (or snapshot-block bootstrap) intervals. A difference inside the interval is not a difference.

## 1. One-page summary

| # | Use case | What it answers | Clean headline | Class |
|---|---|---|---|---|
| 1 | Arrival at forecast date | Will this shipment be late vs its contract date? | Late-list precision@5% 0.948 vs 0.730 base (lift 1.30); AUC 0.66; date error 12.6 days | WATCHLIST |
| 2 | Arrival at order time | When will an order we are placing today arrive? | Date error 10.0 days vs 14.0 for trusting the promise; 80% interval covers 0.803; late-flag precision@5% 0.615 vs 0.349 | Date product: servable. Late flag: WATCHLIST |
| 3 | Fill (arrives in full?) | Will the delivered quantity be complete? | Precision@5% 0.944 vs 0.749 base; AUC 0.669 | WATCHLIST |
| 3b | Fill materially short (<95%) | Which deliveries will be materially short? | Precision@5% 0.511 vs 0.245 base (lift 2.1); AUC 0.662 | WATCHLIST |
| 4 | Capacity strain | Will a supplier be over capacity in the next 90 days? | Precision@5% 0.735 vs 0.405 base; AUC 0.694 | WATCHLIST (was ALERT, leaky) |
| 5 | Shortage head | Direct shortage prediction | 0.224 precision@5% at 3% base | RETIRED |
| 6 | Predict-the-rescue | Which channel-weeks will need an emergency transfer-in? | Clean neural precision 0.79–0.805 at recall ~0.27 vs 0.4535 base | ALERT (not yet servable) |
| 7 | Shortage simulation | Replay stock to see where shortages/rescues happen | Pre-rescue match 1.137×; rescue-detection precision 0.612 at recall 0.197 | Mechanism holds; detector WATCHLIST |
| 8 | Delivery-schedule optimiser, allocation, transfer recommendation | Prescriptive layer | Blocked (missing cost data / allocation rule) or retired | Not shippable |
| — | Part demand, production exposure, quality risk | Planned, never assessed | — | Not assessed |

**The honest one-liner:** the project's *rigour* is high and the *numbers are modest*. The leak taught us the earlier ALERT ratings were too generous; what survives is a servable order-time date product and a strong predict-the-rescue model, plus several useful WATCHLIST signals.

---

## 2. The leak (why every number changed)

In Phase 21 an unexpectedly perfect result (AUC 0.99 at order time) led to a hunt; Phase 22 found **nine columns** in `channel_performance_weekly` that carried future outcomes: `lead_time_actual_days`, `lead_time_ratio`, `otd_rate_last13`, `fill_rate`, `fill_rate_last4/13/52`, `ack_gap_ratio`, `load_ratio`. They touched ~94–96% of model input rows. All use cases were re-built on clean replacements and re-scored. Effects: capacity dropped from ALERT (precision@5% 0.851) to WATCHLIST (0.735); the best published rescue number fell from 0.823 to 0.733 (LightGBM) while the neural version recovered 0.79–0.805; arrival and fill changed only modestly. A standing **leak guard** (`scripts/run_leak_guard.sh`: future-poison and label-alignment tests) now exists to stop this recurring.

---

## 3. Use case by use case

### 3.1 Arrival at the forecast date (late vs contract)

**What it does.** For every open delivery at a weekly snapshot, estimates when it will actually arrive and the probability it arrives later than the contract date. Output: expected arrival date, a lateness probability, and a ranked "likely late" list.

**Method.** A neural model (Temporal-SHARE: a dilated causal temporal-convolution network over each (supplier, part, plant) channel's weekly history, plus one pass of graph message-passing across related channels) with a discrete-time hazard head — it predicts, week by week, the chance the delivery lands, and handles the 48.5% of deliveries not yet arrived (censoring) correctly. The Phase 19 "recipe" blends it with LightGBM using forward-looking features (forward season, cadence); the blend weight (neural 0.52) was chosen on validation only. Intervals come from an expected-week conformal band.

**Accuracy (clean, test 2025; base rate late = 0.730, majority accuracy = 0.730).**

| Metric | Clean incumbent | Clean Phase 19 recipe |
|---|---|---|
| Median abs error of arrival date | 13.15 d [12.91, 13.40] | 12.57 d [12.22, 13.05] |
| Lateness AUC | 0.695 | 0.722 [0.715, 0.730] |
| Late-list precision @ top 5% | 0.940 [0.929, 0.949] | 0.948 [0.930, 0.965] (lift 1.30) |
| ROC-AUC / PR-AUC of P(late) | 0.660 / 0.839 | |
| At validation max-F1: precision / recall / F1 | 0.744 / 0.954 / 0.836 | |
| Accuracy at that threshold | 0.727 vs majority 0.730 | |
| At the 0.85 precision bar | precision 0.886, recall 0.258 | |

**Findings.** The ranking is real (top 5% is right ~9.5 times in 10 against 7.3 by chance) but modest in lift, because 73% of deliveries are late anyway — it is hard to beat "everything is late". Accuracy ties the majority baseline, so it must not be quoted as a headline. Point-estimate error is ~12.6 days. The leak removal cost little here (best published 12.34 d → clean 12.57 d), so this use case was robust. Remaining headroom is order timing; the oracle ceiling suggests information we do not have, not a better architecture. **Class: WATCHLIST.**

---

### 3.2 Arrival at order time (new, servable)

**What it does.** When a buyer places an order today, quote an expected arrival date and an 80% range, using only what is known at that moment, and flag orders likely to be late.

**Method.** A shrunk Kaplan-Meier median lead time per channel (survival-corrected, so undelivered orders still count; shrunk toward a pooled estimate with k = 10), plus an offset. The 80% interval is **month-specific split-conformal**, calibrated on validation. A strict as-of late flag (every feature recorded ≤ order time, asserted in code) gives the lateness ranking. Servable today: `ml/serve/order_time.py`, with a card via `ml/serve/order_time_card.py`.

**Accuracy (clean, test 2025).**

| Metric | Value |
|---|---|
| Median abs error of expected date | **10.02 d [9.67, 10.34]** |
| Baselines | promise date 14.0 d; channel trailing mean 12.29 d; trailing median 11.0 d |
| Share within ±7 days | 0.378 |
| 80% interval coverage | **0.803 [0.797, 0.808]** (months 0.767–0.829; worst: January 0.767); mean width 53.8 d |
| Late flag (base 0.349, majority accuracy 0.651): precision @1/5/10/20% | 0.713 / 0.615 / 0.562 / 0.506 (lift 2.04 / 1.76 / 1.61 / 1.45) |
| Late flag ROC-AUC / PR-AUC | 0.6245 / 0.4729 (floor 0.349) |
| At validation max-F1: precision / recall / F1 | 0.400 / 0.772 / 0.527 |
| Accuracy at that threshold | 0.515 vs majority 0.651 (**below baseline** — do not quote) |
| Recall at 5% coverage | 0.088 |

**Findings.** This is the cleanest delivery of the project: a date that is ~4 days closer than the supplier's promise and ~2 days closer than a channel's trailing mean, with an honestly calibrated range (coverage 0.80 as advertised, January slightly under). The late *flag* is weak and stays WATCHLIST: strong at the very top (0.71 at the top 1%) but it can only reach precision ~0.76 on validation, so the 0.70+ operating bars are reached only at ~0.4% coverage. An earlier version scored 0.79 / ALERT, but it used six leaking columns; a tau-week variant reaches 0.794 only if you know the week-of-arrival look-ahead, which is not available in practice. **Date product: ship. Flag: WATCHLIST.**

---

### 3.3 Fill — does the delivery arrive in full?

**What it does.** Predicts whether the delivered quantity will equal the ordered quantity, and a full distribution of the fill ratio (22 binned cells), so planners can see the risk of a partial delivery.

**Method.** A distributional neural head (binned CDF trained with a ranked-probability loss) on the same TCN+graph backbone, blended with LightGBM using forward season and cadence features. The final consolidated blend puts almost all weight on the LightGBM side (neural weight 0.02) — i.e., once the leak was removed, the neural model added little. Blend weights were chosen on validation only. Distribution quality is scored with CRPS (lower is better): consolidated 0.1344; neural + season + cadence 0.1375.

**Accuracy (clean consolidated blend, test 2025; base = 0.749 full, majority accuracy 0.749).**

| Metric | Incumbent (published, leaky) | Clean blend |
|---|---|---|
| ROC-AUC | 0.622 | **0.669 [0.643, 0.695]** |
| PR-AUC (floor 0.749) | 0.819 | 0.855 |
| Precision @ top 1 / 5 / 10 / 20% | 0.892 / 0.876 / 0.866 / 0.848 | **0.969 / 0.944 / 0.927 / 0.900** |
| Recall @ 5% coverage | 0.058 | 0.063 |
| At validation max-F1: precision / recall / F1 | 0.750 / 1.00 / 0.857 | 0.751 / 0.996 / 0.857 |
| Accuracy at that threshold | 0.749 vs majority 0.749 | 0.750 vs majority 0.749 (tie) |
| At 0.85 bar: precision / recall | 0.821 / 0.475 | 0.833 / 0.602 |

**Findings.** Fill is the use case where "accuracy" is most misleading: 75% of deliveries are full, so a model that says "full" every time is 75% accurate. Our F1 of 0.857 is exactly the always-"full" F1; it is not skill. The skill shows up only in the ranking: the safest 5% of deliveries are full 94% of the time. The clean model is actually *better* than the old incumbent (it benefited from the season/cadence features and a corrected panel). The model is still modest in absolute terms: the headroom is the supplier's internal queue, which we cannot see. The best fill model reads `part_demand_weekly`, a privileged table, so it is **not servable** until the owner grants a data exception (`docs/decisions/proposed_exception_part_demand_weekly.md`). Acknowledgement-gap and channel group statistics were tested and closed (no gain). **Class: WATCHLIST.**

#### 3.3b Fill materially short (< 95%, base 0.245, majority accuracy 0.755)

| Metric | Incumbent (leaky) | Clean Phase 19 recipe | Consolidated blend |
|---|---|---|---|
| ROC-AUC | 0.605 | 0.662 [0.633, 0.694] | |
| PR-AUC (floor 0.245) | 0.321 | 0.386 | |
| Precision @ 1 / 5 / 10% | 0.455 / 0.393 / 0.367 | 0.656 / **0.511** / 0.461 | 0.461 at 10% |
| At val max-F1: precision / recall / F1 | 0.277 / 0.822 / 0.414 | 0.338 / 0.649 / 0.444 | |
| Accuracy at that threshold | 0.431 vs majority 0.755 | 0.603 vs majority 0.755 | |

**Finding:** the top 5% most-at-risk deliveries are short about half the time (2.1× the base rate). Useful as a watch list; far from decision-grade; accuracy stays below the baseline.

---

### 3.4 Capacity strain

**What it does.** Predicts, per supplier-part-plant, whether demand will exceed the supplier's capacity in the next 90 days, with P10/P50/P90 quantiles of strain.

**Method.** Heterogeneous message-passing network (HeteroMP) over the supply graph with quantile (pinball-loss) heads; level-aware split-conformal 80% intervals on top.

**Accuracy (clean, test 2025; base = 0.405, majority accuracy = 0.595).**

| Metric | Leaky incumbent (superseded) | Clean |
|---|---|---|
| ROC-AUC | 0.750 | **0.694 [0.682, 0.717]** |
| PR-AUC (floor 0.405) | 0.677 | 0.595 |
| Precision @ top 1 / 5 / 10% | 0.904 / 0.851 / 0.810 | **0.828 / 0.735 / 0.679** |
| Recall @ 5% coverage | 0.105 | 0.091 |
| At val max-F1: precision / recall / F1 | 0.591 / 0.695 / 0.635 | 0.522 / 0.735 / 0.606 |
| Accuracy at that threshold | 0.678 vs majority 0.595 | 0.615 vs majority 0.595 (only slightly above) |
| Recall at precision 0.70 / 0.80 | | 0.308 / 0.116 |
| 80% interval coverage | | quarters 0.764–0.829 |

**Findings.** This was the use case most hurt by the leak: `load_ratio` carried the future. Precision@5% went 0.851 → 0.735 and the class dropped ALERT → WATCHLIST. It is still genuinely better than chance (lift 1.8 at the top 5%) and one of the only use cases where accuracy beats the majority baseline, but modestly. The worst snapshot (2025-12-08, precision 0.45) shows ranking degradation at year-end; we tried recalibrating and chose not to adopt it. To reach ALERT it needs the supplier's own declared-capacity history, which we have asked Rane for.

---

### 3.5 Shortage head — RETIRED

**What it did.** A direct "will there be a shortage" classifier (BCE head). **Result:** precision@5% 0.224 at a ~3% base rate; and its inputs were suspected of leaking (unconfirmed). Dropped; shortage risk is now handled by predict-the-rescue and the simulation.

---

### 3.6 Predict-the-rescue

**What it does.** Predicts which channel-weeks will require an emergency transfer-in ("rescue") from another plant. This is the closest thing we have to an actionable "this channel will be in trouble next" signal. Base rate 0.4535.

**Method.** Two models on as-of features. **B1a:** LightGBM, frozen configuration, 5 seeds. **B1b:** a neural head trained on the clean panel, 5 seeds, plus an ensemble of the two. Selection and thresholds on validation only; block-bootstrap intervals; the cross-snapshot permuted-label control must collapse to the base rate (it does). Phase 23B (friend's laptop) re-scored B1a on cleaned data and audited the simulation; Phase 24 (Mac) trained B1b clean.

**Accuracy (clean, test 2025; base = 0.4535).**

| Model | Precision (at recall ~0.25–0.27) | Interval | Note |
|---|---|---|---|
| B1a LightGBM, **published (leaky)** | 0.823 | | superseded |
| B1a LightGBM, **clean** | **0.733** | [0.7325, 0.7336] seed band; block [0.697, 0.773] | recall 0.254 |
| B1b neural, clean | **0.791** | [0.747, 0.817] | recall 0.274 |
| Ensemble B1a + B1b, clean | **0.805** | [0.791, 0.824] | |
| Simulation-as-detector baseline | 0.619 (own-history baseline 0.631) | | the bar to beat |

At 0.85 precision the clean neural model is PARTIAL (lift 1.80). Every 2025 snapshot is ≥ 0.784 for the neural/ensemble models, so one quarter does not carry the result.

**Findings.** The leak cost the LightGBM 9 points (0.823 → 0.733), but the clean neural model recovers most of it and *gains* over LightGBM (a result I did not predict). It clears both baselines by a wide margin, so this is our strongest decision-grade product: **ALERT**. Caveats: four of five neural seeds hit the 120-epoch cap (a "floor", so true performance may be slightly higher); it is not yet servable (only B1a has a loadable bundle: `ml/serve/rescue.py`); and the headline should be quoted as 0.73–0.80 until the owner picks one model, not 0.82.

---

### 3.7 Shortage simulation

**What it does.** A replay of weekly inventory using the model's predicted arrivals and fills, to show where stock falls below safety level and when rescues occur. Used as the "story" of the project and as a baseline detector.

**Method.** The Phase 13/15 simulation harness, unchanged, fed with Phase 22's clean arrival and fill predictions (5 seeds).

**Accuracy (clean).**

| Metric | Value |
|---|---|
| Pre-rescue match ratio (simulated vs real shortage onset) | 1.137× (published 1.129×) — the mechanism holds |
| As a rescue detector (base 0.4535, majority accuracy 0.546): ROC-AUC / PR-AUC | 0.621 / 0.545 |
| Precision @ 1 / 5 / 10% | 0.590 / 0.622 / 0.621 |
| At val max-F1: precision / recall / F1 / accuracy | 0.540 / 0.694 / 0.607 / 0.593 vs majority 0.546 |
| Rescue-detection precision at recall | 0.612 at 0.197 (published 0.619) |
| Rescued weeks missed | 66.2% |
| As a below-safety-stock detector (base 0.080): precision@5% / ROC-AUC | 0.267 / 0.755 (accuracy 0.808 vs majority 0.920) |
| Ceiling for below-safety-stock detection | 0.282 |

**Findings.** The simulation's *picture* survives the leak removal — practically identical numbers clean and published, because it depends on the stock mechanics more than on the leaky inputs. But as a detector it is only WATCHLIST: it misses two thirds of rescued weeks and cannot beat the trained rescue model (0.62 vs 0.73–0.80). Its role is explanation and what-if, not alerting.

---

### 3.8 Prescriptive layer

- **Delivery-schedule optimiser (MILP):** blocked — 0 of 4 cost parameters (holding, ordering, freight, shortage) exist in the data.
- **Allocation:** blocked on a business rule — 57 of 120 part-plants have no allowed supplier split.
- **Transfer recommendation:** retired as an alert (lift 0.03); kept only as a tie-break.

**Finding:** we can *predict* risk but cannot yet *prescribe* actions without real cost and rule data from Rane.

### 3.9 Planned but not assessed

Part demand (bill-of-materials plus drift), production-exposure rollup and quality risk (Phase 2) were never evaluated; no accuracy exists for them.

---

## 4. What we can honestly claim on Wednesday

1. **Ship-ready:** the order-time expected date (10.0 d error vs 14.0 d promise, calibrated 80% range).
2. **Strongest signal:** predict-the-rescue, precision 0.73–0.80 vs 0.4535 base, clean, every 2025 snapshot ≥ 0.78 (neural).
3. **Useful, not decision-grade:** late list (lift 1.3), fill risk (lift 1.26; materially-short lift 2.1), capacity (lift 1.8).
4. **Retired or blocked, said plainly:** shortage head, MILP, allocation, transfer.
5. **Process strength:** found our own leak, restated every number, built a standing guard.

## 5. Caveats

- Accuracy never beats the majority baseline for arrival, fill and rescue-as-detector; precision-at-coverage and lift are the honest metrics.
- Recall at high precision is low everywhere (typically 0.06–0.30): we find the *obvious* risky cases, not all of them.
- Order-time interval is slightly under-covered in January (0.767).
- B1b is capped at 120 epochs in four of five seeds and is not yet servable.
- Fill's best model depends on a privileged table pending an owner decision.

## 6. What we need from Rane (data asks)

Dated plan/forecast versions; channel stock and reorder points with timestamps; cost parameters (holding, ordering, freight, shortage); supplier-declared capacity history; PO line creation history and reorder rules. Details: `docs/client/data_request_v2.md`.

## 7. Owner decisions pending

Grant or decline the `part_demand_weekly` exception; adopt B1b (and which headline to quote for rescue); wire the leak guard into CI; copy `ml/artifacts/phase23b/` to the Mac so the 23B serve tests run.

---

*Sources: `reports/part2/phase24/metrics_pack_v2.md`, `phase-24.md`, `phase-22.md`, `phase-23ac.md`, `phase-23b.md`, `phase24/wednesday_summary.md`. Every figure above is copied from those reports; none is newly measured here.*
