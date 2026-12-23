# Predictions, written before the runs

Date: 23 December 2026. Nothing below had been run on BOSSbase when this file was written.
Changes are allowed only until the first BOSSbase run. After that, fill in the last column only.

**Question:** what does a detector need to see to notice something invisible, and can a hider
use that knowledge against it?

## How we decide

Every comparison is a difference between two test AUCs, with a 95 % interval (test images
resampled 1,000 times, paired by source). Only the payload named in the table counts. Results
at other payloads are reported, but they decide nothing.

* **Confirmed:** the rule in the table holds.
* **Refuted:** the whole interval is on the wrong side of 0. For P7, see its own rule.
* **Undecided:** anything else. We write "undecided", not "almost confirmed".

"The interval contains 0" is never used as proof of "no effect": a wide interval contains 0
too. To claim "no real change", the whole interval must fit inside a small margin.

## The duel

* **Hider.** Same message, same key, same number of used pixels as the random placement. Only the
  positions change: the most textured quarter of the image is filled first, in an order drawn
  from the key, then the next quarter. "Textured" means hard to predict from the neighbours,
  not just high variance. The texture map is computed from `pixel >> 1`, so
  embedding cannot change it and the receiver can rebuild it.
* **Hunters.** Aya: residual statistics + logistic regression. Kaoutar: chi-square.
* **Rounds.** 1: random hiding (reference). 2: adaptive hiding, hunter not retrained.
  3: hunter retrained on adaptive hiding. 4: the hunter also knows the texture map.
  Chi-square has no training, so rounds 2 and 3 are the same for it.
* **Control.** The round 4 hunter on random hiding.

The main test is 10 % payload. At 100 % both placements use every pixel, so no real
difference is expected there.

| # | Prediction (test AUC, 10 % payload) | Why | Counts as confirmed if (95 % interval) | Result |
|---|---|---|---|---|
| P1 | Residual hunter: round 2 is lower than round 1 | Texture has large residuals that cover a ±1 change | round 2 - round 1 is entirely below 0 (row `P1`) | **Confirmed**: -0.271 [-0.303, -0.240] |
| P2 | Residual hunter: round 3 recovers part of the loss, but stays below round 1 | Retraining helps, but the signal itself is weaker in texture | round 3 - round 2 is entirely above 0 (row `P2a`) **and** round 3 - round 1 is entirely below 0 (row `P2b`) | **Confirmed**: P2a +0.034 [+0.017, +0.052]; P2b -0.237 [-0.269, -0.203] |
| P3 | Residual hunter: round 4 beats round 3 | The changes are packed into a known quarter (40 % of its pixels are used) | round 4 - round 3 is entirely above 0 (row `P3`) | **Confirmed**: +0.175 [+0.148, +0.202] (control -0.023 [-0.037, -0.010]) |
| P4 | Whole-image chi-square: round 2 is a little lower than round 1 | It ignores position and the same number of pixels is used. But textured pixels spread over many grey levels, so their pairs of values should already be more equal, and there is less left to equalize | round 2 - round 1 is entirely below 0 (row `P4`) | **Confirmed**: -0.025 [-0.029, -0.021] |
| P5 | On adaptive hiding, chi-square on the textured quarter beats whole-image chi-square | 40 % of the pixels are used there, against 10 % in the whole image | round 4 - round 2 is entirely above 0 (row `P5`) | **Confirmed**: +0.185 [+0.161, +0.208] (control +0.001 [-0.010, +0.010]) |

**P3 and P5 matter most.** Hiding in texture may protect against a hunter who does not know the
trick, and help one who does.

**What P3 and P5 do not show alone.** Round 4 also has a different detector, so it could gain for
another reason than the packing. The control measures that gain on random hiding. We say "the
packing helped the hunter" only if the whole interval of P3 (or P5) is above the whole
interval of the same hunter's `control` row (control - round 1). Otherwise we only say
"round 4 is better, reason unknown".

**Who wins the duel?** This is an open question, not a prediction. For each hunter we compare
round 4 with the control: the same informed hunter, on adaptive and on random hiding. If
round 4 is higher, this hider would have done better to hide at random.

## The shuffle test

Already known before this prediction, from QUICK runs with one seed:

* The LSTM on *sequential* messages reached 0.917 at 10 %, against 0.567 on random ones. That
  does not prove that it uses the order of the blocks.
* On random hiding, where order should not matter, the ordered and shuffled LSTM still
  differed by up to 0.075 (at 50 %: 0.798 and 0.873). So two trainings can differ this much
  without a clear reason, and a smaller drop would not convince us.

The control is the same LSTM on the same sequential images, trained and tested with the blocks
shuffled. We compare it with the ordered LSTM (`src.analysis compare`, shuffled - ordered).

| # | Prediction | Why | Counts as confirmed if (95 % interval) | Result |
|---|---|---|---|---|
| P6 | Sequential, 10 %: shuffling lowers the LSTM's AUC | The message uses only the first 32 of 256 blocks; shuffling removes that cue | the interval is entirely below 0 **and** the drop is larger than 0.075 | Preliminary (QUICK, seed 0): rule holds, -0.356 [-0.381, -0.331] |
| P7 | Sequential, 100 %: shuffling makes no real difference | Every block is used, so position carries no information | the interval is entirely between -0.02 and +0.02. Refuted if it is entirely outside this range | Preliminary (QUICK, seed 0): undecided, -0.022 [-0.035, -0.010] |

Both runs must use the same setting. The verdict comes from the full run, and the rule must
hold for each of the seeds 0, 1 and 2. A QUICK result is only a preliminary verdict.

Confirming P6 would show that the LSTM uses order **or** position. It would not show that it
"finds where the message stops": the message always starts at the top, so position is enough.
P7 is a sanity check, not a discovery: at 100 % both placements fill the whole image.

## What would change our mind

| If we see | We must accept |
|---|---|
| P1 refuted | Texture does not protect the message, even from a hunter who does not expect it |
| P2: round 3 is not below round 1 | The hider's gain was only surprise: retraining cancels it |
| P3 or P5 refuted | Packing the changes into a known area does not help our hunter |
| P6 not confirmed | We may not say that our LSTM uses the order or position of the blocks |
| P7 refuted | Shuffling changes something other than position, so P6 cannot be read simply |

## Limits of these tests

* **The intervals cover the choice of test images only.** They do not cover another
  train/test split, another training set or another training seed.
* **Several tests at once.** With five "above 0" or "below 0" rules, luck alone could confirm one
  about 1 time in 8, even if all were false. So we report all seven, also the failures.
* **The test images are not new.** The QUICK runs already scored them on random and sequential
  hiding. Round 1 is roughly known: 0.788 for the residual hunter, 0.548 for chi-square.
* **P4 has little room.** From 0.548, chi-square can lose only about 0.05 before it is at chance.
* **Round 4 doubles the features of the residual hunter** (525 to 1,050, for 2,800 training images).
  If P3 fails, overfitting is a possible reason.
* **What we had seen.** The code was tested on synthetic images. The chi-square hunter was also
  tried once on a few sample photos that are not from BOSSbase. That trial went in the
  direction of P4 and P5, and P4 was reworded after it.

Hiding in textured areas is a known idea in steganography (adaptive embedding), and so is a
detector that knows where the changes probably are. What we test here is our own simple version,
against our own detectors.
