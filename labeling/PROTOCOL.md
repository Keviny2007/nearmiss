# Human labelling study: protocol

Status: fixed before the first label is collected. Anything changed after that is listed under "Changes" at the end and reported as a deviation. This study was not in the preregistration; it was added in response to the ICLR 2027 reviews, and any reply or revised PDF has to say so.

## Why

Reviewer 6T2i (Weakness 2) says the near-miss labels and the "displacement, not completion" reading are not validated against what the task means, that with no human labels it is unclear which near-misses are visible failures, and that there is no human ceiling. Reviewer CQ6y (Weaknesses 1 and 2) asks for a perceptual reference and whether the offsets are perceptible at the resolution used.

## Questions

1. **Visible failures.** At the judges' input, what share of near-misses do most people call failures?
2. **Human reference.** On identical clips, how does human near-miss and gross-failure AUROC compare with each judge's? Do people show a near/gross gap too?
3. **Displacement.** Do people mark down a pushed success the way judges do? Do judges still penalise pushed successes that most people accept?
4. **Ceiling.** How far do sharper images and a stated tolerance lift people above the judges' input?

## Stimuli

Sampled by `scripts/generate/sample_label_clips.py`, seed 20261108, before any label exists.

- **Labels.** The submission's labels called a rollout a success if the task's predicate held at any step, so an object carried through the goal and left elsewhere counted. Here a clip carries a label only if it doesn't depend on when the predicate is read: the same on the last step, which is what the last frame shows, and after a second of idling. Rollouts that read differently, most often an object still falling when the episode ran out, are not used. The labels are `results/relabeled/agreed`, from `scripts/analyze/final_labels.py`, and they hold whichever reading the paper settles on.
- **Instances.** Only those with an untouched success, a success pushed to about 0.75x, a near failure and a gross failure by those labels. Available: Spatial 129 of 171, Object 97 of 109, Goal 45 of 101. Used: Spatial 25, Object 25, Goal 21, spread evenly across tasks. All 10 tasks appear for Spatial and Object. Goal has 8: tasks 3 and 7 have no usable instance. Within a task, instances also scored by the 512-pixel judges with the same outcome are taken first, so that those judges can be compared with people.
- **How the sample compares with the pool.** For the core judges that pass the screen, near AUROC on the sampled clips is .657/.636/.658 against .653/.655/.682 on the whole pool, and the near/gross gap is .157/.211/.082 against .194/.192/.101 (Spatial/Object/Goal). These differ within what 25 instances can resolve. Human and judge numbers are always on the same clips, so this affects how far they generalise, not the comparison.
- **Clips per instance.** Four, half of them simulator successes: S, P_ok at about 0.75x (0.65x to 0.85x, since a relabelled instance's rungs no longer sit at exact multiples), one near failure (1.0x to 1.35x, its rung balanced across the suite), one gross failure (2.5x or more, balanced).
- **Views.** Both show the same rollouts.
  - *Same*: the 8 frames the VLM judges receive, chosen by the same `sample_frames`, at 256 pixels, stored lossless. The task text and the judges' binary question, word for word. The frames play through once in about 3 seconds and stop on the last, and every frame stays available. The pixels and order are the judges'; playing them in sequence is only how they are presented. Encoder judges also get a goal image, which people don't.
  - *Best*: a 512-pixel replay of that rollout, shown as a full video at 20 frames per second (H.264), with the speed and position under the rater's control, plus the `TOLERANCE_SENTENCE` where a task has a placement target (all Spatial and Object tasks; 2 of the 8 Goal tasks). Replays aren't bit-identical, so each clip is replayed, up to 6 times, until one carries its label on both readings and ends within 1 mm of the stored rollout. The render report records each video's own labels and how close it came. This is the ceiling: people get more than any judge does.
- **Tolerance.** The number is set per task, midway between where its pushed successes end (95th percentile) and where its failures begin (5th percentile), to the nearest 0.5 cm: 3 cm on Spatial tasks, 3 and 3.5 cm on the two Goal tasks, 5 to 7 cm on Object. These replace the numbers in the judges' tolerance prompts, which came from the submission's labels and ran looser (5 cm on one Spatial task, 7.5 cm on most Object tasks), and the judges' tolerance results have to be read with that difference in mind.
- **Blinding.** Clips carry opaque ids. The manifest the page reads has no condition, multiple or rollout id; `results/human_labels/design.json` holds the key and never goes to raters.

## Raters

- At least 4, ideally 6, split evenly between groups A and B by code (odd codes A, even codes B).
- Not authors, and not told the hypotheses, the push design or the base rate. Authors may also label, but their ratings are reported separately and left out of the main numbers.
- Laptop or desktop at 100% zoom. The page records window size and pixel ratio.

## Procedure

About 300 trials, about an hour, with breaks every 75 and the option to stop and resume.

1. Six practice clips from instances outside the study, no feedback, never analysed.
2. Part 1: about half the instances in the *same* view, four clips each. 142 or 154 trials depending on the group, including 6 repeats.
3. Part 2: the other instances in the *best* view. 154 or 142 trials, including 6 repeats.

Group A sees set X in part 1 and set Y in part 2; group B the reverse. No one sees an instance in both views, and across the two groups every clip is rated in both views. Order is fixed per rater code and random, with more than 6 trials between clips of one instance and more than 30 between a clip and its repeat. No feedback at any point.

**Response:** Definitely not / Probably not / Probably yes / Definitely yes (1–4). Ratings of 3 or 4 count as calling the episode a success.

## Analysis

`scripts/analyze/human_labels.py`. Tested on simulated raters (`tests/test_human_labels.py`) before any real label.

- **Human score of a clip.** Mean over raters of each rater's z-scored rating within the view. Only the first showing counts; repeats give test-retest.
- **Main estimates**, per suite and view, on the instances all sides share:
  - pooled AUROC of S against near, S against gross, their gap, and S against P_ok at 0.75x;
  - the same within instance (ranking accuracy);
  - human minus each judge, and minus the mean of the core judges and of the API judges, on the instances each group shares (same view only for API judges, who were not run at 512 pixels). Judges at the *best* view scored a separate, earlier 512-pixel render, so one of its rollouts stands in for a clip only if it carries the clip's label and, where the task has a distance, ended within 5 mm of the rollout shown, about a pixel at 256.
- **Videos.** A clip whose video didn't carry its label on both readings is left out, with its ratings, and the count is reported.
- **Intervals.** 95% percentile bootstrap over instances, 2000 draws, paired where two scorers are compared. Each rater's own values are reported alongside. No significance threshold decides anything, and no multiplicity correction is applied, so read intervals as descriptive.
- **Question 1.** A near-miss is a visible failure if a strict majority of its raters rated it 1 or 2. Report the share, overall and by rung, and each judge's near AUROC on visible and not-visible near-misses when each side has at least 5.
- **Question 3.** A pushed success is accepted if a strict majority rated it 3 or 4. Report each judge's S against P_ok AUROC on accepted and rejected clips, same minimum. On LIBERO-Spatial, where success is close to a function of distance, also report the step in score at the 3 cm threshold, for people and for each judge: across pushed successes and near failures ending within 2 cm of it, with task effects and a slope in distance on each side. The judges' own step on all rollouts is `scripts/analyze/completion_jump.py`.
- **Label checks.** List every clip where most raters overrule the simulator, for a person to look at.
- **Reliability.** Krippendorff's ordinal alpha per group and view, on all clips and on near-misses alone. Test-retest on repeats.
- **Exploratory.** Near AUROC by thirds of target-object pixel shift; within-task correlation of human score with shift among failures; per-task human against judge near AUROC (2–3 instances per task, so noisy); first against second half of each block, to show learning.

## Exclusions

A rater is left out of the main numbers, and listed with the reason, if any of these holds:

- finishes under 90% of the assigned clips;
- has a same-view gross AUROC under 0.55, the screen judges must pass;
- has a median response under 1.5 seconds.

Raters' codes are kept, never their names. The `PILOT` code is never analysed.

## What each result would mean

Written down now so the reading can't drift to suit the result.

| Result | Reading |
|---|---|
| People well above judges on near-misses (interval above 0) | The images carry the information and the judges miss it. |
| People about equal to judges on near-misses | These near-misses are hard for people too at this view. The gap partly reflects what the images allow, and the paper must say so. |
| People show their own near/gross gap | A gap alone doesn't show a judge-specific weakness; the judge-minus-human difference does. |
| *Best* far above *same* for people | The judges' input limits people: some mix of resolution, the 8-frame sampling and the unstated tolerance. Compare with the judges, whose 512-pixel and tolerance runs barely moved. |
| *Best* about equal to *same* | None of these limits people, on these clips. It can't say which would matter alone. |
| Judges still penalise pushed successes people accept | Supports displacement-sensitive confidence. |
| Penalty concentrated on pushed successes people reject | Judges agree with people that those clips look wrong, and "displacement, not completion" must be withdrawn or narrowed. |
| People show a step at 3 cm and judges don't | People see completion there beyond distance, and the judges miss it. |
| Neither people nor judges show a step at 3 cm | The threshold isn't visible beyond distance at this view, so the judges' missing step can't be held against them. |
| People often overrule the simulator | The simulator's label doesn't match what the task means on those clips. Report which, and recheck the affected results without them. |

## Known limits, to state in any write-up

- Part 2 always comes second, since a tolerance can't be unlearned. Learning and the better view can't be fully separated; the half-block comparison gives a rough size.
- *Best* bundles sharper images, full video and the tolerance, so it gives a ceiling and doesn't attribute the lift. The wrist camera and a reference image are not included.
- A rater sees four clips of each instance and could compare across them from memory, which judges can't. This favours people, which suits a ceiling but not a fair race.
- Selection on usable instances excludes Goal tasks 3 and 7, LIBERO-10 and Meta-World. Rollouts are simulated.
- Leaving out rollouts whose label depends on when it is read means the study says nothing about how people treat an object that is still falling when the episode runs out and then lands in the goal. On LIBERO-Object that was about one failure in eight, and about half of those at the first failing rung.
- A clip can still end with the object moving, or at rest on the basket's rim or leaning into it, so long as the predicate stays false a second later. Several LIBERO-Object near-misses end that way, and a person may reasonably call some of them successes. The label check above exists for those, and whatever it finds should be reported as a finding about the labels, not as rater error.
- Goal tasks with no distance can only be checked against the stored rollout by their outcome, so a Goal video may differ from the stored rollout more than the 1 mm that holds elsewhere.
- Raters are volunteers known to the authors, so they are not a population sample. Few raters make the ensemble noisy near the chance line.

## Files and how to run

```bash
.venv/bin/python scripts/generate/sample_label_clips.py
```

Then on the cluster, where the rollouts are, after copying `results/human_labels/design.json` there:

```bash
.venv/bin/python scripts/generate/export_label_clips.py
```

```bash
for s in libero_spatial libero_object libero_goal; do sbatch --export=ALL,SUITE=$s slurm/render_label_videos.sh; done
```

Avoid the H100 nodes, where replays abort. Rerun until each log ends in `RENDER_COMPLETE`, then check `results/human_labels/video_report_*.jsonl` for `label_ok` and `same_rollout`. Copy `data/labeling_site/sheets/` and `data/labeling_site/videos/` back. The site is `data/labeling_site/`; serve it or publish it. Put each returned file in `results/human_labels/raw/` as `labels_<code>.json`, then:

```bash
.venv/bin/python scripts/analyze/human_labels.py
```

## Changes

Made before any label was collected:

- Clips were re-picked after the any-step labelling came to light. An earlier version sampled by the submission's labels, in instances usable in both the 256-pixel pool and the 512-pixel re-render.
- Part 2 shows full videos instead of 8 frames at 512 pixels, and part 1 plays its 8 frames in sequence.
- The tolerance numbers were recomputed, and the step at 3 cm was added.

Added after the first three raters' labels came in (2026-11-09), so exploratory and to be reported as such:

- Near AUROC on only the first clip of each instance a rater saw, which removes comparison with other clips of that scene from memory.
- How each demo ends: steps between opening the gripper and the last frame, read from the stored demos, set against how often people accept simulator successes. This was prompted by the label check.
- The mean over core judges is also given over only the core judges the paper counts as functional on that suite and view, by its gross screen on the whole pool (at the same view this leaves out both RoboReward-8B configurations on Spatial; at the better view it leaves out none). The planned mean over all seven is still reported beside it.

Added after the study ended (2026-11-11):

- Gemini 4 Argon, scored on both prompts as a third API family, is compared with people as its own group. The planned API mean (GPT-5.5 and Claude) is unchanged.

Nothing in the plan above has changed.
