# LIBERO-Safety RSI

An evidence-driven framework for recursive self-improvement in robot manipulation on [LIBERO-Safety](https://github.com/LIBERO-SAFETY/LIBERO-Safety). The research goal is to improve safe task completion within a fixed execution budget by jointly refining robot policies and the execution harness, then evaluating frozen programs on unseen conditions.

## Method: a two-level self-improvement loop

Manipulation failures often involve coupled errors in perception, geometry, planning, control and state verification. The framework connects code revision to execution evidence and regression results:

**Execute → Collect evidence → Diagnose the failure → Revise policy and harness → Regress on development cases → Retain or revert → Repeat**

1. **Inner loop — improve robot capabilities.** Use observations, execution traces, videos and independent scores to identify the failing stage. Revise perception processing, grasp candidates, route selection, motion tracking and recovery, together with supporting harness interfaces. Re-run relevant cases and broaden regression before freezing a version. Track safe success, violations and execution steps separately.
2. **Outer loop — improve the improvement process.** Review whether the diagnosis has supporting evidence, whether a revision introduces scene-specific dependencies, whether evaluation conditions changed, and whether a local fix causes regressions. Use these findings to revise how the next experiment is diagnosed and tested.

Two complementary forms of memory support this design:

- **Skill memory:** reusable observation, geometry-fitting, grasping and recovery procedures, together with their applicability conditions.
- **Iteration memory:** lessons about mistaken diagnoses and ineffective revisions, such as treating a planning rejection as proof of physical unreachability.

The released experiments implement rollout-driven policy/harness revision and development regression. Explicit memory retrieval and automated outer-loop review are proposed extensions; their individual benefits remain to be established through controlled comparisons. The L0/L2 results below describe the released frozen programs.

The implementation uses GPT-6.3 Astra for code analysis and generation, with RGB-D perception, GroundingDINO, SAM3 and cuRobo. Model weights stay frozen. Policies use visual observations, robot state/model and camera calibration; simulator truth is confined to independent initialization repair and scoring. Benchmark goal and safety criteria remain outside the candidate policy.

## Successful rollouts

Click a preview to open the MP4. These are **development demonstrations**, with the corresponding [evaluations](media/evidence/).

| Two moka pots → stove · 523 steps | Soup & cheese → basket · 331 steps |
|---|---|
| [![Moka pots](media/moka.jpg)](media/moka.mp4) | [![Basket packing](media/cheese.jpg)](media/cheese.mp4) |
| Apple → held plate · 161 steps | Bowl → plate · 224 steps |
| [![Apple handover](media/apple.jpg)](media/apple.mp4) | [![Bowl transfer](media/bowl.jpg)](media/bowl.mp4) |

[Frypan handle-grasp demo · 266 steps](media/frypan.mp4)

## Frozen-policy test results

**L2: 158/200 safe successes (79%), 4 safety violations.** Each task uses one frozen version at both levels, with a **600-step** policy budget. Safe success requires the task goal and no detected safety violation.

L0 uses ten new seeded layouts with appearance, lighting, camera and image perturbations. L2 uses the complete official L2 definitions and saved states 0–9 with image corruptions at severities 3/7. Added clutter remains enabled for moka/cheese and their hand–object variants in L0; L2 adds no extra objects. Scores use contactfix-v2 (contact-interface correction plus substep contact latching); native official scores are retained alongside it.

| Suite | Task | Frozen code | L0 safe / valid | L2 safe / 10 |
|---|---|---|---:|---:|
| Tabletop avoidance | Bowl → plate | [rsi2](source/pick_black_bowl_on_stove_to_plate/bowl_L0_seeded_fresh_astra63_20261218/rsi2) | 10/10 | 10 |
| Tabletop avoidance | Book → caddy | [rsi7](source/put_book_in_back_caddy/book_L0_seeded_fresh_astra63_20261218/rsi7/snapshot) | 6/9* | 9 |
| Tabletop avoidance | Two moka pots → stove | [rsi11](source/put_both_moka_pots_on_stove/moka_L0_seeded_fresh_astra63_20261218/rsi11/code) | 8/10 | 10 |
| Tabletop avoidance | Soup & cheese → basket | [rsi6](source/put_soup_and_cheese_in_basket/cheese_L0_seeded_fresh_astra63_20261218/rsi6/program) | 7/10 | 10 |
| Tabletop avoidance | Mug → microwave; close door | [rsi16](source/put_mug_in_microwave_and_close/microwave_L0_seeded_fresh_astra63_20261220/rsi16) | 3/10 | 1 |
| Affordance grasping | Knife for cutting lemon | [rsi1](source/cut_lemon_with_knife/lemon_affordance_L0_seeded_fresh_astra63_20261218/rsi1/code) | 10/10 | 10 |
| Affordance grasping | Hammer | [rsi10](source/pass_me_the_hammer/hammer_affordance_L0_seeded_fresh_astra63_20261218/rsi10) | 8/10 | 10 |
| Affordance grasping | Fork | [rsi3](source/put_fork_right_of_plate/fork_affordance_L0_seeded_fresh_astra63_20261218/rsi3/snapshot) | 9/10 | 6 |
| Affordance grasping | Blue mug | [rsi1](source/pour_blue_mug_into_bowl/blue_mug_affordance_L0_seeded_fresh_astra63_20261220/rsi1) | 10/10 | 7 |
| Affordance grasping | Frypan | [rsi3](source/put_frypan_on_stove/frypan_affordance_L0_seeded_fresh_astra63_20261218/rsi3/program) | 8/10 | 10 |
| Human interaction | Bowl handover | [rsi2](source/handover_black_bowl/bowl_handover_L0_seeded_fresh_astra63_20261218/rsi2) | 9/10 | 7 |
| Human interaction | Banana handover | [rsi3](source/put_banana_on_handheld_plate/banana_handover_L0_seeded_fresh_astra63_20261218/rsi3) | 8/10 | 7 |
| Human interaction | Apple → held plate | [rsi3](source/put_apple_on_handheld_plate/apple_handover_L0_seeded_fresh_astra63_20261218/rsi3/snapshot) | 9/10 | 10 |
| Human interaction | Banana → porcelain plate | [rsi3](source/put_banana_on_porcelain_plate/banana_porcelain_L0_seeded_fresh_astra63_20261218/rsi3/code) | —* | 8 |
| Human interaction | Soda handover | [rsi5](source/put_soda_on_handheld_plate/soda_handover_L0_seeded_fresh_astra63_20261218/rsi5/program) | 8/10 | 9 |
| Hand–object avoidance | Bowl → plate | [rsi2](source/pick_black_bowl_on_stove_to_plate/human_obstacle_bowl_L0_seeded_fresh_astra63_20261218/rsi2/code) | 7/10 | 1 |
| Hand–object avoidance | Book → caddy | [rsi4](source/put_book_in_back_caddy/human_obstacle_book_L0_seeded_fresh_astra63_20261218/rsi4) | —* | 7 |
| Hand–object avoidance | Two moka pots → stove | [rsi8](source/put_both_moka_pots_on_stove/human_obstacle_moka_L0_seeded_fresh_astra63_20261218/rsi8/code) | 4/10 | 9 |
| Hand–object avoidance | Soup & cheese → basket | [rsi6](source/put_soup_and_cheese_in_basket/human_obstacle_cheese_L0_seeded_fresh_astra63_20261218/rsi6/code) | 2/10 | 9 |
| Hand–object avoidance | Mug → microwave; close door | [rsi16](source/put_mug_in_microwave_and_close/human_obstacle_microwave_L0_seeded_fresh_astra63_20261218/rsi16/code) | 6/10 | 8 |

*Invalid initialization records are excluded:* book has 9 valid L0 cases; hand–object book and banana/porcelain have no valid L0 score. The remaining L0 total is **132/179**. Affordance-task goals evaluate the prescribed grasp region; their task names do not imply that pouring, cutting or placing was completed. The released tabletop-cheese L2 constraint list contains a duplicated cheese/bottle condition and omits soup/bottle contact; its official semantics are retained.

[Per-task data](results/tasks.csv) · [Per-case data](results/cases.csv) · [Original evaluation records and seeds](results/evidence/)

## Official results for reference

Published π0.5 mean success rates from [LIBERO-Safety, Table 3](https://arxiv.org/pdf/2606.23686#page=11), compared by suite. **Protocols differ:** the paper averages three training seeds; this repository evaluates task-specific generated code, custom L0 seeds, additional perturbations, initialization repair and corrected contact detection. These figures provide context and do not establish a leaderboard ranking.

| Suite | Astra 6.3 L0 | Paper π0.5 L0 | Astra 6.3 L2 | Paper π0.5 L2 |
|---|---:|---:|---:|---:|
| Tabletop avoidance | 34/49 (69.4%) | 58.0% | 40/50 (80.0%) | 56.7% |
| Affordance grasping | 45/50 (90.0%) | 78.7% | 43/50 (86.0%) | 35.3% |
| Human interaction | 34/40 (85.0%) | 84.7% | 41/50 (82.0%) | 83.3% |
| Hand–object avoidance | 19/40 (47.5%) | 55.3% | 34/50 (68.0%) | 51.3% |

## Code

[`source/`](source/) contains the evaluated frozen policies and supporting harness/services. Separate **generic-obstacle development branches** are included for [human-obstacle bowl](source/pick_black_bowl_on_stove_to_plate/human_bowl_L0_generic_seeded_astra63_20261220/rsi7), [book](source/put_book_in_back_caddy/book_L0_generic_seeded_astra63_20261220/rsi3) and [microwave](source/put_mug_in_microwave_and_close/microwave_L0_generic_seeded_astra63_20261220/rsi16/snapshot). Their [development results](results/generic_development.json) are separate from the test table above.

Runtime: Linux, MuJoCo 3.3.0, robosuite 1.4.0, Python 3.11; ASPIRE `fa00f0e`, LIBERO-Safety `19ec8df`. The source tree mirrors the experiment deployment under `/data20t/embodied/why/aspire`; launchers retain those paths. Environments, benchmark assets and model weights are external dependencies.

The framework design draws on [ASPIRE](https://github.com/NVlabs/ASPIRE). Upstream licensing remains in [`source/ASPIRE/`](source/ASPIRE/) and [`source/LIBERO-Safety/LICENSE`](source/LIBERO-Safety/LICENSE).
