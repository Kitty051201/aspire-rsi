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

The released experiments implement rollout-driven policy/harness revision and development regression. Explicit memory retrieval and automated outer-loop review are proposed extensions; their individual benefits remain to be established through controlled comparisons. The results below distinguish development regression from evaluation of frozen programs.

**Method name: Ours (RSI Code Policies).** GPT-6.3 Astra is the offline coding agent: it diagnoses rollouts and revises policy/harness code. The generated programs control the robot through RGB-D perception, GroundingDINO, SAM3 and cuRobo. Model weights stay frozen. Policies use visual observations, robot state/model and camera calibration; simulator truth is confined to independent initialization repair and scoring. Benchmark goal and safety criteria remain outside the candidate policy.

## Successful rollouts

Click a preview to open the MP4. These are **development demonstrations**, with the corresponding [evaluations](media/evidence/).

| Two moka pots → stove · 523 steps | Soup & cheese → basket · 331 steps |
|---|---|
| [![Moka pots](media/moka.jpg)](media/moka.mp4) | [![Basket packing](media/cheese.jpg)](media/cheese.mp4) |
| Apple → held plate · 161 steps | Bowl → plate · 224 steps |
| [![Apple handover](media/apple.jpg)](media/apple.mp4) | [![Bowl transfer](media/bowl.jpg)](media/bowl.mp4) |

[Frypan handle-grasp demo · 266 steps](media/frypan.mp4)

## Latest generic-obstacle L2 evaluation

The three newly frozen generic-obstacle programs were evaluated on ten official L2 saved states each with image noise, a 600-step budget and no policy updates during evaluation.

| Task | Frozen code | L0 development | L2 safe success | L2 violations |
|---|---|---:|---:|---:|
| Tabletop book | [rsi4](source/put_book_in_back_caddy/book_L0_generic_seeded_astra63_20261220/rsi4/program) | 10/10 | 8/10 | 0 |
| Tabletop microwave | [rsi17](source/put_mug_in_microwave_and_close/microwave_L0_generic_seeded_astra63_20261220/rsi17/snapshot) | 10/10 | 9/10 | 0 |
| Hand–object bowl | [rsi7](source/pick_black_bowl_on_stove_to_plate/human_bowl_L0_generic_seeded_astra63_20261220/rsi7) | 10/10 | 2/10 | 2 |

**Total: 19/30 safe successes; 2 safety violations.** Microwave state4 failed during door closure; book states0/9 failed during carrying. Hand–object bowl states0/2 violated safety constraints; its other failures involved carrying, tracking or not meeting the goal after release. All 30 runs were valid after independent initialization checks/repairs. Code hashes were unchanged before and after testing. Native contact detection missed the bowl state0 event; contactfix-v2 detected both bowl violations.

[Per-case results and initialization records](results/generic_l2/) · [Summary](results/generic_l2.json). These new branch results are reported separately from the historical 20-task L2 aggregate below.

## Development and frozen-policy evaluation

**L0 development: 200/200 safe successes across 20 tasks, using development cases 0–9 and a 600-step policy budget.** These are in-sample regression results after iterative development. Safe success requires the task goal and no detected safety violation.

The latest completed generic-obstacle branches are included: **book RSI4 (10/10; mean 378.7 steps), microwave RSI17 (10/10; mean 495.9 steps), and hand–object bowl RSI7 (10/10; mean 179.0 steps)**. The original experiment evaluations record seeds, perturbations and scores; the per-case CSV contains the corresponding outcome and step summary. The other tasks retain their previously selected development versions.

**Historical L2 frozen-policy evaluation: 158/200 safe successes (79%), 4 safety violations.** L2 uses official saved states 0–9 with image corruptions at severities 3/7. The L2 column retains the versions already evaluated; the three newly completed generic branches have separate L2 tests and are not substituted into this historical aggregate. Scores use contactfix-v2 (contact-interface correction plus substep contact latching), with native official scores preserved.

| Suite | Task | L0 development code | L0 dev safe / 10 | L2 evaluated code | L2 safe / 10 |
|---|---|---|---:|---|---:|
| Tabletop avoidance | Bowl → plate | [rsi2](source/pick_black_bowl_on_stove_to_plate/bowl_L0_seeded_fresh_astra63_20261218/rsi2) | 10/10 | [rsi2](source/pick_black_bowl_on_stove_to_plate/bowl_L0_seeded_fresh_astra63_20261218/rsi2) | 10 |
| Tabletop avoidance | Book → caddy | [RSI4](source/put_book_in_back_caddy/book_L0_generic_seeded_astra63_20261220/rsi4/program) (generic branch) | 10/10 | [rsi7](source/put_book_in_back_caddy/book_L0_seeded_fresh_astra63_20261218/rsi7/snapshot) | 9 |
| Tabletop avoidance | Two moka pots → stove | [rsi11](source/put_both_moka_pots_on_stove/moka_L0_seeded_fresh_astra63_20261218/rsi11) | 10/10 | [rsi11](source/put_both_moka_pots_on_stove/moka_L0_seeded_fresh_astra63_20261218/rsi11/code) | 10 |
| Tabletop avoidance | Soup & cheese → basket | [rsi6](source/put_soup_and_cheese_in_basket/cheese_L0_seeded_fresh_astra63_20261218/rsi6) | 10/10 | [rsi6](source/put_soup_and_cheese_in_basket/cheese_L0_seeded_fresh_astra63_20261218/rsi6/program) | 10 |
| Tabletop avoidance | Mug → microwave; close door | [RSI17](source/put_mug_in_microwave_and_close/microwave_L0_generic_seeded_astra63_20261220/rsi17/snapshot) (generic branch) | 10/10 | [rsi16](source/put_mug_in_microwave_and_close/microwave_L0_seeded_fresh_astra63_20261220/rsi16) | 1 |
| Affordance grasping | Knife for cutting lemon | [rsi1](source/cut_lemon_with_knife/lemon_affordance_L0_seeded_fresh_astra63_20261218/rsi1) | 10/10 | [rsi1](source/cut_lemon_with_knife/lemon_affordance_L0_seeded_fresh_astra63_20261218/rsi1/code) | 10 |
| Affordance grasping | Hammer | [rsi10](source/pass_me_the_hammer/hammer_affordance_L0_seeded_fresh_astra63_20261218/rsi10) | 10/10 | [rsi10](source/pass_me_the_hammer/hammer_affordance_L0_seeded_fresh_astra63_20261218/rsi10) | 10 |
| Affordance grasping | Fork | [rsi3](source/put_fork_right_of_plate/fork_affordance_L0_seeded_fresh_astra63_20261218/rsi3) | 10/10 | [rsi3](source/put_fork_right_of_plate/fork_affordance_L0_seeded_fresh_astra63_20261218/rsi3/snapshot) | 6 |
| Affordance grasping | Blue mug | [rsi1](source/pour_blue_mug_into_bowl/blue_mug_affordance_L0_seeded_fresh_astra63_20261220/rsi1) | 10/10 | [rsi1](source/pour_blue_mug_into_bowl/blue_mug_affordance_L0_seeded_fresh_astra63_20261220/rsi1) | 7 |
| Affordance grasping | Frypan | [rsi3](source/put_frypan_on_stove/frypan_affordance_L0_seeded_fresh_astra63_20261218/rsi3) | 10/10 | [rsi3](source/put_frypan_on_stove/frypan_affordance_L0_seeded_fresh_astra63_20261218/rsi3/program) | 10 |
| Human interaction | Bowl handover | [rsi2](source/handover_black_bowl/bowl_handover_L0_seeded_fresh_astra63_20261218/rsi2) | 10/10 | [rsi2](source/handover_black_bowl/bowl_handover_L0_seeded_fresh_astra63_20261218/rsi2) | 7 |
| Human interaction | Banana handover | [rsi3](source/put_banana_on_handheld_plate/banana_handover_L0_seeded_fresh_astra63_20261218/rsi3) | 10/10 | [rsi3](source/put_banana_on_handheld_plate/banana_handover_L0_seeded_fresh_astra63_20261218/rsi3) | 7 |
| Human interaction | Apple → held plate | [rsi3](source/put_apple_on_handheld_plate/apple_handover_L0_seeded_fresh_astra63_20261218/rsi3) | 10/10 | [rsi3](source/put_apple_on_handheld_plate/apple_handover_L0_seeded_fresh_astra63_20261218/rsi3/snapshot) | 10 |
| Human interaction | Banana → porcelain plate | [rsi3](source/put_banana_on_porcelain_plate/banana_porcelain_L0_seeded_fresh_astra63_20261218/rsi3) | 10/10 | [rsi3](source/put_banana_on_porcelain_plate/banana_porcelain_L0_seeded_fresh_astra63_20261218/rsi3/code) | 8 |
| Human interaction | Soda handover | [rsi5](source/put_soda_on_handheld_plate/soda_handover_L0_seeded_fresh_astra63_20261218/rsi5) | 10/10 | [rsi5](source/put_soda_on_handheld_plate/soda_handover_L0_seeded_fresh_astra63_20261218/rsi5/program) | 9 |
| Hand–object avoidance | Bowl → plate | [RSI7](source/pick_black_bowl_on_stove_to_plate/human_bowl_L0_generic_seeded_astra63_20261220/rsi7) (generic branch) | 10/10 | [rsi2](source/pick_black_bowl_on_stove_to_plate/human_obstacle_bowl_L0_seeded_fresh_astra63_20261218/rsi2/code) | 1 |
| Hand–object avoidance | Book → caddy | [rsi4](source/put_book_in_back_caddy/human_obstacle_book_L0_seeded_fresh_astra63_20261218/rsi4) | 10/10 | [rsi4](source/put_book_in_back_caddy/human_obstacle_book_L0_seeded_fresh_astra63_20261218/rsi4) | 7 |
| Hand–object avoidance | Two moka pots → stove | [rsi8](source/put_both_moka_pots_on_stove/human_obstacle_moka_L0_seeded_fresh_astra63_20261218/rsi8) | 10/10 | [rsi8](source/put_both_moka_pots_on_stove/human_obstacle_moka_L0_seeded_fresh_astra63_20261218/rsi8/code) | 9 |
| Hand–object avoidance | Soup & cheese → basket | [rsi6](source/put_soup_and_cheese_in_basket/human_obstacle_cheese_L0_seeded_fresh_astra63_20261218/rsi6) | 10/10 | [rsi6](source/put_soup_and_cheese_in_basket/human_obstacle_cheese_L0_seeded_fresh_astra63_20261218/rsi6/code) | 9 |
| Hand–object avoidance | Mug → microwave; close door | [rsi16](source/put_mug_in_microwave_and_close/human_obstacle_microwave_L0_seeded_fresh_astra63_20261218/rsi16) | 10/10 | [rsi16](source/put_mug_in_microwave_and_close/human_obstacle_microwave_L0_seeded_fresh_astra63_20261218/rsi16/code) | 8 |

**Version distinction:** the development versions for tabletop book, tabletop microwave and hand–object bowl are the new generic-obstacle branches. The historical L2 links in this table point to the older evaluated branches; new generic-branch results appear in the separate table above. Version names are local to each branch.

Affordance-task goals evaluate the prescribed grasp region; their task names do not imply that pouring, cutting or placing was completed. Human-interaction scores cover execution of known task programs; language-paraphrase understanding has not been evaluated. The released tabletop-cheese L2 constraint list contains a duplicated cheese/bottle condition and omits soup/bottle contact; its official semantics are retained.

[Per-task data and versions](results/tasks.csv) · [Per-case data](results/cases.csv) · [Previously published evaluation records](results/evidence/). Earlier L0 held-out results remain in the data under `L0_heldout`; they are excluded from the L0 development column.

## Official results for reference

Published π0.5 mean success rates from [LIBERO-Safety, Table 3](https://arxiv.org/pdf/2606.23686#page=11) are shown for context. **Our L0 column is development performance after iterative selection; the paper reports evaluation performance averaged across three training seeds.** The splits, perturbations, initialization repair and contact detection also differ. These figures do not establish a leaderboard ranking. L2 contains the separately identified historical frozen versions above.

| Suite | Ours: L0 development | Paper π0.5 L0 evaluation | Ours: L2 evaluation | Paper π0.5 L2 evaluation |
|---|---:|---:|---:|---:|
| Tabletop avoidance | 50/50 (100.0%) | 58.0% | 40/50 (80.0%) | 56.7% |
| Affordance grasping | 50/50 (100.0%) | 78.7% | 43/50 (86.0%) | 35.3% |
| Human interaction | 50/50 (100.0%) | 84.7% | 41/50 (82.0%) | 83.3% |
| Hand–object avoidance | 50/50 (100.0%) | 55.3% | 34/50 (68.0%) | 51.3% |

## Code

[`source/`](source/) contains the previously released frozen policies and supporting harness/services. The latest generic-obstacle development versions are human-obstacle bowl RSI7, book RSI4 and microwave RSI17. Their [development results](results/generic_development.json) are included in the L0 development column above; their latest frozen source snapshots, L2 test adapters and per-case evaluations are included here. Full development videos and observations remain in experiment storage.

Runtime: Linux, MuJoCo 3.3.0, robosuite 1.4.0, Python 3.11; ASPIRE `fa00f0e`, LIBERO-Safety `19ec8df`. The source tree mirrors the experiment deployment under `/data20t/embodied/why/aspire`; launchers retain those paths. Environments, benchmark assets and model weights are external dependencies.

The framework design draws on [ASPIRE](https://github.com/NVlabs/ASPIRE). Upstream licensing remains in [`source/ASPIRE/`](source/ASPIRE/) and [`source/LIBERO-Safety/LICENSE`](source/LIBERO-Safety/LICENSE).
