# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

## .

Fresh microwave experiment. RGB-D-only object geometry and state; robot self-model and camera calibration allowed. No task-object CAD, hidden object poses, goal-region dimensions or simulator segmentation. Official native goals and protected-contact scoring retained in the host only.
Baseline: state0 only, 2000 policy controls, full artifacts, external raw and actual-planner-overlay video; no wrist video.

B0 outcome: state0, valid, 454 controls, no official violation, RGB-D lift verification passed; failed before transport because the nominal staging point was inside an observed protected-object TCP exclusion.
RSI1: replace that staging point with the first observed free reachable point toward insertion, and compare planar visibility-graph routes at observation-derived clearance heights with continuous IK validation. Grasping, native scoring and the 2000-control budget are unchanged. State0 validation only.

RSI1 outcome: valid state0 failure, 682 controls, no official violation, lift verified. First side waypoint reached; next leg stopped by the live TCP exclusion check. Corner slack8mm was smaller than allowed arrival error12mm.
RSI2: corner slack30mm and transit arrival10mm, same geometry/perception/scoring. Outcome: valid state0 failure, 1073 controls, no official violation, cup still held in public final RGB. Public robot trace shows transverse drift on a long leg before the live exclusion refusal.
RSI3: follow a measured-start straight segment with12mm lookahead instead of pursuing a distant endpoint from each new pose; scale all joint deltas uniformly instead of independent clipping; select staging targets with20mm execution margin. Other grasping, geometry estimation and official scoring unchanged.

RSI3 outcome:960 controls,no violation; transverse tracking improved but held-cup motion stagnated near the door. The door was not perceived during this carry. Later whole-scene diagrams were replay-based analysis, not runtime perception.
RSI2 causal correction: zero of266 IK-to-action updates on its A-to-B segment hit the0.1rad joint limiter. Do not attribute that observed drift to joint clipping.
RSI4 outcome:505 controls,no violation; wrong door mask selected the gripper neighborhood.
RSI5 outcome:481 controls,no violation; added observed attachment/shape consistency, but the first pregrasp approach stagnated.
RSI6 outcome:1066 controls,no violation; above-target approach reached the cup, then carry stagnated. The door candidate was a narrow housing surface, not the open door.
RSI7 outcome:563 controls,no violation; selected the open-door cloud but found no free observed staging point with the coarse hand envelope.
RSI8A/RSI8B: both descend from RGB-D-only RSI7. Shared: robot-own palm/finger convex meshes instead of coarse hand AABB; observed floor placement candidate search; fixed provider seed;2000 controls; unchanged official goals/contacts. A keeps direct carry; B adds an observed-plane preopening action and visual verification before carry.
RSI8A outcome:state0 valid policy failure504 controls,no violation; candidate approach/orientation did not complete; cup transport and new placement search untested.
RSI8B outcome:state0 valid policy failure121 controls,no violation; preopening approach stopped by the estimated protected-region precheck, before completing the opening push; opening enlargement and subsequent carry untested. These trials do not establish whether preopening improves task success.
RSI8 video protocol: raw unannotated external RGB plus RGB-free policy view. Only actual accepted policy clouds are shown, with observation age; actual planned routes/targets and exclusions are logged. Point archives and planner_events preserve the source. Off-screen target arrows/XYZ were re-rendered from those same records, without new perception, simulator runs or frozen-code changes.

RSI9 (A descendant): same seeded CGN service as RSI8A. Separate in-place orientation from translation; rank accepted CGN candidates by initial orientation change; attempt observation-derived clearance alternatives and retreat after blocked approaches. Preserve robot-self envelope, placement search, native goals, scoring and 2000-step budget. Planning video now labels each accepted cloud using its actual text-segmentation query and observation step/age; no RGB background, hindsight geometry or task-object truth. Outcome: state0 valid=True, safe_success=False, violation=True, controls=975, status=front_transport_failed, lift_verified=[True]. Single-state trial; no generalization claim.

RSI10 (A descendant): RSI9 descendant; correct robot gripper root-to-public-EEF calibration; same fixed grasp seed and named actual planning video. state0: valid=True, safe_success=False, violation=False, controls=722, reason=no_observed_free_placement, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI11 (A descendant): RSI10 descendant; expand release and staging search across the actually observed interior-floor point cloud; retain corrected own-hand calibration. state0: valid=True, safe_success=False, violation=False, controls=1363, reason=front_transport_failed, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI12 (A descendant): RSI11 descendant; choose staging from insertion backward and keep 40mm execution reserve after measured 26mm descent drift; retain RGB-D-only geometry and own-hand calibration. state0: valid=True, safe_success=False, violation=False, controls=2000, reason=front_transport_failed, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI13 (A descendant): RSI12 descendant; infer opening direction from RGB-D facade; lower outside the observed front plane then insert horizontally; search held-object tilt and yaw; separate hand/cup convex 3D TCP exclusions; preserve actual observation timestamps. state0: valid=True, safe_success=False, violation=False, controls=843, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI14 (A descendant): RSI13 descendant; include own hand radius in rotation clearance; allow 15mm in-place rotation position error with orientation gate; rebuild entry from measured attained quaternion and fresh RGB-D. state0: valid=True, safe_success=False, violation=False, controls=1450, reason=release_failed, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI15 (A descendant): RSI14 descendant; on near-target lowering stagnation require fresh RGB-D cup/floor support evidence before release; recompute empty-hand 3D clearance after opening the gripper. state0: valid=True, safe_success=False, violation=False, controls=1514, reason=door_not_observed, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI16 (A descendant): RSI15 descendant; require observed cup fully behind estimated opening plane; fresh RGB-D visual insertion corrections; tighten release XY error to20mm; withdraw arm to clear door view. state0: valid=True, safe_success=False, violation=False, controls=748, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI17 (A descendant): RSI16 descendant; propose visually measured lower-body side grasps within own jaw aperture; retain CGN fallbacks, fully-inserted observation gate and actual 3D collision checks. state0: valid=True, safe_success=False, violation=False, controls=748, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI18 (A descendant): RSI17 descendant; extend observed body-side grasp bands toward the narrower lower cup; retain actual jaw aperture rejection; prioritize clearance-friendly tilted side approach. state0: valid=True, safe_success=False, violation=False, controls=748, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI20 (A descendant): RSI19 technical repair: use CameraObservation.depth_m and aim at the observed interior bounds center; retain active wrist depth support acquisition and RGB-D-only policy. state0: valid=True, safe_success=False, violation=False, controls=1116, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI19 (technical invalid): active wrist observation stopped at135 controls due to CameraObservation.depth attribute mismatch. Program error, not policy failure; complete artifacts retained. Repaired asRSI20 using depth_m and contract-field validation.

RSI21 (A descendant): RSI20 descendant; track translational and angular progress separately to avoid premature rotation stall; explicitly increase development control budget from2000 to4000 for added sensing/recovery; native predicates unchanged. state0: valid=True, safe_success=False, violation=False, controls=1779, reason=insertion_failed, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI22 (A descendant): RSI21 descendant; add thin measured RGB-D roof occupancy to hand/cup entry and correction geometry; preserve hollow interior, native scoring and explicit4000-step development budget. state0: valid=True, safe_success=False, violation=False, controls=1016, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI23 (A descendant): RSI22 descendant; repair inverse-cyclic side-grasp quaternion, derive approach/closing axes from actual rotation and check jaw symmetry; independent axis tests passed; retain measured roof, active RGB-D floor and4000-step development budget. state0: valid=True, safe_success=False, violation=False, controls=1016, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI24 (A descendant): RSI23 descendant; shorten only RGB-D body-side pregrasp from75mm to35mm after measured pregrasp IK residual16.5mm while contact IK is accurate; retain pose gates and all scene/safety information restrictions. state0: valid=True, safe_success=False, violation=False, controls=557, reason=all_candidate_approaches_failed, lift_verified=[None]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI25 (A descendant): RSI24 descendant; replace legacy grasp-phase fixed radius/downward extent with sampled own-hand rotation occupancy and attained-orientation 3D TCP exclusions; preserve native contact checks and4000-step budget. state0: valid=True, safe_success=False, violation=False, controls=2260, reason=no_observed_front_entry, lift_verified=[True]. Full frozen artifacts and raw/planning videos retained. Single-state development trial.

RSI9B (branch B, open-door stage only): reuse A-branch RGB-D door filtering; correct own-hand coordinate transform and 3D TCP exclusions; decouple orientation/translation. State0 414 controls, failure: second approach robot link6 contacted protected soap. First push visually rotated door9.71deg. Shortest distance to housing box was an unsuitable opening-progress metric. Full artifacts retained.

RSI10B (branch B, open-door stage only): retain A door perception and calibrated robot geometry; keep40deg approach; follow25deg incremental arc about RGB-D estimated attachment edge, then retreat and reobserve. Verify outward free-edge displacement instead of shortest housing-box distance. State0 419 controls, opening-stage verified:21.52deg additional panel rotation and95.0mm outward edge motion; no protected-contact violation. Official full task remains incomplete (cup/closing not attempted). One successful episode, not a robustness claim. Exactly raw external and RGB-free actual-planner videos retained.

RSI11B (branch B): Full sequence: repeat B10 opening, return home and reacquire cup; reuse CGN handle grasp.1537 controls, opening and lift verified, no violation; stopped before entry. New microwave mask included the opened door.

RSI13B (branch B): Held-checkpoint continuation at prefix1537; separate static housing using earlier accepted RGB-D support.0 suffix controls, no violation; all placement candidates rejected by full-cup/front-plane guard. Floor lower-tail sampling selected a narrow front strip.

RSI14B (branch B): Held-checkpoint continuation: median of measured floor-only depth cloud, rear support candidates,8mm entry clearance.0 suffix controls; geometric candidates found, IK pose residuals rejected them.

RSI15B (branch B): Held-checkpoint continuation: multi-seed IK and more relative cup orientations.337 suffix controls,1874 equivalent total, no violation. Transfer and rotation reached; external cup segmentation then selected a distant region; held localization rejected it.

RSI12B (branch B): Host-only reset checkpoints at B11 controls419 (door open) and1537 (cup held). Public-action replay exact; cross-instance physical/public-observation restoration exact;12 recorded continuation controls and12 repeated hold controls verified. Policy memory contains accepted RGB-D and public robot states only. Bootstrap script first compared different sensor sampling times; standalone validation corrects that comparison and verifies actual trajectory continuity.

RSI16B (branch B): Held-checkpoint continuation: external/wrist association around measured motion prediction, local transfer anchors.351 suffix controls,1888 equivalent total, no violation. Fresh held geometry after rotation invalidated the proposed insertion.

RSI17B (branch B): Hard2000 total budget including1537 prefix controls. Replan after rotation from fresh RGB-D held geometry.463 suffix controls,2000 total, no violation, task incomplete during transfer. Next round shortens the full opening/grasp prefix.

RSI18B (branch B): 2000-step full rollout. Shortened post-opening reposition and deferred active inspection.419 controls, no violation; appliance and interior segmentation unavailable with arm occlusion.

RSI19B (branch B): Defer cavity perception until after grasp; retain timestamped housing.419 controls, no violation; every grasp IK failed from post-opening joint seed.

RSI20B (branch B): Use current, initial and blended robot joint seeds for grasp IK. Valid handle grasp recovered.528 controls; link6 contacted protected soap during in-place reorientation. Next round restores tested post-opening return pose.

RSI21B (branch B): Restored tested post-opening return; grasp and lift succeeded.1289-step held checkpoint verified exactly;1304 total, no violation. External-only floor support too narrow; all entry candidates rejected.

RSI22B (branch B): Resume B21 held checkpoint; refresh actual external+wrist depth and cache repeated geometry.15 suffix,1304 equivalent total, no violation; floor support still insufficient for entry.

RSI23B (branch B): Use initial wrist orientation for fingertip door push; active wrist floor inspection restored. Opening verified in211 controls. Held checkpoint1193 controls, exact restore verified.1873 total, no violation; partially clipped cup view shifted localization after first rotation; subsequent reorientation stalled.

RSI24B (branch B): Track held RGB-D surface through rotation, cross-check fresh visible points.677 suffix,1870 total, no violation. All fresh points compatible; continued clearance perception overwrote tracked reference; second turn stalled.

RSI25B (branch B): Add local5-20deg candidates after rotation.677 suffix,1870 total, no violation; same second-turn stall, no improvement.

RSI26B (branch B): Keep held tracking through clearance and anchor moves. Interrupted during prolonged candidate search after292 suffix controls (1485 equivalent total). Incomplete run, no final task score; existing artifacts retained. B27 caches identical support projections and orders smaller rotations first.

RSI27B (branch B): Sort entry rotations by angular distance, require1-degree attained orientation, cache identical support projections.176 suffix,1369 total,no violation. Placement found; old height-plane transport has no route.

RSI28B (branch B): Add 3D visibility routes around observed exclusions with continuous IK.428 suffix,1621 total; mug contacted soap during transit; held geometry stale.

RSI29B (branch B): Refresh held RGB-D every10 controls and revalidate route.266 suffix,1459 total,no violation. Current TCP falls inside updated estimated padding, so replanning stopped.

RSI30B (branch B): Allow monotone retreat out of newly estimated padding, then replan.421 suffix,1614 total; retreat succeeded, later mug-soap contact. Cached soap surface undercovers approach-facing side; B31 adds both-view protected perception.

RSI31B (branch B): Refresh protected objects from external and wrist RGB-D; observed approach-facing soap boundary extends about4cm beyond prior single-view support.463 suffix,1656 total,no violation. Corner live precheck blocked execution; B32 adds replanning.

RSI32B (branch B): Replan after live precheck. Completed807 suffix controls,2000 total,no violation; entry descent stalled. Independent diagnostics recorded wrist-link6 contact with microwave from suffix633 to807. Image refresh reset the local progress counter. B33 persists it and increases visually verified opening; also combines empty-hand translation and orientation.

RSI33B (branch B): Full2000-step run prepared with combined approach, persistent progress and a wider visual opening request. Ended670 steps,no violation; repeated push attempts reached only24-25deg observed increment, below requested30deg. Combined grasp approach was not reached. Reuse the previously achieved opening in following stages; add robot link6 versus observed door checks.

RSI34B (branch B): Add robot self-model link6 FK and collision projections against observed door/protected geometry at candidate IK, path samples and commanded joint increments. Self-FK public TCP error below0.14mm; offline checks detect B32 blocked poses.14 suffix,1207 total,no violation;500 orientation candidates yielded no feasible aligned front entry. B35 adds lateral front-entry positions.

RSI35B (branch B): Add lateral front-entry samples scaled by observed cavity-floor width.409 suffix,1602 total,no violation. Reached entry in261 suffix controls, then mug contacted observed lower edge during insertion and live geometry check stopped it. Next round refreshes entry geometry and inserts higher before lowering.

RSI36B (branch B): Raise insertion30mm above release, refresh geometry at entry and during insertion.14 suffix,1207 total,no violation; no feasible observed entry, with roof constraints rejecting most candidates. B37 tests18mm within observed vertical space.

RSI38B (branch B): Added lower transit plane samples above observed support. Interrupted during route search after88 suffix controls (1281 equivalent); incomplete, no final score. B37 trace showed terminal IK branch collision, so B39 tests local IK reseeding. Existing artifacts retained.

RSI37B (branch B): Use18mm insertion clearance and arrival refresh.88 suffix,1281 total,no violation. Entry pose passed multi-seed IK, but continuous route IK repeatedly chose a different wrist branch contacting the observed door;208 route attempts exhausted. Geometric graph also sampled only higher planes. B38 explores lower planes; B39 addresses IK branch selection.

RSI26 (A descendant): Search reachable intermediate reorientation anchors from measured pose and robot home; transfer using current held geometry, refresh RGB-D, then rotate and replan. State0:2767 controls under the historical4000-step budget, no official violation, task incomplete; no_observed_front_entry.

RSI39B (branch B): Locally reseed IK after nominal branch rejection and check commanded joint-interpolation FK sweeps.267 suffix controls,1460 equivalent total, no violation. Reached near the entry; updated held geometry invalidated the original front target (front_transport_failed). A front-approach checkpoint at1460 was replayed and restored exactly.

RSI40B (branch B): Reselect front-entry targets after live invalidation and exclude previously blocked nearby targets.267 suffix controls,1460 equivalent total, no violation; front_replan_no_alternative. Diagnosis: tracked cup model retained an approximately3cm outdated lateral surface relative to the fresh high-confidence observation.

RSI41B (branch B): Resume the verified B39 front checkpoint at1460 with540 remaining controls. Revalidate held surfaces using sufficiently complete, high-confidence fresh RGB-D; trim outdated points and update the visible center.0 suffix controls,1460 equivalent total, no violation; no_observed_front_entry. Official task remained incomplete.

Retention update (2026-12-02): At the user's request, only this iteration summary is retained in the microwave task directory. All experiment code, raw results, videos, logs, observations, and checkpoints were deleted. Earlier statements that artifacts were retained describe their historical status before this cleanup. Stage continuation results include their recorded prefix controls and are distinct from full initial-state trials. The full microwave task had not succeeded when this experiment was stopped.


## Source recovery for this repository

The server/archive retained only the preceding summary after cleanup. The final RGB-D-only restart's A-descendant RSI26 and B-descendant RSI41B were recovered from local preparation directories. Earlier prior-assisted microwave code is excluded. The preserved working copies are not a replacement for deleted rollout/checkpoint evidence. RSI41B requires the deleted RSI39B front-approach checkpoint; full execution cannot be reproduced from this code-only snapshot alone.
