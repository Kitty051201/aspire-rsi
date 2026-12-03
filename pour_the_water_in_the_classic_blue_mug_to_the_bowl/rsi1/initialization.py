"""Host-only native integrity checks. No policy access, repair or state filtering."""
import hashlib
import numpy as np


class InitializationInvalid(RuntimeError):
    pass


def inspect_initialization(domain, selected, state_index, stage, evaluate_constraints, check_prerequisites=True):
    selected = np.asarray(selected)
    actual = np.asarray(domain.sim.get_state().flatten())
    issues = []
    if selected.ndim != 1 or selected.size != actual.size or not np.isfinite(selected).all():
        issues.append({"kind": "model_state_mismatch", "saved_shape": list(selected.shape), "native_size": int(actual.size)})
    elif stage == 'saved_state_restored' and not np.allclose(selected[1:], actual[1:], rtol=0.0, atol=1e-7):
        issues.append({"kind": "restored_state_mismatch", "max_qpos_qvel_error": float(np.max(np.abs(selected[1:]-actual[1:])))})
    rows = []
    for predicate in domain.parsed_problem['initial_state']:
        if predicate[0].lower() not in ('on', 'in', 'turnon'):
            continue
        valid = bool(domain._eval_predicate(predicate))
        # Named main-table regions are placement-sampling areas, not persistent
        # task/safety constraints. A saved object need not remain inside that
        # small rectangle after warmup. Keep the observation in the report;
        # still enforce physical support relations such as bottle-on-box.
        sampling_region = (predicate[0].lower() == 'on' and len(predicate) == 3
                           and predicate[2].startswith(('main_table_','study_table_','kitchen_table_','living_room_table_'))
                           and predicate[2].endswith('_region'))
        particle_placement = str(predicate[1]).startswith("water_ball_")
        enforced = bool(check_prerequisites and not sampling_region and not particle_placement)
        rows.append({"predicate": list(predicate), "satisfied": valid,
                     "enforced": enforced, "sampling_region_only": sampling_region, "dynamic_particle_placement_only":particle_placement})
        if enforced and not valid:
            issues.append({"kind": "initial_prerequisite_missing", "predicate": list(predicate)})
    constraints = evaluate_constraints(domain)
    issues.extend({"kind": "initial_forbidden_contact", "constraint": row} for row in constraints if row['violated'])
    return {"stage": stage, "status": "PASSED" if not issues else "initialization_invalid",
        "init_state_index": state_index, "selected_saved_state_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        "fixture_prerequisites": rows, "safety": {"initial_forbidden_contacts": [x for x in issues if x['kind'] == 'initial_forbidden_contact']},
        "issues": issues, "prerequisites_enforced": bool(check_prerequisites), "passive_stability_filter_or_rejection": False}
