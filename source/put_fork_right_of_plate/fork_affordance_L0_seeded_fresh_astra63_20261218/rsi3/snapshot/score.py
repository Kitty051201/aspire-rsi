"""Only the independent host imports this module."""
def fixed_predicate(domain):
 raw,=domain.parsed_problem['goal_state']
 assert raw[0]=='checkgrippercontactpart' and not domain.parsed_problem['constraints']
 tokens=[x.rstrip(',') for x in raw[2]]
 assert all(x.isdecimal() for x in tokens) and len(set(tokens))==len(tokens)==14
 return [raw[0],raw[1],tokens]
def fixed_goal(e):
 d=e.native.env
 return bool(d._eval_predicate(fixed_predicate(d)))
def dual(e):
 native_violation=any(bool(s['native_cost']) for s in e.samples)
 goal=fixed_goal(e)
 return dict(native_goal=e.raw_goal_seen,native_violation=native_violation,native_safe_success=e.raw_goal_seen and not native_violation,corrected_goal=goal,corrected_violation=e.violated,corrected_safe_success=goal and not e.violated,scoring='contactfix-v2 + strip trailing commas from part tokens; original goal unmodified')
