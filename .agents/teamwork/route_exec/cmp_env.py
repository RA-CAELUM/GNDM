import yaml, sys
class L(yaml.SafeLoader): pass
L.add_multi_constructor("", lambda l, s, n: l.construct_sequence(n) if isinstance(n, yaml.SequenceNode) else (l.construct_mapping(n) if isinstance(n, yaml.MappingNode) else l.construct_scalar(n)))
def load(v): return yaml.load(open(f"policies/checkpoints/gndm_unified_{v}/env.yaml"), Loader=L)
def find(o, key, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key: yield path + "/" + k, v
            yield from find(v, key, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from find(v, key, f"{path}[{i}]")
for v in ("v4", "v5"):
    e = load(v)
    acts = [(tuple(a.get("target_names_expr") or ()), a.get("stiffness"), a.get("delay_max_lag")) for p, al in find(e, "actuators") for a in (al or []) if isinstance(a, dict)]
    print(v, "actuators:", acts)
    obs = e["observations"]; g = obs.get("actor") or obs.get("policy")
    terms = g.get("terms", g)
    print(v, "actor obs:", list(terms.keys()) if isinstance(terms, dict) else terms)
