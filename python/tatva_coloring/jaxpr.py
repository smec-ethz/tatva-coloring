import json

import jax._src.core as jax_core
import numpy as np


def export_jaxpr_to_dict(closed_jaxpr: jax_core.ClosedJaxpr) -> dict:
    jaxpr = closed_jaxpr.jaxpr

    var_to_id = {}
    var_shapes = {}

    def get_var_id(v: jax_core.Var) -> int:
        if v not in var_to_id:
            idx = len(var_to_id)
            var_to_id[v] = idx
            # Ensure shape dimensions are native Python ints
            if hasattr(v, "aval") and hasattr(v.aval, "shape"):
                var_shapes[idx] = [
                    int(s) if isinstance(s, (int, np.integer)) else str(s)
                    for s in v.aval.shape
                ]
            else:
                var_shapes[idx] = []
        return var_to_id[v]

    def serialize_atom(atom):
        if isinstance(atom, jax_core.Literal):
            val = atom.val
            if isinstance(val, (np.ndarray, np.generic)):
                val = val.item() if getattr(val, "ndim", 0) == 0 else val.flat[0]

            # Convert numpy scalar types to Python built-in types
            if isinstance(val, (np.integer, int)):
                val = int(val)
            elif isinstance(val, (np.floating, float)):
                val = float(val)
            elif isinstance(val, (np.bool_, bool)):
                val = bool(val)

            return {"type": "Literal", "value": val}
        elif isinstance(atom, jax_core.Var):
            return {"type": "Var", "value": get_var_id(atom)}
        else:
            raise TypeError(f"Unsupported atom type: {type(atom)}")

    def sanitize_param(v):
        """Recursively convert nested tuples, lists, dicts, numpy scalars, and JAXPRs into JSON-serializable types."""
        if isinstance(v, jax_core.ClosedJaxpr):
            return export_jaxpr_to_dict(v)
        elif isinstance(v, jax_core.Jaxpr):
            return export_jaxpr_to_dict(jax_core.ClosedJaxpr(v, ()))
        elif isinstance(v, (np.integer, int)):
            return int(v)
        elif isinstance(v, (np.floating, float)):
            return float(v)
        elif isinstance(v, (np.bool_, bool)):
            return bool(v)
        elif isinstance(v, np.ndarray):
            return sanitize_param(v.tolist())
        elif isinstance(v, (list, tuple)):
            return [sanitize_param(x) for x in v]
        elif isinstance(v, dict):
            return {str(k): sanitize_param(val) for k, val in v.items()}
        elif v is None or isinstance(v, str):
            return v
        else:
            # Fallback for dtypes, custom primitives, or functions
            return str(v)

    # Pre-register constvars, invars, and outvars
    constvars = [get_var_id(v) for v in jaxpr.constvars]
    invars = [get_var_id(v) for v in jaxpr.invars]
    outvars = [get_var_id(v) for v in jaxpr.outvars]

    eqns = []
    for eqn in jaxpr.eqns:
        in_atoms = [serialize_atom(a) for a in eqn.invars]
        out_vars = [get_var_id(v) for v in eqn.outvars]

        clean_params = {k: sanitize_param(v) for k, v in eqn.params.items()}

        eqns.append(
            {
                "primitive": eqn.primitive.name,
                "invars": in_atoms,
                "outvars": out_vars,
                "params": clean_params,
            }
        )

    const_values = {}
    if hasattr(closed_jaxpr, "consts") and closed_jaxpr.consts:
        for v, c in zip(jaxpr.constvars, closed_jaxpr.consts):
            vid = get_var_id(v)
            c_arr = np.asarray(c)
            const_values[vid] = {
                "shape": [int(s) for s in c_arr.shape],
                "data": [float(x) for x in c_arr.ravel()],
            }

    return {
        "constvars": constvars,
        "invars": invars,
        "outvars": outvars,
        "eqns": eqns,
        "var_shapes": var_shapes,
        "const_values": const_values,
        "num_total_vars": len(var_to_id),
    }


def export_jaxpr_to_json(closed_jaxpr: jax_core.ClosedJaxpr) -> str:
    return json.dumps(export_jaxpr_to_dict(closed_jaxpr))
