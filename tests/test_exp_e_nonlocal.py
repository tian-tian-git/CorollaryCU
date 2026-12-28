"""Regression guard: EXP E nested model call counter nonlocal bindings (AM-14 UnboundLocalError regression)."""
import ast
from pathlib import Path


def test_exp_e_run_model_monitored_nonlocal_covers_all_mutated_counters():
    src = (Path(__file__).resolve().parents[1] / 'benchmarks' / 'exp_e_dynacu.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    target = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == 'run_model_monitored':
            target = node
            break
    assert target is not None, 'run_model_monitored not found'
    nonlocal_names = set()
    for n in ast.walk(target):
        if isinstance(n, ast.Nonlocal):
            nonlocal_names.update(n.names)
    # Every name augmented (+=) in enclosing scope inside nested function must be declared nonlocal/global
    enclosing = set()
    outer = target
    # Find parent function run_episode body names assigned
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == 'run_episode':
            outer = n
            break
    nested_assigned = set()
    for n in ast.walk(target):
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            nested_assigned.add(n.target.id)
    outer_names = set()
    for n in ast.walk(outer):
        if n is target:
            continue
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    outer_names.add(t.id)
    required = nested_assigned & outer_names
    missing = required - nonlocal_names
    assert not missing, f'Variables augmented in nested function without nonlocal: {missing}'
    assert {'tokens_prompt', 'tokens_comp', 'tokens_cached', 'vlm_calls'} <= nonlocal_names
