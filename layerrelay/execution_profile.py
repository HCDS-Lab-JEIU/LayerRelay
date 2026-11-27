"""Count scheduled block calls in an FX-traceable inference entry point."""
from torch import fx


def block_call_counts(execution_model, layers, *, concrete_args=None):
    """Count calls by module identity, keeping the scheduled block bodies opaque."""
    layers = tuple(layers)
    targets = set(layers)
    paths = {module: path for path, module in execution_model.named_modules()}
    if not targets.issubset(paths):
        raise ValueError("Register the same block instances in the execution model and runner")
    if execution_model in targets:
        if targets == {execution_model}:
            return (1,) * len(layers)
        raise ValueError("Overlapping scheduled blocks cannot be counted independently")

    # A container may be an FX leaf by default. Trace through every ancestor
    # of a target, including aliases, but never enter a target's own forward.
    ancestors = set()
    for name, module in execution_model.named_modules(remove_duplicate=False):
        if module in targets:
            prefix = name.split(".")[:-1]
            for i in range(1, len(prefix) + 1):
                ancestors.add(execution_model.get_submodule(".".join(prefix[:i])))
    if targets & ancestors:
        raise ValueError("Scheduled blocks must not contain other scheduled blocks")

    class BlockTracer(fx.Tracer):
        def is_leaf_module(self, module, name):
            if module in targets:
                return True
            if module in ancestors:
                return False
            return super().is_leaf_module(module, name)

    try:
        graph = BlockTracer().trace(execution_model, concrete_args=concrete_args)
    except (fx.proxy.TraceError, TypeError) as exc:
        raise ValueError(
            "Could not trace this execution path. Bind fixed options such as steps with "
            "concrete_args. Data-dependent paths need an explicit reuse profile."
        ) from exc
    counts = dict.fromkeys(targets, 0)
    for node in graph.nodes:
        if node.op == "call_module":
            module = execution_model.get_submodule(node.target)
            if module in counts:
                counts[module] += 1
    return tuple(counts[module] for module in layers)
