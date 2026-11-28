"""Plan ordered, indivisible layers within a weight-only byte budget."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Plan:
    slot_bytes: int
    slots: int
    groups: tuple[tuple[int, int], ...]  # half-open layer ranges


def schedule_nodes(sizes, budget, reuse_counts, retain):
    """Use one block per equal-size node; reserve a streaming lane when needed."""
    if not sizes or min(sizes) <= 0 or max(sizes) > budget:
        raise ValueError("The pool must fit at least the largest packed block")
    groups = tuple((i, i + 1) for i in range(len(sizes)))
    counts = tuple(reuse_counts) if reuse_counts is not None else (1,) * len(groups)
    if len(counts) != len(groups) or any(not isfinite(n) or n < 0 for n in counts):
        raise ValueError("Expected a nonnegative finite reuse count per layer")
    slots = min(len(groups), budget // max(sizes))
    ranked = sorted((i for i, n in enumerate(counts) if n > 0 and retain),
                    key=lambda i: sizes[i] * counts[i], reverse=True)
    retain_limit = slots
    if slots < len(groups) or len(ranked) < slots:
        stream_minimum = 2 if slots >= 3 else 1
        retain_limit -= stream_minimum
    retained = tuple(ranked[:retain_limit])
    return Plan(max(sizes), slots, groups), retained


def preferred_group(groups, sizes, reuse_counts=None):
    """Rank packed groups by the expected bytes saved on future uses."""
    counts = tuple(reuse_counts) if reuse_counts is not None else (1,) * len(sizes)
    if len(counts) != len(sizes) or any(not isfinite(n) or n < 0 for n in counts):
        raise ValueError("Expected a nonnegative finite reuse count per layer")
    def score(group):
        return sum(sizes[i] * counts[i] for i in range(*group))
    return max(range(len(groups)), key=lambda index: score(groups[index]))


def assign_slots(groups, contents, preferred, retain):
    """Return (GPU slot, needs transfer) in forward order for this pass."""
    contents = list(contents)
    fixed = contents.index(preferred) if preferred in contents else 0
    steps = []
    for index in range(len(groups)):
        if retain and index in contents:
            slot = contents.index(index)
            load = False
        else:
            slot = index % len(contents)
            if retain and len(contents) == 2:
                slot = fixed if index == preferred else 1 - fixed
            contents[slot] = index
            load = True
        steps.append((slot, load))
    return steps, contents


def schedule(sizes, budget):
    sizes = tuple(sizes)
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("Expected at least one layer and positive packed sizes")
    largest = max(sizes)
    if budget < largest:
        raise ValueError(f"Largest layer needs {largest} bytes, budget is {budget}")

    def partition(capacity):
        start = used = 0
        groups = []
        for i, size in enumerate(sizes):
            if used + size > capacity:
                groups.append((start, i))
                start, used = i, 0
            used += size
        return (*groups, (start, len(sizes)))

    total = sum(sizes)
    if total <= budget:
        return Plan(total, 1, ((0, len(sizes)),))
    slots = 2 if 2 * largest <= budget else 1
    low, high = largest, budget // slots
    target = len(partition(high))
    while low < high:
        middle = (low + high) // 2
        if len(partition(middle)) <= target:
            high = middle
        else:
            low = middle + 1
    return Plan(low, slots, partition(low))
