from collections.abc import Iterable, Iterator, Callable

from caspailleur.registries import CASMINER_ALGORITHMS, T

@CASMINER_ALGORITHMS.register(
    'CarpathiaG',
    output='minimal generator',
    direction='descending',
    traversal_type='width',
)
def CarpathiaG(
        ground_set: Iterable[T],
        support_func: Callable[[Iterable[T]], int],
        min_support: int = None
) -> Iterator[tuple[frozenset[T], dict]]:
    # Preparation stage
    ground_set = list(ground_set)
    ground_len = len(ground_set)
    support_max = support_func([])
    test_support = min_support is not None

    # Main loop
    yield frozenset(), {'support': support_max}

    cur_level_generators = {tuple(): support_max}
    for level in range(1, ground_len+1):
        prev_level_generators = cur_level_generators
        if not prev_level_generators:
            break

        cur_level_generators = dict()
        for old_gen, old_support in prev_level_generators.items():
            last_added = ground_set.index(old_gen[-1]) if old_gen else -1
            for m in ground_set[last_added+1:]:
                candidate = old_gen + (m,)
                # every subset of a min generator should be a min generator
                subdescriptions = [candidate[:i]+candidate[i+1:] for i in range(len(candidate))]
                if any(sub not in prev_level_generators for sub in subdescriptions):
                    continue

                # every subset of a min generator should output another (greater) support
                support = support_func(candidate)
                if any(prev_level_generators[sub] == support for sub in subdescriptions):
                    continue
                # now we know that candidate is a minimal generator
                if test_support:
                    if support < min_support:
                        continue
                # now we know that candidate is a frequent generator
                yield frozenset(candidate), {'support': support}
                cur_level_generators[candidate] = support


@CASMINER_ALGORITHMS.register(
    'CarpathiaSG',
    output='smallest generator',
    direction='descending',
    traversal_type='width',
)
def CarpathiaSG(
        ground_set: Iterable[T],
        support_func: Callable[[Iterable[T]], int],
        min_support: int = None
) -> Iterator[tuple[frozenset[T], dict]]:
    """CarpathiaG algorithm adapted for mining the smallest generators (i.e. passkeys)

    A set D is a smallest generator if there is no generator of a smaller size that gives the same closure.
    Expressed with `support_func`, D is a smallest generator if there is no generator E
        s.t. len(E) < len(D), support_func(D)=support_func(E)=support_func(D | E)
    """
    # Preparation stage
    ground_set = list(ground_set)
    ground_len = len(ground_set)
    support_max = support_func([])
    test_support = min_support is not None

    # Main loop
    yield frozenset(), {'support': support_max}

    cur_level_generators = {tuple(): support_max}
    generators_per_support: dict[int, list[tuple]] = {support_max: [tuple()]}
    for level in range(1, ground_len+1):
        prev_level_generators = cur_level_generators
        if not prev_level_generators:
            break

        cur_level_generators = dict()
        for old_gen, old_support in prev_level_generators.items():
            last_added = ground_set.index(old_gen[-1]) if old_gen else -1
            for m in ground_set[last_added+1:]:
                candidate = old_gen + (m,)
                # every subset of a min generator should be a min generator
                subdescriptions = [candidate[:i]+candidate[i+1:] for i in range(len(candidate))]
                if any(sub not in prev_level_generators for sub in subdescriptions):
                    continue

                # every subset of a min generator should output another (greater) support
                support = support_func(candidate)
                if any(prev_level_generators[sub] == support for sub in subdescriptions):
                    continue
                # now we know that candidate is a minimal generator
                if test_support:
                    if support < min_support:
                        continue
                # now we know that candidate is a frequent minimal generator
                if support in generators_per_support:
                    exists_smaller_generator = any(
                        support_func(same_support_gen+candidate)==support
                        for same_support_gen in generators_per_support[support]
                        if len(same_support_gen) < len(candidate)
                    )
                    if exists_smaller_generator:
                        continue
                else:
                    generators_per_support[support] = []
                generators_per_support[support].append(candidate)

                # now we know that candidate is a frequent generator
                yield frozenset(candidate), {'support': support}
                cur_level_generators[candidate] = support
