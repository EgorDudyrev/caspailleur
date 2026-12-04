from collections import deque
from collections.abc import Callable, Hashable
from functools import reduce
from typing import List, Dict, Tuple, Iterator, Iterable, TypeVar, Protocol, Generator, Optional
from bitarray import frozenbitarray as fbarray, bitarray
from bitarray.util import subset, zeros as bazeros, any_and
from tqdm.auto import tqdm

from caspailleur.algorithms.order import check_topologically_sorted
from caspailleur.algorithms.base_functions import select_subsets_vertical_ba, powerset


T = TypeVar('T', bound=Hashable)
class ClosureIteratorProtocol(Protocol):
    def __call__(
            self, elements: set[T], closure_func: Callable[[Iterable[T]], set[T]],
            /, antimonotone_constraint_func: Callable[[Iterable[T]], bool] = None,
            **kwargs
    ) -> Iterator[set[T]]:
        ...

CLOSURE_ITERATOR_REGISTRY: dict[str, ClosureIteratorProtocol] = dict()

def register_closure_iterator(key: str):
    def decorator(func):
        #assert key not in CLOSURE_ITERATOR_REGISTRY
        CLOSURE_ITERATOR_REGISTRY[key] = func
        return func

    return decorator


def saturate_bruteforce(
        premise: fbarray, impls: List[Tuple[fbarray, int]], intents: List[fbarray]
) -> fbarray:
    """Extend `premise` with implications from `impl` and intents `intents` in the slow bruteforce manner

    Parameters
    ----------
    premise: frozenbitarray
        bitarray to saturate with implications (`impls`) and intents
    impls:
        List of implications to saturate with. Each implication is a pair of a bitarray and an intent index.
        Intent serves as the conclusion of each implication.
    intents: List[frozenbitarray]
        List of intents

    Returns
    -------
    saturated_premise: frozenbitarray
        `Premise` saturated with implications and intents


    Examples
    --------
    intents = [ bitarray('0000'), bitarray('0110'), bitarray('1111') ]
    impls = [ (bitarray('0100'), 1),  (bitarray('0001'), 2) ]

    Then premise '0101' contains the left part of the first implication, so it should be extended by intent #1: '0111'.
    New premise '0111' contains the left part of the second implication, so it should be extended by intent #2: '1111'.

    saturate( bitarray('0101'), impls, intents ) --> bitarray('0101') | intents[1] | intents[2] = bitarray('1111')
    """
    new_closure, old_closure = bitarray(premise), None
    new_unused_impl, old_unused_impl = list(impls), None

    while old_closure != new_closure:
        old_closure, old_unused_impl = bitarray(new_closure), new_unused_impl
        new_unused_impl = []

        for old_prem, old_closure_i in old_unused_impl:
            if old_prem & new_closure == old_prem:
                new_closure |= intents[old_closure_i]
            else:
                new_unused_impl.append((old_prem, old_closure_i))
    return fbarray(new_closure)


def saturate(
        premise: fbarray, impls: List[Tuple[fbarray, int]], intents: List[fbarray],
        flg_increasing_intents: bool = False
) -> fbarray:
    """Extend `premise` with implications from `impl` and intents `intents`

    Parameters
    ----------
    premise: frozenbitarray
        bitarray to saturate with implications (`impls`) and intents
    impls:
        List of implications to saturate with. Each implication is a pair of a bitarray and an intent index.
        Intent serves as the conclusion of each implication.
    intents: List[frozenbitarray]
        List of intents
    flg_increasing_intents: bool
        Flag whether intents are known to be placed in increasing order
        (i.e. first intent is the minimal top intent, the last intent is the maximal bottom one)

    Returns
    -------
    saturated_premise: frozenbitarray
        `Premise` saturated with implications and intents


    Examples
    --------
    intents = [ bitarray('0000'), bitarray('0110'), bitarray('1111') ]
    impls = [ (bitarray('0100'), 1),  (bitarray('0001'), 2) ]

    Then premise '0101' contains the left part of the first implication, so it should be extended by intent #1: '0111'.
    New premise '0111' contains the left part of the second implication, so it should be extended by intent #2: '1111'.

    saturate( bitarray('0101'), impls, intents ) --> bitarray('0101') | intents[1] | intents[2] = bitarray('1111')
    """
    if not flg_increasing_intents:
        assert check_topologically_sorted(intents), "For the function to work properly, " \
                                                   "`intents` should be ordered from the smallest to the biggest one"

    impls = sorted(impls, key=lambda impl: impl[1])
    new_closure = bitarray(premise)

    for premise, intent_i in impls:
        if subset(intents[intent_i], new_closure):
            continue

        if subset(premise, new_closure):
            new_closure |= intents[intent_i]
    return fbarray(new_closure)


def subset_saturate(premise: bitarray, implications: list[tuple[bitarray, int]], intents: list[bitarray]) -> bitarray:
    """Extend `premise` with attributes implied by its sub-premises

    Parameters
    ----------
    premise: frozenbitarray
        bitarray to saturate with `implications` and `intents`
    implications:
        List of implications to saturate with. Each implication is a pair of a bitarray and an intent index.
        Intent serves as the conclusion of each implication.
    intents: list[frozenbitarray]
        List of intents

    Returns
    -------
    saturated_premise: frozenbitarray
        `Premise` saturated with implications and intents


    Examples
    --------
    >>> intents = [ bitarray('0000'), bitarray('0101'), bitarray('1111') ]
    >>> implications = [ (bitarray('0100'), 1),  (bitarray('0001'), 2) ]
    >>> subset_saturate(bitarray('0110'), implications, intents )
    bitarray('0111')

    Premise '0110' is a superset of one implication: '0100' -> '0101' (i.e. intents[1]).
    So the subset-saturated premise would be '0110' | '0101' == '0111'.

    The new subset-saturated premise also implied intent[2] == '1111'.  But we do not apply this intent,
    since the condition for this intent '0001' is not a subset of the original premise '0110'.
    If you  want the second implication to be applied, use `saturate` function.
    """
    implied_intents = (intents[sub_int_i] for sub_prem, sub_int_i in implications
                       if sub_prem & premise == sub_prem and sub_prem != premise)
    return reduce(bitarray.__or__, implied_intents, premise)


def saturate_vertical_ba(premise: bitarray, vertical_premises: list[bitarray], conclusions: list[bitarray], single_pass: bool = False) -> bitarray:
    """Extend `premise` with attributes in implications defined by `vertical_premises` and `conclusions`"""
    closure = bitarray(premise)
    already_covered_premises = vertical_premises[0] & ~vertical_premises[0]
    while True:
        covered_premises = select_subsets_vertical_ba(closure, vertical_premises)
        conclusions_to_add = covered_premises & ~already_covered_premises
        if not conclusions_to_add.any():
            break

        for i in conclusions_to_add.search(True):
            closure |= conclusions[i]
        already_covered_premises = covered_premises

        if single_pass:
            break

    return closure

def saturate_binary_ba(premise: bitarray, conclusions: list[bitarray], single_pass: bool = False) -> bitarray:
    closure = premise.copy()
    newly_covered_attributes = premise.copy()
    while newly_covered_attributes.any():
        new_closure = closure.copy()
        for i in newly_covered_attributes.search(True):
            new_closure |= conclusions[i]
        newly_covered_attributes = new_closure & ~closure
        closure = new_closure

        if single_pass:
            break
    return closure


def verify_proper_premise_via_keys(
        key: fbarray, intent_idx: int, intents: List[fbarray], other_keys: Dict[fbarray, int],
        all_frequent_keys_provided: bool = True
) -> bool:
    """Test if `key` is a proper premise given dict of keys of smaller size

    Parameters
    ----------
    key: frozenbitarray
        A key (bitarray) to test
    intent_idx: int
        Index of the intent which is closure of `key`
    intents: List[frozenbitarray]
        List of bitarrays representing intents (i.e. closed subset of attributes)
    other_keys: Dict[frozenbitarray, int]
        Dictionary containing all keys of smaller sizes and intents, corresponding to them.
        Passing dictionary of keys of size = size(key) - 1 is enough for algorithm to work.
    all_frequent_keys_provided: bool
        a flag, whether `keys_to_intents` dictionary contains all the keys of all intents.
        If some keys/intents are missing, set the flag to False:
        it will slow down the computations, but will keep them correct.

    Returns
    -------
    flg: bool
        A flag, whether `key` is a proper premise

    Size of key -- size(key) -- is the number of True values in it (i.e. key.count() if key is a bitarray).
    """
    intent = intents[intent_idx]
    if key == intent:
        return False

    if key.count() == 0:
        return True

    if all_frequent_keys_provided:
        subkeys = []
        for m in key.search(True):
            subkey = bitarray(key)
            subkey[m] = False
            subkeys.append(fbarray(subkey))
    else:
        subkeys = (other for other in other_keys if subset(other, key) and other != key)

    pseudo_closed_key = bitarray(key)
    for subkey in subkeys:
        pseudo_closed_key |= intents[other_keys[subkey]]
        if pseudo_closed_key == intent:
            return False
    return True


def iter_proper_premises_via_keys(
        intents: List[fbarray], keys_to_intents: Dict[fbarray, int],
        all_frequent_keys_provided: bool = True
) -> Iterator[Tuple[fbarray, int]]:
    """Obtain the set of proper premises given intents, intents parents relation, and keys

    Parameters
    ----------
    intents: List[frozenbitarray]
        list of closed descriptions (in the form of bitarrays)
    keys_to_intents: Dict[frozenbitarray, int]
        the dictionary of keys in the context and the indices of the corresponding intents
    all_frequent_keys_provided: bool
        a flag, whether `keys_to_intents` dictionary contains all the keys of all intents.
        If some keys/intents are missing, set the flag to False:
        it will slow down the computations, but will keep them correct.

    Returns
    -------
    proper_premises: Iterator[Tuple[frozenbitarray, int]]
        Iterator with found proper premises

    """
    return (
        (key, intent_idx) for key, intent_idx in keys_to_intents.items()
        if verify_proper_premise_via_keys(key, intent_idx, intents, keys_to_intents, all_frequent_keys_provided)
    )


def list_pseudo_intents_via_keys(
        keys_intent_map: Iterable[Tuple[fbarray, int]], intents: List[fbarray],
        use_tqdm: bool = False, n_keys: int = None
) -> List[Tuple[fbarray, int]]:
    """List pseudo-intents (and indices of their intents) based on keys (and indices of their intents)

    Parameters
    ----------
    keys_intent_map: Iterable[Tuple[frozenbitarray, int]]
        The list (or generator) of keys and intents indices, corresponding to them
    intents: List[frozenbitarray]
        The list of intents (i.e. closed subsets of attributes)
    use_tqdm: bool
        A flag, whether to visualize the algorithm progress with tqdm progressbar
    n_keys: int
        Total number of keys (for better tqdm progressbar visualisation)

    Returns
    -------
    pseudo_intents_map: List[Tuple[frozenbitarray, int]]
        List of pseudo-intents and the indices of corresponding intents

    """
    assert check_topologically_sorted(intents), 'The `intents` list should be topologically sorted by ascending order'

    def add_pintent(
            new_key: fbarray, new_pintent: fbarray, new_intent_i: int,
            pintents_list: List[Tuple[fbarray, fbarray, int]]
    ) -> List[Tuple[fbarray, fbarray, int]]:
        if not pintents_list or pintents_list[-1][1].count() < new_pintent.count():
            pintents_list.append((new_key, new_pintent, new_intent_i))
            return pintents_list

        for new_idx in range(len(pintents_list)-1, -1, -1):
            if pintents_list[new_idx][1] == new_pintent:
                return pintents_list
            if pintents_list[new_idx-1][1].count() < new_pintent.count():
                break
        pintents_list.insert(new_idx, (new_key, new_pintent, new_intent_i))

        for idx in range(new_idx, len(pintents_list)):
            if len(pintents_list) <= idx:
                break

            new_pintents = []
            for (pi_key, pintent, pi_intent_idx) in pintents_list[idx:]:
                resaturated = saturate(pi_key, [pi_data[1:] for pi_data in pintents_list[:idx]], intents)
                if resaturated != intents[pi_intent_idx]:
                    new_pintents.append((pi_key, resaturated, pi_intent_idx))
            pintents_list[idx:] = sorted(new_pintents, key=lambda pi_data: pi_data[1].count())

        return pintents_list

    pseudo_intents: List[Tuple[fbarray, fbarray, int]] = []
    for key, intent_i in tqdm(keys_intent_map, total=n_keys, disable=not use_tqdm, desc="Iterate p.intent candidates"):
        key_saturated = saturate(key, [pi_data[1:] for pi_data in pseudo_intents], intents)
        if key_saturated == intents[intent_i]:
            continue

        pseudo_intents = add_pintent(key, key_saturated, intent_i, pseudo_intents)

    return [tuple(pi_data[1:]) for pi_data in pseudo_intents]

T = TypeVar('T', bound=Hashable)

@register_closure_iterator('CbO')
def close_by_one_for_closures(
        elements: set[T],
        closure_func: Callable[[Iterable[T]], set[T]],
        antimonotone_constraint_func: Callable[[Iterable[T]], bool] = None
) -> Iterator[set[T]]:
    if antimonotone_constraint_func is None:
        antimonotone_constraint_func = lambda _: True

    elements = list(elements)
    elements_indices = {element: idx for idx, element in enumerate(elements)}

    stack: list[list[T]] = [list()]
    while stack:
        premise = stack.pop()
        last_added_idx = elements_indices[premise[-1]] if premise else -1
        closure = closure_func(premise)

        new_elements = closure - set(premise)
        not_canonic = any(elements_indices[element] < last_added_idx for element in new_elements)
        if not_canonic:
            continue

        if not antimonotone_constraint_func(closure):
            continue

        yield closure
        closure_list = list(closure)
        next_premises = (closure_list + [element] for element in elements[last_added_idx+1:] if element not in closure)
        stack.extend(next_premises)


@register_closure_iterator('CbO-FW')
def close_by_one_forwardtracking_for_closures(
        elements: set[T], closure_func: Callable[[Iterable[T]], set[T]],
        antimonotone_constraint_func: Callable[[Iterable[T]], bool] = None,
        controlled_iteration: bool = False
) -> Generator[set[T], Optional[bool], None]:  #Iterator[set[T]]:
    if antimonotone_constraint_func is None:
        antimonotone_constraint_func = lambda _: True

    elementary_closures = {element: closure_func([element])-{element} for element in elements}
    elements = sorted(elements, key=lambda element: len(elementary_closures[element]))
    elements_indices = {element: idx for idx, element in enumerate(elements)}

    n_elements = len(elements)
    subelements = [bazeros(n_elements) for _ in range(n_elements)]
    superelements = [bazeros(n_elements) for _ in range(n_elements)]
    for element, closure in elementary_closures.items():
        idx = elements_indices[element]
        for subelement in closure:
            subelement_idx = elements_indices[subelement]
            subelements[idx][subelement_idx] = True
            superelements[subelement_idx][idx] = True

    if controlled_iteration:
        yield None  # start the iterator

    stack: list[tuple[list[int], bitarray]] = [([], bazeros(len(elements)))]
    while stack:
        premise_idxs, banned_ba = stack.pop()
        closure = closure_func([elements[i] for i in premise_idxs])
        closure_ba = bazeros(n_elements)
        for element in closure:
            closure_ba[elements_indices[element]] = True

        if any_and(banned_ba, closure_ba):
            continue

        if not antimonotone_constraint_func(closure):
            continue

        go_more_precise = yield closure
        if go_more_precise == False:
            continue

        next_elements_candidates = ~closure_ba & ~banned_ba
        next_idx = -1
        next_elements_idxs = []
        while (next_idx := next_elements_candidates.find(True, next_idx+1)) != -1:
            next_elements_idxs.append(next_idx)
            next_elements_candidates &= ~superelements[next_idx]

        closure_idxs = list(closure_ba.search(True))
        for next_element_idx in next_elements_idxs:
            stack.append((closure_idxs + [next_element_idx], banned_ba.copy()))
            banned_ba[next_element_idx] = True


@register_closure_iterator('Naive')
def naive_closure_iterator(elements: set[T], closure_func: Callable[[T], bool]) -> Iterator[set[T]]:
    return (subset_ for subset_ in map(set, powerset(elements)) if closure_func(subset_) == subset_)


def iter_proper_premises_for_closure(
        attributes: set[T], closure_func: Callable[[Iterable[T]], Iterable[T]],
        antimonotone_constraint_func: Callable[[Iterable[T]], bool] = None,
) -> Iterator[tuple[frozenset[T], set[T]]]:
    ground_set = sorted(attributes, key=lambda m: len(set(closure_func({m}))))

    keys_closures: dict = {frozenset(): set(closure_func(set()))}
    if keys_closures[frozenset()] != set():
        yield frozenset(), keys_closures[frozenset()]

    stack = [(i,) for i in reversed(range(len(ground_set)))]  # [(m,) for m in ground_set][::-1]
    while stack:
        key_cand_idxs = stack.pop()
        key_cand = frozenset({ground_set[i] for i in key_cand_idxs})
        closure = frozenset(closure_func(key_cand))
        if any(key_cand - {m} not in keys_closures or keys_closures[key_cand - {m}] == closure for m in key_cand):
            continue

        keys_closures[key_cand] = closure
        saturated_premise = set(key_cand)
        for m in key_cand:
            saturated_premise |= keys_closures[key_cand-{m}]

        is_constrained = antimonotone_constraint_func is not None and not antimonotone_constraint_func(key_cand)
        if saturated_premise != closure:
            yield key_cand, closure if not is_constrained else attributes

        if is_constrained or len(closure) == len(ground_set): continue
        minidx = key_cand_idxs[-1]  # min(map(ground_set.index, key_cand))
        to_add = list((i for i in reversed(range(minidx)) if ground_set[i] not in closure))
        stack.extend((key_cand_idxs + (i,) for i in to_add))


def iter_shortgens_for_closure(attributes: set[T], closure_func: Callable[[Iterable[T]], Iterable[T]]) -> Iterator[frozenset[T]]:
    attr_closures = {attr: set(closure_func([attr])) for attr in attributes}

    attributes = sorted(attributes, key=lambda attr: len(attr_closures[attr]), reverse=True)
    shortgens_size_per_closure : dict[frozenset[T], int] = {frozenset(): 0}
    yield frozenset()
    queue: deque[tuple[int, ...]] = deque([(i,) for i in range(len(attributes))])
    while queue:
        descr_idxs = queue.popleft()
        descr = {attributes[i] for i in descr_idxs}
        descr_closure = frozenset(closure_func(descr))

        if descr_closure in shortgens_size_per_closure and shortgens_size_per_closure[descr_closure] < len(descr):
            continue

        if descr_closure not in shortgens_size_per_closure:
            shortgens_size_per_closure[descr_closure] = len(descr)

        yield frozenset(descr)

        queue.extend([descr_idxs + (i,) for i in range(max(descr_idxs) + 1, len(attributes))])
