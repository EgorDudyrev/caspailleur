from collections.abc import Hashable, Callable, Iterator
from typing import TypeVar, Generic
from tqdm.auto import tqdm

from caspailleur.classes.poset import Poset
from caspailleur.algorithms.base_functions import powerset


T = TypeVar('T', bound=Hashable)


class ClosureSystem(Generic[T]):
    def __init__(self, ground_set: set[T], closure_func: Callable[[set[T]], set[T]]):
        self._ground_set = ground_set
        self._closure_func = closure_func

    @property
    def ground_set(self) -> set[T]:
        return self._ground_set

    @property
    def closure_func(self) -> Callable[[set[T]], set[T]]:
        return self._closure_func

    def closure(self, subset: set[T]) -> set[T]:
        return self._closure_func(subset)

    def binclosure(self, subset: set[T]) -> set[T]:
        binclosure = set()
        for element in subset:
            binclosure |= self.closure(element)
        return binclosure

    def __contains__(self, item: set[T]) -> bool:
        return self.closure(item) == item

    def __eq__(self, other: 'ClosureSystem[T]') -> bool:
        if self.ground_set != other.ground_set:
            return False

        return self.ground_set == other.ground_set and self.closure_lattice() == other.closure_lattice()

    ################################################
    # Access all closed sets of the closure system #
    ################################################
    def closure_iterator(self, use_tqdm: bool = True) -> Iterator[set[T]]:
        found_closures = set()
        for subset in tqdm(powerset(self.ground_set), disable=not use_tqdm, desc='Compute closures (bruteforce)',):
            closure = self.closure(subset)
            if frozenset(closure) in found_closures:
                continue
            found_closures.add(frozenset(closure))
            yield closure

    def closure_set(self, use_tqdm=True) -> set[frozenset[T]]:
        return set(map(frozenset, self.closure_iterator(use_tqdm=use_tqdm)))

    def closure_lattice(self, use_tqdm=True) -> Poset[frozenset[T]]:
        return Poset.from_subsets(self.closure_set(use_tqdm=use_tqdm), use_tqdm=use_tqdm)


    ###################################
    # All sorts of minimal generators #
    ###################################
    def minimal_generators(self, closed_set: set[T]) -> Iterator[set[T]]:
        generators = (subset for subset in powerset(closed_set) if self.closure(subset) == closed_set)
        found_mingens = []
        for gen in generators:
            if any(found_mingen <= gen for found_mingen in found_mingens):
                continue
            found_mingens.append(gen)
            yield gen

    def shortest_generators(self, closed_set: set[T]) -> Iterator[set[T]]:
        mingens = list(self.minimal_generators(closed_set))
        minsize = min(map(len, mingens))
        return (mingen for mingen in mingens if len(mingen) == minsize)

    def concise_generators(self, closed_set: set[T]) -> Iterator[set[T]]:
        shortgens = list(self.shortest_generators(closed_set))
        binclosures = {frozenset(gen): self.binclosure(gen) for gen in shortgens}
        max_binclosure_size = max(map(len, binclosures.values()))
        return (set(gen) for gen, binclosure in binclosures.items() if len(binclosure) == max_binclosure_size)


