from collections.abc import Hashable
from typing import NamedTuple, TypeVar, Literal

from matplotlib import pyplot as plt

from caspailleur.classes.poset import Poset
from caspailleur.classes.formal_context import FormalContext
from caspailleur.registries import CLOSURE_ITERATOR_REGISTRY, LINE_LAYOUT_REGISTRY

from tqdm.notebook import tqdm

TObject = TypeVar('TObject', bound=Hashable)
TAttribute = TypeVar('TAttribute', bound=Hashable)
Concept = NamedTuple('FormalConcept', [('extent', frozenset[TObject]), ('intent', frozenset[TAttribute])])


class ConceptLattice(Poset):
    ##########################################################
    # Connections to Formal Context and Implicational System #
    ##########################################################
    def context(self, use_tqdm: bool = False) -> FormalContext:
        objects = set(self.max().extent)
        attributes = set(self.min().intent)

        incidence = set()
        # TODO: Optimise the context construction
        for concept in tqdm(self, total=len(self), disable=not use_tqdm, unit_scale=True, desc='Iterate concepts'):
            for object_ in concept.extent:
                for attribute in concept.intent:
                    incidence.add((object_, attribute))
        return FormalContext(objects, attributes, incidence)

    ###################
    # Other functions #
    ###################
    @classmethod
    def from_context(cls, context: FormalContext, algorithm: tuple(CLOSURE_ITERATOR_REGISTRY) = 'CbO-FW', use_tqdm: bool = False):
        algo_func = CLOSURE_ITERATOR_REGISTRY[algorithm]
        attr_closure = lambda description: context.intent(context.extent(description))
        concepts = {Concept(frozenset(context.extent(intent)), frozenset(intent))
                    for intent in tqdm(algo_func(context.attributes, attr_closure), desc='Mine concepts', disable=not use_tqdm)}
        order = {(c1, c2) for c1 in concepts for c2 in concepts if c1[0] <= c2[0] }
        return cls(concepts, order)

    @property
    def intents(self) -> Poset:
        return self.__class__({c.intent for c in self}, {(c_big.intent, c_small.intent) for (c_small, c_big) in self.leq_order} )

    @property
    def extents(self) -> Poset:
        return self.__class__({c.extent for c in self}, {(c_small.extent, c_big.extent) for (c_small, c_big) in self.leq_order} )

    def reduced_extent(self, concept: Concept) -> set[TObject]:
        red_extent = concept.extent
        for predecessor in self.direct_predecessors(concept):
            red_extent = red_extent - predecessor.extent
        return red_extent

    def reduced_intent(self, concept: Concept) -> set[TAttribute]:
        red_intent = concept.intent
        for successor in self.direct_successors(concept):
            red_intent = red_intent - successor.intent
        return red_intent

    def reduced_label(self, concept: Concept) -> str:
        return '\n'.join(map(str, self.reduced_intent(concept)))+'\n\n'+'\n'.join(map(str, self.reduced_extent(concept)))

    def draw(self, layout_type: Literal[tuple(LINE_LAYOUT_REGISTRY)] = 'odis-sugiyama', ax: plt.Axes = None, **draw_kwargs) -> None:
        if 'labels' not in draw_kwargs:
            draw_kwargs['labels'] = {concept: self.reduced_label(concept) for concept in self}
        super().draw(ax=ax, layout_type=layout_type, **draw_kwargs)
