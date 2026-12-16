import pytest

from caspailleur.classes.formal_context import FormalContext


@pytest.fixture
def planets_dict():
    return {
        'Merkur':  ['Small', 'Near', 'No moon'],
        'Venus': ['Small', 'Near', 'No moon'],
        'Earth': ['Small', 'Near', 'Moon'],
        'Mars': ['Small', 'Near', 'Moon'],
        'Jupiter': ['Large', 'Distant', 'Moon'],
        'Saturn': ['Large', 'Distant', 'Moon'],
        'Uranus': ['Medium', 'Distant', 'Moon'],
        'Neptune': ['Medium', 'Distant', 'Moon'],
        'Pluto': ['Small', 'Distant', 'Moon'],
    }


def test_init():
    ctx = FormalContext()
    assert ctx.objects == set()
    assert ctx.attributes == set()
    assert ctx.incidence == set()

    ctx = FormalContext(('g1', 'g2'), ['m1', 'm2'], [('g1', 'm1'), ['g2', 'm2']])
    assert ctx.objects == {'g1', 'g2'}
    assert ctx.attributes == {'m1', 'm2'}
    assert ctx.incidence == {('g1', 'm1'), ('g2', 'm2')}

    with pytest.raises(AssertionError):
        ctx = FormalContext(set(), {'m1'}, [('g1', 'm1')])
    with pytest.raises(AssertionError):
        ctx = FormalContext({'g1'}, set(), [('g1', 'm1')])


def test_from_dict(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    assert ctx.objects == {'Merkur', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune', 'Pluto'}
    assert ctx.attributes == {'Small', 'Medium', 'Large', 'Near', 'Distant', 'Moon', 'No moon'}
    assert ctx.incidence == {
        ('Merkur', 'Small'), ('Merkur','Near'), ('Merkur','No moon'),
        ('Venus', 'Small'), ('Venus', 'Near'), ('Venus', 'No moon'),
        ('Earth', 'Small'), ('Earth', 'Near'), ('Earth', 'Moon'),
        ('Mars', 'Small'), ('Mars', 'Near'), ('Mars', 'Moon'),
        ('Jupiter', 'Large'), ('Jupiter', 'Distant'), ('Jupiter', 'Moon'),
        ('Saturn', 'Large'), ('Saturn', 'Distant'), ('Saturn', 'Moon'),
        ('Uranus', 'Medium'), ('Uranus', 'Distant'), ('Uranus', 'Moon'),
        ('Neptune', 'Medium'), ('Neptune', 'Distant'), ('Neptune', 'Moon'),
        ('Pluto', 'Small'), ('Pluto', 'Distant'), ('Pluto', 'Moon'),
    }


def test_extent(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    assert ctx.extent() == {'Merkur', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune', 'Pluto'}
    assert ctx.extent(['Small']) == {'Merkur', 'Venus', 'Earth', 'Mars', 'Pluto'}
    assert ctx.extent(('Medium',)) == {'Uranus', 'Uranus', 'Neptune'}
    assert ctx.extent({'Small', 'Moon'}) == {'Earth', 'Mars', 'Pluto'}


def test_intent(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    assert ctx.intent() == {'Small', 'Medium', 'Large', 'Near', 'Distant', 'Moon', 'No moon'}
    assert ctx.intent(['Merkur']) == {'Small', 'Near', 'No moon'}
    assert ctx.intent(('Jupiter',)) == {'Large', 'Distant', 'Moon'}
    assert ctx.intent({'Merkur', "Pluto"}) == {'Small'}


def test_attribute_closure(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    assert ctx.attribute_closure() == set()
    assert ctx.attribute_closure(['Near']) == {'Near', 'Small'}
    assert ctx.attribute_closure(('Distant', 'Near')) == {'Small', 'Medium', 'Large', 'Near', 'Distant', 'Moon', 'No moon'}


def test_objects_closure(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    assert ctx.object_closure() == set()
    assert ctx.object_closure(['Merkur']) == {'Merkur', 'Venus'}
    assert ctx.object_closure(('Merkur', 'Earth')) == {'Merkur', 'Venus', 'Earth', 'Mars'}


def test_project(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    projected_context = FormalContext.from_named_itemsets({
        'Merkur':  ['Small'], 'Venus': ['Small', ], 'Earth': ['Small',], 'Mars': ['Small',], 'Pluto': ['Small'],
        'Jupiter': ['Large',], 'Saturn': ['Large',],
        'Uranus': ['Medium',], 'Neptune': ['Medium'],
    })
    assert ctx.project(['Small', 'Medium', 'Large']) == projected_context

def test_projection_chain(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    assert len(list(ctx.projection_chain())) == 7  # == len(planets_dict.values())

    proj1 = FormalContext.from_named_itemsets({
        'Merkur': ['Small'], 'Venus': ['Small', ], 'Earth': ['Small', ], 'Mars': ['Small', ], 'Pluto': ['Small'],
        'Jupiter': [], 'Saturn': [],
        'Uranus': [], 'Neptune': [],
    })
    proj2 = FormalContext.from_named_itemsets({
        'Merkur': ['Small'], 'Venus': ['Small', ], 'Earth': ['Small', ], 'Mars': ['Small', ], 'Pluto': ['Small'],
        'Jupiter': [], 'Saturn': [],
        'Uranus': ['Medium', ], 'Neptune': ['Medium'],
    })
    proj3 = FormalContext.from_named_itemsets({
        'Merkur': ['Small'], 'Venus': ['Small', ], 'Earth': ['Small', ], 'Mars': ['Small', ], 'Pluto': ['Small'],
        'Jupiter': ['Large', ], 'Saturn': ['Large', ],
        'Uranus': ['Medium', ], 'Neptune': ['Medium'],
    })
    assert list(ctx.projection_chain(['Small', "Medium", "Large"])) == [proj1, proj2, proj3]


def test_from_fca_repo(planets_dict):
    ctx = FormalContext.from_named_itemsets(planets_dict)
    ctx_repo = FormalContext.from_fca_repo('planets_en')
    assert ctx == ctx_repo
