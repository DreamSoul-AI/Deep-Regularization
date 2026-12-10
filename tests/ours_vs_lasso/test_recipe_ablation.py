from itertools import product

from experiments.ours_vs_lasso.recipe_ablation import (
    CELLS, SCHEDULES, LegacyRecipe, recipe, summarize,
)


def test_missing_cells_and_factor_settings():
    assert recipe('111') == LegacyRecipe()
    assert len({recipe(c) for c in CELLS}) == 8
    for cell in CELLS:
        setting = recipe(cell)
        assert (setting.activation == 'mish') == (cell[0] == '1')
        assert (setting.dropout > 0) == (setting.feature_dropout > 0) == (cell[1] == '1')
        assert (setting.weight_decay > 0) == (cell[2] == '1')
    assert set(CELLS[1:-1]) == {'001', '010', '100', '011', '101', '110'}


def test_conditional_and_average_effects_for_a_known_interaction():
    # Synthetic indicator where dropout works only when decay is also on.
    rows = [dict(cell=c, arm=a, fold=f, metrics=dict(recall=int(c.endswith('11'))))
            for c, a, f in product(CELLS, SCHEDULES, range(6))]
    for arm in summarize(rows).values():
        assert arm['effects']['mish']['mean'] == 0
        assert arm['effects']['dropout']['mean'] == arm['effects']['weight_decay']['mean'] == .5
        contrasts = arm['effects']['dropout']['paired_differences']
        assert contrasts['000->010'] == 0 and contrasts['101->111'] == 1
