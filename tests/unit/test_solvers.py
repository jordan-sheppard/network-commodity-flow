import pytest


@pytest.mark.skip(reason="TODO(you): implement ExtensiveForm")
def test_extensive_form_matches_hand_computed_optimum() -> None:
    # TODO(you): 3-node line a->b->c, one commodity a->c, 2 equiprobable demands, small budget;
    #   work out the optimal build and objective by hand and assert both.
    ...


@pytest.mark.skip(reason="TODO(you): implement Benders")
def test_benders_matches_extensive_form() -> None:
    # TODO(you): same toy instance plus a random grid_instance with a fixed seed;
    #   assert objectives agree to 1e-6 and builds produce the same objective.
    ...


@pytest.mark.skip(reason="TODO(you): implement evaluate_out_of_sample")
def test_out_of_sample_equals_in_sample_on_same_scenarios() -> None:
    # TODO(you): evaluating the solver's build on its own scenarios reproduces its objective.
    ...
