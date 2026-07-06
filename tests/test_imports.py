def test_imports():
    from fleet_app.core.assumptions import Assumptions
    from fleet_app.core.model import run_model
    assert Assumptions().start_year == 2026
