from pathlib import Path


def test_fixtures_directory_exists():
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    assert fixtures.exists()
