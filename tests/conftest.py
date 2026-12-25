import pytest

from app import app


@pytest.fixture(autouse=True)
def history_db(tmp_path):
    """Tests never touch the user's saved analyses."""
    app.config["HISTORY_DB"] = tmp_path / "history.db"
    return app.config["HISTORY_DB"]
