import io

import pytest

import history
from app import app

TEXT = "Старый профессор шёл по улице. Он был усталым."


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def saved(client, **query):
    return client.get("/api/analyses", query_string=query).get_json()


def test_analysis_is_saved_and_reopens_identically(client):
    fresh = client.post("/api/analyze", data={"text": TEXT}).get_json()
    meta = fresh["analysis"]
    assert meta["title"] == TEXT and meta["form"] == "prose" and not meta["outdated"]
    assert saved(client) == {"total": 1, "analyses": [meta]}
    assert client.get(f"/api/analyses/{meta['id']}").get_json() == fresh


def test_repeating_refreshes_and_other_options_add(client):
    first = client.post("/api/analyze", data={"text": TEXT}).get_json()["analysis"]
    client.patch(f"/api/analyses/{first['id']}", json={"title": "Мой текст"})
    again = client.post("/api/analyze", data={"text": TEXT}).get_json()["analysis"]
    assert (again["id"], again["title"]) == (first["id"], "Мой текст")
    client.post("/api/analyze", data={"text": TEXT, "resolve_pronouns": "0"})
    client.post("/api/analyze", data={"text": TEXT, "form": "verse"})
    assert saved(client)["total"] == 3


def test_upload_is_titled_by_file_name(client):
    data = {"file": (io.BytesIO(TEXT.encode()), "Мой рассказ.txt")}
    resp = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert resp.get_json()["analysis"]["title"] == "Мой рассказ"


def test_search_ignores_case_and_yo(client):
    client.post("/api/analyze", data={"text": "Зелёная вода спала."})
    client.post("/api/analyze", data={"text": "Кошка спит. 100%"})
    assert [a["title"] for a in saved(client, q="ЗЕЛЕНАЯ")["analyses"]] == ["Зелёная вода спала."]
    assert saved(client, q="%")["total"] == 1 and saved(client, q="собака")["total"] == 0


def test_paging(client):
    for i in range(3):
        client.post("/api/analyze", data={"text": f"Кошка спит {i}."})
    page = saved(client, limit=2, offset=2)
    assert page["total"] == 3 and [a["title"] for a in page["analyses"]] == ["Кошка спит 0."]
    assert client.get("/api/analyses?limit=x&offset=-5").status_code == 200


def test_rename_and_delete(client):
    id_ = client.post("/api/analyze", data={"text": TEXT}).get_json()["analysis"]["id"]
    assert client.patch(f"/api/analyses/{id_}", json={"title": "  Новое\nимя "}).get_json()["title"] == "Новое имя"
    for bad in ({"title": "  "}, {"title": 5}, {}, []):
        assert client.patch(f"/api/analyses/{id_}", json=bad).status_code == 400
    assert client.delete(f"/api/analyses/{id_}").status_code == 200
    for resp in (client.get(f"/api/analyses/{id_}"), client.delete(f"/api/analyses/{id_}"),
                 client.patch(f"/api/analyses/{id_}", json={"title": "x"})):
        assert resp.status_code == 404 and "error" in resp.get_json()


def test_older_analyser_is_flagged_until_repeated(client, monkeypatch):
    monkeypatch.setattr(history, "ANALYZER_VERSION", "old")
    client.post("/api/analyze", data={"text": TEXT})
    monkeypatch.undo()
    assert saved(client)["analyses"][0]["outdated"]
    client.post("/api/analyze", data={"text": TEXT})
    assert not saved(client)["analyses"][0]["outdated"]


def test_analysis_survives_a_broken_store(client, tmp_path):
    app.config["HISTORY_DB"] = tmp_path   # a directory cannot be opened as a database
    resp = client.post("/api/analyze", data={"text": TEXT})
    assert resp.status_code == 200 and resp.get_json()["analysis"] is None
    assert client.get("/api/analyses").status_code == 500


def test_history_page(client):
    assert "История" in client.get("/history").get_data(as_text=True)
    assert "/history" in client.get("/").get_data(as_text=True)
