import io

import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_index(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "/about" in resp.get_data(as_text=True)


def test_about(client):
    resp = client.get("/about")
    assert resp.status_code == 200
    assert "Событийность" in resp.get_data(as_text=True)


def test_analyze_text(client):
    resp = client.post("/api/analyze", data={"text": "Кошка спит."})
    assert resp.status_code == 200
    data = resp.get_json()
    assert [t["pos"] for t in data["tokens"]] == ["NOUN", "VERB", "PUNCT"]
    assert data["stats"]["sentences"] == 1


def test_analyze_json(client):
    resp = client.post("/api/analyze", json={"text": "Кошка спит."})
    assert resp.status_code == 200


def test_analyze_file_utf8_and_cp1251(client):
    for enc in ("utf-8", "cp1251"):
        data = {"file": (io.BytesIO("Кошка спит.".encode(enc)), "in.txt")}
        resp = client.post("/api/analyze", data=data, content_type="multipart/form-data")
        assert resp.status_code == 200, enc
        assert resp.get_json()["tokens"][0]["text"] == "Кошка"


def test_empty_text_rejected(client):
    resp = client.post("/api/analyze", data={"text": "   "})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_json_is_compact_utf8(client):
    raw = client.post("/api/analyze", json={"text": "Кошка спит."}).get_data()
    assert "Кошка".encode() in raw       # not \u-escaped
    assert b"\n" not in raw.rstrip(b"\n")  # not pretty-printed (Flask adds one trailing newline)


def test_resolve_pronouns_flag(client):
    text = "Старый профессор шёл по улице. Он был усталым."
    on = client.post("/api/analyze", data={"text": text}).get_json()
    off = client.post("/api/analyze", data={"text": text, "resolve_pronouns": "0"}).get_json()
    assert {e["key"] for e in on["entities"]} == {"профессор"}
    assert "он" in {e["key"] for e in off["entities"]}
    off_json = client.post("/api/analyze", json={"text": text, "resolve_pronouns": False}).get_json()
    assert "он" in {e["key"] for e in off_json["entities"]}


def test_form_option(client):
    verse = "Ночь, улица, фонарь, аптека,\nБессмысленный и тусклый свет.\nЖиви ещё хоть четверть века —\nВсё будет так."
    auto = client.post("/api/analyze", data={"text": verse}).get_json()
    assert auto["form"] == "verse" and [l["id"] for l in auto["lines"]] == [1, 2, 3, 4]
    assert auto["tokens"][0]["line_id"] == 1 and auto["stats"]["lines"] == 4
    prose = client.post("/api/analyze", json={"text": verse, "form": "prose"}).get_json()
    assert prose["form"] == "prose" and prose["lines"] == [] and prose["tokens"][0]["line_id"] is None
    assert client.post("/api/analyze", data={"text": verse, "form": "poem"}).status_code == 400
