"""The assistant, against a scripted Claude API: the SDK is real, only its HTTP transport is replaced."""
import json

import anthropic
import httpx2
import pytest

import assistant
from app import app
from assistant import Analysis, ask, clean_history
from text_analysis import get_analyzer

VERSE = "Ночь тиха.\nСтарый дом стоял у реки,\nон был пуст и холоден.\nШёпот, робкое дыханье.\nИван молчал."


@pytest.fixture(scope="module")
def analysis():
    return Analysis(get_analyzer().analyze(VERSE, form="verse").to_dict(), "Ночь")


def sse(*blocks, stop="end_turn"):
    """One streamed model turn made of ("text", str) and ("tool", name, input) blocks."""
    events = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": assistant.MODEL, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}]
    for i, block in enumerate(blocks):
        if block[0] == "text":
            start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block[1]}
        else:
            start = {"type": "tool_use", "id": f"toolu_{i}", "name": block[1], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block[2])}
        events += [{"type": "content_block_start", "index": i, "content_block": start},
                   {"type": "content_block_delta", "index": i, "delta": delta},
                   {"type": "content_block_stop", "index": i}]
    events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": {"output_tokens": 5}}, {"type": "message_stop"}]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def fake_client(*responses):
    """A client answering with the given responses in turn, and the list of requests it received."""
    requests, queue = [], list(responses)

    def handler(request):
        requests.append(json.loads(request.content))
        return queue.pop(0)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return anthropic.Anthropic(api_key="test", max_retries=0, http_client=http), requests


def test_lookups_cite_the_right_lines(analysis):
    house = analysis.entity("дом")
    assert "«Старый» attributive of «дом» [[2]]" in house
    assert "«пуст» predicative of «он» (resolved pronoun) [[3]]" in house
    assert analysis.search("молчать").endswith("[[5]] Иван молчал.")     # by dictionary form
    assert "[[2]]" in analysis.search("у реки")                            # a phrase
    assert analysis.search("слон") == "Not found."
    assert "[[1]]" in analysis.predicates("nominal")
    assert "counted as predicate: nominal" in analysis.word_by_word(3)
    assert "lines 1 to 5" in analysis.read(50, 60)


def test_context_holds_a_short_text_whole_and_only_the_start_of_a_long_one(analysis, monkeypatch):
    assert "[[5]] Иван молчал." in analysis.context()
    monkeypatch.setattr(assistant, "INLINE_TEXT_CHARS", 10)
    assert "only its first 15 of 5" in analysis.context()


def test_longest_verb_free_run_stops_at_a_separator():
    result = get_analyzer().analyze("Ночь.\nТишина.\n***\nУлица.\nФонарь.", form="verse").to_dict()
    assert "longest run of verb-free lines: 2 (from [[1]] to [[2]])" in Analysis(result).summary()


def test_long_results_say_what_was_left_out():
    result = get_analyzer().analyze("Дом стоял у реки. " * 900, form="prose").to_dict()
    text = Analysis(result).read(1, 900)
    assert len(text) < assistant.MAX_RESULT_CHARS + 100
    assert text.endswith("of 900)")


def test_answer_with_a_tool_call(analysis):
    client, requests = fake_client(
        sse(("text", "Посмотрю."), ("tool", "get_entity", {"name": "дом"}), stop="tool_use"),
        sse(("text", "Дом **старый** [[2]].")))
    assert list(ask(analysis, "Какой дом?", [], client)) == [
        {"type": "text", "text": "Посмотрю."}, {"type": "tool", "name": "get_entity"},
        {"type": "text", "text": "\n\nДом **старый** [[2]]."}, {"type": "done"}]
    first, second = requests
    context, question = first["messages"][0]["content"]
    assert context["cache_control"] and "<analysis>" in context["text"]
    assert question["text"] == "Какой дом?"
    # The second request only appends to the first, or the cached part would be paid for again.
    assert second["messages"][:1] == first["messages"]
    result = second["messages"][2]["content"][0]
    assert result["type"] == "tool_result" and "[[2]]" in json.dumps(result)


def test_earlier_turns_are_sent_after_the_analysis(analysis):
    client, requests = fake_client(sse(("text", "Да.")))
    earlier = [{"role": "user", "content": "Раз?"}, {"role": "assistant", "content": "Два."}]
    list(ask(analysis, "Три?", earlier, client))
    sent = requests[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[0]["content"][1]["text"] == "Раз?" and sent[2]["content"] == "Три?"


@pytest.mark.parametrize("status, message, expected", [
    (401, "invalid x-api-key", "не принял ключ"),
    (429, "slow down", "Слишком много запросов"),
    (400, "Your credit balance is too low", "закончились средства"),
    (400, "bad request", "отклонил запрос"),
    (529, "overloaded", "временно недоступен"),
])
def test_api_errors_end_the_stream_with_a_message(analysis, status, message, expected):
    body = {"type": "error", "error": {"type": "error", "message": message}}
    client, _ = fake_client(httpx2.Response(status, json=body))
    (event,) = ask(analysis, "Что?", [], client)
    assert event["type"] == "error" and expected in event["error"]


@pytest.mark.parametrize("stop, expected", [("refusal", "отказалась"), ("max_tokens", "оборвался")])
def test_an_unfinished_answer_is_not_reported_as_done(analysis, stop, expected):
    client, _ = fake_client(sse(("text", "Нач"), stop=stop))
    events = list(ask(analysis, "Что?", [], client))
    assert events[-1]["type"] == "error" and expected in events[-1]["error"]


def test_history_must_alternate():
    pair = [{"role": "user", "content": "а"}, {"role": "assistant", "content": "б"}]
    assert clean_history(pair) == pair
    assert len(clean_history(pair * 50)) == assistant.MAX_HISTORY
    for bad in (None, pair[:1], pair[::-1], [{"role": "system", "content": "x"}, pair[1]], ["a", "b"]):
        with pytest.raises(ValueError):
            clean_history(bad)


def test_endpoint(monkeypatch):
    client = app.test_client()
    saved = client.post("/api/analyze", data={"text": VERSE}).get_json()["analysis"]
    url = f"/api/analyses/{saved['id']}/ask"
    seen = {}

    def fake_ask(analysis, question, history):
        seen.update(title=analysis.title, question=question, history=history)
        yield {"type": "text", "text": "Ответ"}
        yield {"type": "done"}

    monkeypatch.setattr(assistant, "ask", fake_ask)
    resp = client.post(url, json={"question": " Что? "})
    assert [json.loads(line) for line in resp.text.splitlines()] == [{"type": "text", "text": "Ответ"}, {"type": "done"}]
    assert seen == {"title": saved["title"], "question": "Что?", "history": []}
    assert client.post(url, json={"question": " "}).status_code == 400
    assert client.post(url, json={"question": "x" * 5000}).status_code == 400
    assert client.post(url, json={"question": "x", "history": "нет"}).status_code == 400
    assert client.post(url, data={"question": "Что?"}).status_code == 400     # a form post from another site
    assert client.post("/api/analyses/999/ask", json={"question": "Что?"}).status_code == 404


@pytest.mark.parametrize("variable", ["HOME", "ANTHROPIC_CONFIG_DIR"])   # never signed in; profile missing
def test_without_credentials_the_user_is_told_how_to_set_up(analysis, monkeypatch, tmp_path, variable):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, str(tmp_path))
    assert list(ask(analysis, "Что?", [])) == [{"type": "error", "error": assistant.NOT_CONFIGURED}]
