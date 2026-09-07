import pytest

from text_analysis import get_analyzer

TEXT = (
    "Старый и мудрый профессор медленно шёл по тихой улице. "
    "Профессор был усталым, но казался довольным. Он был добр и щедр. "
    "В руках он держал потрёпанную книгу. "
    "Иван Петров считал эту книгу важной. Петров был строгим. "
    "Маленькая девочка нашла что-то странное. Небо было синим."
)


@pytest.fixture(scope="module")
def entities():
    return {e.key: e for e in get_analyzer().analyze(TEXT).entities}


def adjectives(entity):
    return {g.lemma: g.count for g in entity.adjectives}


def test_attributive_coordinated_and_predicative(entities):
    prof = entities["профессор"]
    assert prof.kind == "person"
    assert adjectives(prof) == {"старый": 1, "мудрый": 1, "усталый": 1, "довольный": 1}
    relations = {m.lemma: m.relation for g in prof.adjectives for m in g.mentions}
    assert relations == {"старый": "attributive", "мудрый": "attributive",
                         "усталый": "predicative", "довольный": "predicative"}
    assert prof.mentions == 2


def test_named_entity_grouping(entities):
    """'Иван Петров' and 'Петров' are grouped under the same person."""
    person = next(e for e in entities.values() if e.ner == "PER")
    assert person.kind == "person"
    assert "строгий" in adjectives(person)
    assert person.mentions == 2


def test_xcomp_object_controller(entities):
    assert adjectives(entities["книга"]) == {"важный": 1, "потрёпанный": 1}
    assert entities["книга"].kind == "object"


def test_pronouns_kept_separately(entities):
    assert entities["он"].kind == "pronoun" and adjectives(entities["он"]) == {"добрый": 1, "щедрый": 1}
    assert entities["что-то"].kind == "pronoun" and adjectives(entities["что-то"]) == {"странный": 1}


def test_objects(entities):
    assert adjectives(entities["улица"]) == {"тихий": 1}
    assert adjectives(entities["небо"]) == {"синий": 1}
    assert entities["улица"].kind == "object"


def test_mention_contains_sentence(entities):
    mention = entities["девочка"].adjectives[0].mentions[0]
    assert mention.text == "Маленькая" and mention.target_text == "девочка"
    assert mention.sentence.startswith("Маленькая девочка")


def test_sorted_by_adjective_count(entities):
    counts = [e.adjective_count for e in entities.values()]
    assert counts == sorted(counts, reverse=True)
