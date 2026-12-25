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
def result():
    return get_analyzer().analyze(TEXT)


@pytest.fixture(scope="module")
def entities(result):
    return {e.key: e for e in result.entities}


def adjectives(entity):
    return {g.lemma: g.count for g in entity.adjectives}


def test_attributive_coordinated_and_predicative(entities):
    prof = entities["профессор"]
    assert prof.kind == "person"
    assert adjectives(prof) == {"старый": 1, "мудрый": 1, "усталый": 1, "довольный": 1,
                                "добрый": 1, "щедрый": 1}   # the last two through "Он"
    relations = {m.lemma: (m.relation, m.via) for g in prof.adjectives for m in g.mentions}
    assert relations == {"старый": ("attributive", None), "мудрый": ("attributive", None),
                         "усталый": ("predicative", None), "довольный": ("predicative", None),
                         "добрый": ("predicative", "pronoun"), "щедрый": ("predicative", "pronoun")}
    assert prof.mentions == 4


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
    """Indefinite pronouns are never resolved; personal ones only when resolution is on."""
    assert entities["что-то"].kind == "pronoun" and adjectives(entities["что-то"]) == {"странный": 1}
    assert "он" not in entities
    raw = {e.key: e for e in get_analyzer().analyze(TEXT, resolve_pronouns=False).entities}
    assert raw["он"].kind == "pronoun" and adjectives(raw["он"]) == {"добрый": 1, "щедрый": 1}
    assert adjectives(raw["профессор"]) == {"старый": 1, "мудрый": 1, "усталый": 1, "довольный": 1}


def test_objects(entities):
    assert adjectives(entities["улица"]) == {"тихий": 1}
    assert adjectives(entities["небо"]) == {"синий": 1}
    assert entities["улица"].kind == "object"


def test_mention_points_into_its_sentence(entities, result):
    mention = entities["девочка"].adjectives[0].mentions[0]
    assert mention.text == "Маленькая" and mention.target_text == "девочка"
    sentence = next(s for s in result.sentences if s.id == mention.sent_id)
    assert sentence.text.startswith("Маленькая девочка")
    assert sentence.text[mention.start - sentence.start:mention.stop - sentence.start] == "Маленькая"


def test_occurrences_include_mentions_without_adjectives(entities):
    prof = entities["профессор"]
    # two nouns plus "Он" (sentence 3) and "он" (sentence 4, no adjective) resolved to the professor
    assert prof.mentions == len(prof.occurrences) == 4
    assert [(o.text, o.pronoun) for o in prof.occurrences] == [
        ("профессор", False), ("Профессор", False), ("Он", True), ("он", True)]
    assert prof.pronoun_mentions == 2
    ids = {o.id for o in prof.occurrences}
    assert {m.target_id for g in prof.adjectives for m in g.mentions} <= ids
    # 'Иван Петров' (no adjective) and 'Петров' (строгий) are two occurrences of one person
    person = next(e for e in entities.values() if e.ner == "PER")
    assert [o.text for o in person.occurrences] == ["Иван Петров", "Петров"]
    targets = {m.target_id for g in person.adjectives for m in g.mentions}
    assert targets == {person.occurrences[1].id}


def test_sorted_alphabetically(entities):
    from text_analysis.adjectives import sort_key
    labels = [e.label for e in entities.values()]
    assert labels == sorted(labels, key=sort_key)
    for e in entities.values():
        lemmas = [g.lemma for g in e.adjectives]
        assert lemmas == sorted(lemmas, key=sort_key)


VERSE = (
    "В нашей бухте сонной\n"
    "Спала зелёная вода,\n"
    "Когда кильватерной колонной\n"
    "Вошли военные суда.\n"
    "И вопросы\n"
    "Нас волновали битый час,\n"
    "И загорелые матросы\n"
    "Ходили важно мимо нас.\n"
    "Иван Петров смотрел на них."
)


def test_verse_case_normalization():
    analyzer = get_analyzer()
    normalized = analyzer._normalize_verse_case(VERSE)
    lines = normalized.split("\n")
    assert lines[1].startswith("спала") and lines[2].startswith("когда")
    assert lines[5].startswith("нас") and lines[7].startswith("ходили")
    assert lines[4].startswith("И вопросы")           # after a sentence-final "." the capital stays
    assert lines[8].startswith("Иван Петров")          # proper names keep their capital
    assert len(normalized) == len(VERSE)


def test_verse_adjectives():
    result = get_analyzer().analyze(VERSE)
    entities = {e.key: e for e in result.entities}
    assert adjectives(entities["час"]) == {"битый": 1}          # "важно" is an adverb, not "важный час"
    assert adjectives(entities["матрос"]) == {"загорелый": 1}
    assert adjectives(entities["вода"]) in ({"зелёный": 1}, {"зеленый": 1})  # pymorphy lemma may drop ё
    assert adjectives(entities["судно"]) == {"военный": 1}
    assert adjectives(entities["бухта"]) == {"сонный": 1}          # postposed adjective
    assert adjectives(entities["колонна"]) == {"кильватерный": 1}  # tagger called it a VERB
    # reported texts keep the original capitalisation
    assert {t.text for t in result.tokens} >= {"Спала", "Нас", "Ходили"}


def test_predicative_requires_agreement():
    from text_analysis.adjectives import agrees
    from text_analysis.analyzer import Token

    def tok(pos, **feats):
        return Token(id="1_1", sent_id=1, text="", start=0, stop=0, pos=pos, lemma=None, feats=feats)

    assert agrees(tok("ADJ", Gender="Neut", Number="Sing"), tok("NOUN", Gender="Neut", Number="Sing"))
    assert not agrees(tok("ADJ", Gender="Neut", Number="Sing"), tok("NOUN", Gender="Masc", Number="Sing"))
    assert not agrees(tok("ADJ", Number="Plur"), tok("NOUN", Gender="Masc", Number="Sing"))
    assert agrees(tok("ADJ", Number="Plur"), tok("NOUN", Gender="Masc", Number="Plur"))
    assert agrees(tok("ADJ", Gender="Fem", Number="Sing"), tok("PRON", Number="Sing"))  # "я была рада"


def test_dictionary_corrects_tagger():
    """'синее' after a noun is often tagged NOUN; the dictionary only knows it as an adjective."""
    result = get_analyzer().analyze("Дедушка, почему небо синее? Стекло разбилось.")
    by_text = {t.text: t for t in result.tokens}
    assert by_text["синее"].pos == "ADJ"
    assert by_text["Стекло"].pos == "NOUN"  # a genuine noun reading exists, so it is left alone
    entities = {e.key: e for e in result.entities}
    assert adjectives(entities["небо"]) == {"синий": 1}


def test_displaced_adjective():
    """Verse inversion: the adjective is separated from its noun by the verb."""
    for text in ["Последний отдали сигнал.", "Последний отдали сигнал, и корабль ушёл."]:
        entities = {e.key: e for e in get_analyzer().analyze(text).entities}
        assert adjectives(entities["сигнал"]) == {"последний": 1}, text
    # the parser hangs "низком" off the adjective "Последний"; the postposed-noun fallback recovers it
    text = "Вошли военные суда.\nНа семафоре низком\nПоследний отдали сигнал."
    entities = {e.key: e for e in get_analyzer().analyze(text).entities}
    assert adjectives(entities["семафор"]) == {"низкий": 1}
    assert adjectives(entities["сигнал"]) == {"последний": 1}
    # a substantivised adjective used as subject is not linked to an object in another case
    entities = {e.key: e for e in get_analyzer().analyze("Больной поднял бокал.").entities}
    assert "бокал" not in entities


def test_dictionary_pos_correction():
    from types import SimpleNamespace
    analyzer = get_analyzer()
    for word, tagged, expected in [
        ("нож", "ADJ", "NOUN"), ("Нашли", "NOUN", "VERB"), ("кильватерной", "VERB", "ADJ"),
        ("синее", "NOUN", "ADJ"), ("стекло", "NOUN", "NOUN"), ("печь", "VERB", "VERB"),
        ("старый", "ADJ", "ADJ"), ("потрёпанную", "ADJ", "ADJ"), ("лежавшая", "VERB", "VERB"),
        # a capitalised adjective taken for part of a name; real names are left alone
        ("Усталый", "PROPN", "ADJ"), ("Петров", "PROPN", "PROPN"), ("Иван", "PROPN", "PROPN"),
        ("Толстой", "PROPN", "PROPN"), ("Москва", "PROPN", "PROPN"),
    ]:
        token = SimpleNamespace(text=word, pos=tagged, feats={})
        analyzer._fix_pos_from_dictionary(token)
        assert token.pos == expected, word
    # a whole named-entity span is never retagged, whatever the dictionary says
    token = SimpleNamespace(text="Усталый", pos="PROPN")
    analyzer._fix_pos_from_dictionary(token, is_name=True)
    assert token.pos == "PROPN"


def test_mention_offsets_point_at_the_word_itself():
    """'радо' also occurs as a prefix of 'радоваться'; offsets must pick the real token."""
    text = "Ведь сердце радоваться радо\nИ самой малой новизне."
    result = get_analyzer().analyze(text)
    entities = {e.key: e for e in result.entities}
    heart = entities["сердце"]
    mention = heart.adjectives[0].mentions[0]
    assert text[mention.start:mention.stop] == "радо"
    assert mention.start > text.index("радоваться")
    occ = heart.occurrences[0]
    assert text[occ.start:occ.stop] == "сердце"
    sentence = next(s for s in result.sentences if s.id == occ.sent_id)
    assert sentence.text[occ.start - sentence.start:occ.stop - sentence.start] == "сердце"


def test_single_letter_targets_are_ignored():
    from text_analysis.adjectives import collect_adjectives
    from text_analysis.analyzer import Token
    feats = {"Gender": "Masc", "Number": "Sing", "Case": "Nom"}
    tokens = [
        Token(id="1_1", sent_id=1, text="а", start=0, stop=1, pos="NOUN", lemma="а", feats=feats),
        Token(id="1_2", sent_id=1, text="рабочий", start=2, stop=9, pos="ADJ", lemma="рабочий",
              feats=feats, head_id="1_1", rel="amod"),
    ]
    assert collect_adjectives(tokens, []) == []


def test_coordinated_predicate_with_own_subject():
    """The second predicate has its own subject; it must not borrow the first one's."""
    text = "Петров был усталый, а Мария была весёлая."
    entities = {e.key: e for e in get_analyzer().analyze(text).entities}
    assert adjectives(entities["петров"]) == {"усталый": 1}
    assert adjectives(entities["мария"]) in ({"весёлый": 1}, {"веселый": 1})


def test_names_that_are_common_nouns_keep_their_capital():
    """'Вера' at the start of a verse line is a name, not the noun 'вера'."""
    analyzer = get_analyzer()
    text = "Спала вода,\nВера сидела у окна грустная."
    assert analyzer._normalize_verse_case(text) == text
    entities = {e.key: e for e in analyzer.analyze(text).entities}
    vera = entities["вера"]
    assert vera.kind == "person" and vera.ner == "PER" and vera.label == "Вера"
    assert adjectives(vera) == {"грустный": 1}
    # an ordinary word with a marginal name reading is still lowercased
    assert analyzer._normalize_verse_case("Спала вода,\nПоле лежало тихое.").endswith("поле лежало тихое.")
    for word in ("Вера", "Любовь", "Роман", "Надежда", "Волков", "Толстой"):
        assert analyzer._is_proper_noun(word), word
    for word in ("Спала", "Поле", "Свет", "Слава", "Река"):
        assert not analyzer._is_proper_noun(word), word


def test_verse_normalization_boundaries():
    analyzer = get_analyzer()
    # all-caps words are left alone
    text = "Спала вода,\nСОЛНЦЕ встало."
    assert analyzer._normalize_verse_case(text) == text
    # a blank line ends a heading or stanza, so the next capital is sentence-initial
    text = "Глава 1\n\nСтояла осень."
    assert analyzer._normalize_verse_case(text) == text
    # a one-letter word still counts
    assert analyzer._normalize_verse_case("Спала вода,\nИ пела.") == "Спала вода,\nи пела."


def test_name_mentions_merge_despite_ner_slips():
    """NER tags 'Старый Петров' as one LOC span and misses nothing else; the tagger
    calls 'Усталый' a PROPN. All five mentions still form one person."""
    text = ("Старый Петров вошёл. Петров сел. Усталый Петров молчал. "
            "Потом Петров ушёл, а Иван Петров вернулся.")
    result = get_analyzer().analyze(text)
    persons = [e for e in result.entities if e.kind == "person"]
    assert [e.label for e in persons] == ["Иван Петров"]
    person = persons[0]
    assert person.ner == "PER" and person.mentions == 5
    assert adjectives(person) == {"старый": 1, "усталый": 1}
    assert [o.text for o in person.occurrences] == ["Петров"] * 4 + ["Иван Петров"]
    assert text[person.occurrences[0].start:person.occurrences[0].stop] == "Петров"


def test_ambiguous_first_name_stays_separate():
    text = "Иван Петров был высокий. Иван Сидоров был низкий. Иван улыбнулся, довольный."
    entities = {e.key: e for e in get_analyzer().analyze(text).entities}
    assert adjectives(entities["иван петров"]) == {"высокий": 1}
    assert adjectives(entities["иван сидоров"]) == {"низкий": 1}
    assert adjectives(entities["иван"]) == {"довольный": 1}
    assert entities["иван"].kind == "person"


def test_numbers_are_not_adjectives():
    from text_analysis.adjectives import collect_adjectives
    from text_analysis.analyzer import Token
    feats = {"Gender": "Fem", "Number": "Sing", "Case": "Nom"}
    tokens = [
        Token(id="1_1", sent_id=1, text="1", start=0, stop=1, pos="ADJ", lemma="1",
              feats=feats, head_id="1_2", rel="amod"),
        Token(id="1_2", sent_id=1, text="Вера", start=2, stop=6, pos="NOUN", lemma="вера", feats=feats),
    ]
    assert collect_adjectives(tokens, []) == []


def test_substantivised_adjective_as_target():
    text = "Старый больной попросил воды."
    entities = {e.key: e for e in get_analyzer().analyze(text).entities}
    assert adjectives(entities["больной"]) == {"старый": 1}
    assert entities["больной"].mentions == 1
    assert "вода" not in entities


def test_map_tokens_to_spans():
    from text_analysis.adjectives import map_tokens_to_spans
    from text_analysis.analyzer import Span, Token

    def tok(i, start, stop):
        return Token(id=f"1_{i}", sent_id=1, text="x", start=start, stop=stop, pos="NOUN", lemma="x")

    tokens = [tok(1, 0, 4), tok(2, 5, 11), tok(3, 11, 12), tok(4, 13, 19), tok(5, 20, 23)]
    spans = [Span(start=13, stop=19, type="LOC", text="x", normal="x"),
             Span(start=0, stop=11, type="PER", text="x", normal="x")]   # unsorted on purpose
    mapping = map_tokens_to_spans(tokens, spans)
    assert {k: v.type for k, v in mapping.items()} == {"1_1": "PER", "1_2": "PER", "1_4": "LOC"}
    result = get_analyzer().analyze(TEXT)
    naive = {t.id: s for s in result.spans for t in result.tokens if t.start >= s.start and t.stop <= s.stop}
    assert map_tokens_to_spans(result.tokens, result.spans) == naive


def test_heading_does_not_swallow_the_next_sentence():
    text = "Глава 2\n\nВера сидела у окна грустная, а Иван был весёлый."
    entities = {e.key: e for e in get_analyzer().analyze(text).entities}
    assert adjectives(entities["вера"]) == {"грустный": 1}
    assert adjectives(entities["иван"]) in ({"весёлый": 1}, {"веселый": 1})


# --- pronoun coreference

def entities_of(text, **kw):
    return {e.key: e for e in get_analyzer().analyze(text, **kw).entities}


def test_pronoun_resolves_to_previous_subject():
    text = "Старый профессор шёл по улице. Он был усталым."
    entities = entities_of(text)
    prof = entities["профессор"]
    assert adjectives(prof) == {"старый": 1, "усталый": 1}
    tired = next(m for g in prof.adjectives for m in g.mentions if g.lemma == "усталый")
    assert tired.via == "pronoun" and tired.target_text == "Он"
    assert prof.mentions == 2 and prof.pronoun_mentions == 1
    assert prof.occurrences[1].pronoun and prof.occurrences[1].text == "Он"
    assert tired.target_id == prof.occurrences[1].id
    assert "он" not in entities
    # switched off: today's behaviour
    entities = entities_of(text, resolve_pronouns=False)
    assert adjectives(entities["профессор"]) == {"старый": 1}
    assert entities["он"].kind == "pronoun" and adjectives(entities["он"]) == {"усталый": 1}


def test_pronouns_by_gender():
    entities = entities_of("Маша и Петя гуляли. Она была весёлая, а он грустный.")
    assert adjectives(entities["маша"]) in ({"весёлый": 1}, {"веселый": 1})
    assert adjectives(entities["петя"]) == {"грустный": 1}
    assert not [k for k, e in entities.items() if e.kind == "pronoun"]


def test_pronoun_falls_back_to_object():
    entities = entities_of("Книга лежала на столе. Она была толстая.")
    assert adjectives(entities["книга"]) == {"толстый": 1}


def test_pronoun_without_antecedent_stays_a_pronoun():
    entities = entities_of("Она была грустная. Потом пришёл Иван.")
    assert entities["она"].kind == "pronoun" and adjectives(entities["она"]) == {"грустный": 1}
    entities = entities_of("— Ты добрый, — сказала она.")
    assert entities["ты"].kind == "pronoun"


def test_relative_pronoun():
    entities = entities_of("Книга, которая была толстой, лежала рядом.")
    assert adjectives(entities["книга"]) == {"толстый": 1}


def test_pronoun_window():
    text = ("Профессор вошёл. Дверь скрипнула. Окно было открыто. Лампа горела. "
            "Он был усталым.")
    entities = entities_of(text)
    assert entities["он"].kind == "pronoun" and adjectives(entities["он"]) == {"усталый": 1}
    assert "профессор" not in entities
    # the same antecedent two sentences back is still in range
    entities = entities_of("Профессор вошёл. Дверь скрипнула. Он был усталым.")
    assert adjectives(entities["профессор"]) == {"усталый": 1}


def test_non_descriptive_words_are_skipped():
    from text_analysis.adjectives import NON_DESCRIPTIVE
    entities = entities_of("Сам профессор пришёл. Такой человек редок.")
    assert "профессор" not in entities                     # "сам" is not a description
    assert adjectives(entities["человек"]) == {"редкий": 1}   # "такой" dropped, "редок" kept
    assert not any(g.lemma in NON_DESCRIPTIVE for e in entities.values() for g in e.adjectives)


def test_ner_span_across_a_heading_is_clipped():
    """NER may return one span for «2 ⏎⏎ Старый профессор»; the heading and the adjective
    must not end up in the entity name."""
    text = "Глава 2\n\nСтарый профессор шёл по улице. Он был усталым."
    result = get_analyzer().analyze(text)
    assert all("\n" not in s.text and s.text == text[s.start:s.stop] for s in result.spans)
    entities = {e.key: e for e in result.entities}
    prof = entities["профессор"]
    assert "\n" not in prof.label and prof.label.lower() == "профессор"
    assert adjectives(prof) == {"старый": 1, "усталый": 1}
    assert [(o.text, o.pronoun) for o in prof.occurrences] == [("профессор", False), ("Он", True)]


def links(text, **kw):
    return {(m.text, m.target_text, m.relation)
            for e in get_analyzer().analyze(text, **kw).entities for g in e.adjectives for m in g.mentions}


def test_participles_describe_nouns():
    assert ("Забытый", "колос", "attributive") in links(
        "Как там качается в листве\nЗабытый, блеклый, мертвый колос…", form="verse")
    assert ("привязанное", "ведро", "attributive") in links("Ей вторило ведро, привязанное к задку.")
    assert ("открыто", "окно", "predicative") in {(a, t.lower(), r) for a, t, r in links("Окно было открыто.")}


def test_nearby_noun_when_the_parse_fails():
    """Verse word order: the parser attaches these adjectives to a verb or to nothing."""
    assert {("неровной", "стезей", "attributive"), ("скользкою", "стезей", "attributive")} <= links(
        "Ловя мгновенья сумрачной печали,\nМы шли неровной, скользкою стезей.")
    assert ("бездонны", "Глаза", "predicative") in links("Глаза бездонны, как стекло.")


def test_first_person_pronoun_is_a_target():
    assert ("влюблен", "Я", "predicative") in links("Я влюблен.")


def test_full_form_predicate_must_be_nominative_or_instrumental():
    text = "Не ты ли в дальнюю страну,\nВ страну неведомую ныне,\nВведешь меня – я вдаль взгляну"
    assert not any(target == "ты" for _, target, _ in links(text))
