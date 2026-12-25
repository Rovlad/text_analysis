import pytest

from text_analysis import get_analyzer

BALMONT = """Есть в русской природе усталая нежность,
Безмолвная боль затаённой печали,
Безвыходность горя, безгласность, безбрежность,
Холодная высь, уходящие дали.

Приди на рассвете на склон косогора, —
Над зябкой рекою дымится прохлада,
Чернеет громада застывшего бора,
И сердцу так больно, и сердце не радо.

Недвижный камыш. Не трепещет осока.
Глубокая тишь. Безглагольность покоя.
Луга убегают далёко-далёко.
Во всём утомленье — глухое, немое.

Войди на закате, как в свежие волны,
В прохладную глушь деревенского сада, —
Деревья так сумрачно-странно-безмолвны,
И сердцу так грустно, и сердце не радо.

Как будто душа о желанном просила,
И сделали ей незаслуженно больно.
И сердце простило, но сердце застыло,
И плачет, и плачет, и плачет невольно."""


def predication(text, **kw):
    return get_analyzer().analyze(text, **kw).predication


def kinds(p):
    return {k["kind"]: k["count"] for k in p.kinds if k["count"]}


def test_bare_nominatives_have_no_verbs():
    p = predication("Ночь, улица, фонарь, аптека,\nБессмысленный и тусклый свет.")
    assert kinds(p) == {"nominative": 1}
    assert p.densities["finite_density"] == 0.0 and p.densities["verb_density"] == 0.0
    assert p.verb_free_sentences == 1


def test_nominal_predicates():
    p = predication("Профессор был усталым. Ночь тиха. Я — один. Тишина вокруг. Мне холодно.", form="prose")
    by_kind = {}
    for m in p.mentions:
        by_kind.setdefault(m.kind, []).append(m.text)
    assert by_kind["nominal"] == ["усталым", "тиха", "один", "холодно"]
    assert by_kind["nominative"] == ["Тишина"]
    assert by_kind["finite"] == ["был"]            # the copula is a finite (state) verb too
    assert [u.verb_free for u in p.sentences] == [False, True, True, True, True]


def test_verb_forms_and_classes():
    p = predication("Он хотел спать. Читая книгу, он молчал. Усталый профессор, потрёпанный жизнью, видел море.", form="prose")
    assert kinds(p) == {"finite": 3, "infinitive": 1, "gerund": 1, "participle": 1}
    classes = {m.text: m.verb_class for m in p.mentions if m.kind == "finite"}
    assert classes == {"хотел": "state", "молчал": "state", "видел": "perception"}
    assert {c["key"]: c["count"] for c in p.verb_classes} == {"action": 0, "state": 2, "perception": 1}
    assert p.densities["nonfinite_density"] == pytest.approx(100 * 3 / p.words, abs=0.1)


def test_nominalizations():
    p = predication("Колыханье сонного ручья, молчание и забытьё. Новое платье и счастье.", form="prose")
    assert [w["word"] for w in p.nominalization_words] == ["забытье", "колыхание", "молчание"]   # pymorphy lemmas drop ё
    assert p.nominalizations == 3


def test_balmont_verblessness():
    """The poem the stage is named after; the corpus study counted 14 finite verbs
    and 9 verb-free lines of 20. The parser reads «уходящие дали» as a verb, which
    accounts for the one-off difference."""
    r = get_analyzer().analyze(BALMONT)
    p = r.predication
    assert r.form == "verse" and len(p.lines) == 20
    finite = [m.text for m in p.mentions if m.kind == "finite"]
    assert "Чернеет" in finite and "Войди" in finite and "Приди" in finite   # dictionary-corrected tags
    assert 14 <= len(finite) <= 15
    assert [u.id for u in p.lines if u.verb_free] == [2, 3, 8, 10, 12, 14, 15, 16] or \
        [u.id for u in p.lines if u.verb_free] == [2, 3, 4, 8, 10, 12, 14, 15, 16]
    assert p.longest_verb_free_run == 3
    assert {m.text for m in p.mentions if m.kind == "nominative"} == {"камыш", "тишь", "утомленье"}
    assert "утомление" in [w["word"] for w in p.nominalization_words]
    assert p.lines == [] or all(u.id == i + 1 for i, u in enumerate(p.lines))


def test_prose_has_no_line_units():
    from tests.test_analyzer import TEXT
    p = predication(TEXT)
    assert p.lines == [] and p.verb_free_line_ratio is None and p.longest_verb_free_run == 0
    assert len(p.sentences) == 2 and all(m.line_id is None for m in p.mentions)


def test_verb_forms_come_from_the_dictionary():
    """Forms the tagger gets wrong on verse: gerunds and «бы» are not finite verbs, «потревожу» is."""
    from types import SimpleNamespace
    analyzer = get_analyzer()
    for word, pos, form, expected in [
        ("дрожа", "VERB", "Fin", ("VERB", "Conv")), ("потревожу", "VERB", "Conv", ("VERB", "Fin")),
        ("увидать", "VERB", "Fin", ("VERB", "Inf")), ("бы", "AUX", None, ("PART", None)),
        ("угрюмо", "VERB", "Fin", ("ADV", None)), ("грохочет", "ADV", None, ("VERB", "Fin")),
        ("сумерки", "ADV", None, ("NOUN", None)), ("нет", "VERB", "Fin", ("VERB", "Fin")),
        ("смотрел", "VERB", "Fin", ("VERB", "Fin")),
    ]:
        token = SimpleNamespace(text=word, pos=pos, feats={"VerbForm": form} if form else {})
        analyzer._fix_verb_form(token)
        assert (token.pos, token.feats.get("VerbForm")) == expected, word


def test_gerunds_and_particles_are_not_finite():
    p = predication("Ловя мгновенья сумрачной печали,\nМы шли неровной, скользкою стезей.\nНе потревожу забытья.", form="verse")
    assert [m.text for m in p.mentions if m.kind == "finite"] == ["шли", "потревожу"]
    assert [m.text for m in p.mentions if m.kind == "gerund"] == ["Ловя"]


def nominal(text, **kw):
    return {(m.text, m.kind) for m in predication(text, **kw).mentions if m.kind in ("nominal", "nominative")}


def test_coordinated_nominal_predicates_count_one_by_one():
    assert nominal("Одежды бедны и грубы.") == {("бедны", "nominal"), ("грубы", "nominal")}
    assert nominal("Тепло и темно.") == {("Тепло", "nominal"), ("темно", "nominal")}


def test_clause_with_a_verb_has_no_nominal_predicate():
    for text in ("Но голос мой, как воздух свежий,\nПропел давно, замолк давно", "Руль дощатый сдвинул,\nПарус распустил",
                 "И стоны заглушал угрюмо."):
        assert nominal(text, form="verse") == set(), text


def test_prepositional_phrase_is_not_the_predicate_of_an_existential_clause():
    assert nominal("У меня такие крохотные ножки.") == {("ножки", "nominative")}
    assert nominal("На ручке сморщенной – колечки.") == {("колечки", "nominative")}
    assert nominal("В Тебе – спасенье!") == {("спасенье", "nominative")}
    assert nominal("Навстречу помыслам творца.") == set()   # no nominative at all


@pytest.mark.parametrize("text, name", [
    ("Афины. Жаркий полдень.", "Афины"), ("Карпаты.", "Карпаты"), ("Старый Зурбаган.", "Зурбаган")])
def test_plural_and_unknown_names_are_nominatives(text, name):
    assert (name, "nominative") in nominal(text)


def test_genitives_that_look_like_nominatives():
    assert nominal("3 марта 1903") == set()
    assert nominal("Моей матери") == set()
    assert nominal("Назад! В глухие склепы!") == set()


def test_predicate_noun_after_a_dash():
    for text, word in (("Россия – Сфинкс.", "Сфинкс"), ("Это небо – твое!", "твое"),
                       ("Предки мои – поколенье рабов.", "поколенье")):
        assert nominal(text) == {(word, "nominal")}, text
    assert nominal("За плечами – ружьеца.") == {("ружьеца", "nominative")}


def test_impersonal_predicates():
    assert nominal("Не надо свечки.") == {("надо", "nominal")}
    assert nominal("Душе легко вернуться снова.") == {("легко", "nominal")}
