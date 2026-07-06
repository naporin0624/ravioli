import ast
import inspect
import math
from pathlib import Path

import poc3_fewshot_recognition
from poc3_fewshot_recognition import (
    MATCH_COLOR_BGR,
    UNKNOWN_COLOR_BGR,
    BelowThreshold,
    Matched,
    NoCandidates,
    PeopleStore,
    Person,
    StoreCorrupt,
    StoreLoaded,
    StoreMissing,
    cosine_similarity,
    decide_match,
    decision_label,
    load_store,
    save_store,
    upsert_person,
)


class TestCosineSimilarity:
    def test_identical_unit_vectors_are_fully_similar(self) -> None:
        vector = [1.0, 0.0, 0.0]
        assert cosine_similarity(vector, vector) == 1.0

    def test_orthogonal_vectors_have_zero_similarity(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    def test_opposite_vectors_are_fully_dissimilar(self) -> None:
        assert math.isclose(cosine_similarity([0.5, 0.5], [-0.5, -0.5]), -1.0, rel_tol=1e-12)

    def test_unnormalized_inputs_still_yield_cosine(self) -> None:
        # cos(45deg) between (1, 0) and (10, 10) regardless of magnitude.
        similarity = cosine_similarity([1.0, 0.0], [10.0, 10.0])
        assert math.isclose(similarity, math.sqrt(0.5), rel_tol=1e-12)

    def test_zero_vector_yields_zero_similarity(self) -> None:
        assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_result_is_a_python_float(self) -> None:
        assert type(cosine_similarity([1.0, 2.0], [3.0, 4.0])) is float


class TestStoreRoundTrip:
    def test_save_then_load_returns_equal_store(self, tmp_path: Path) -> None:
        store = PeopleStore(
            people=[
                Person(name="alice", embeddings=[[0.1, 0.2], [0.3, 0.4]]),
                Person(name="bob", embeddings=[[0.5, 0.6]]),
            ]
        )
        path = tmp_path / "people.json"
        save_store(path, store)
        assert load_store(path) == StoreLoaded(store=store)

    def test_missing_file_is_reported_as_missing(self, tmp_path: Path) -> None:
        path = tmp_path / "absent.json"
        assert load_store(path) == StoreMissing(path=path)

    def test_invalid_json_is_reported_as_corrupt(self, tmp_path: Path) -> None:
        path = tmp_path / "people.json"
        path.write_text("{not json", encoding="utf-8")
        result = load_store(path)
        assert isinstance(result, StoreCorrupt)
        assert result.path == path
        assert result.detail != ""

    def test_schema_violation_is_reported_as_corrupt(self, tmp_path: Path) -> None:
        path = tmp_path / "people.json"
        path.write_text('{"people": [{"name": "alice", "embeddings": "oops"}]}', encoding="utf-8")
        result = load_store(path)
        assert isinstance(result, StoreCorrupt)
        assert "embeddings" in result.detail

    def test_save_creates_parent_directory(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "people.json"
        save_store(path, PeopleStore(people=[]))
        assert load_store(path) == StoreLoaded(store=PeopleStore(people=[]))


class TestDecideMatch:
    def test_empty_store_yields_no_candidates(self) -> None:
        decision = decide_match([1.0, 0.0], PeopleStore(people=[]), threshold=0.35)
        assert decision == NoCandidates()

    def test_person_without_samples_yields_no_candidates(self) -> None:
        store = PeopleStore(people=[Person(name="alice", embeddings=[])])
        assert decide_match([1.0, 0.0], store, threshold=0.35) == NoCandidates()

    def test_similarity_at_or_above_threshold_matches(self) -> None:
        store = PeopleStore(people=[Person(name="alice", embeddings=[[1.0, 0.0]])])
        decision = decide_match([1.0, 0.0], store, threshold=1.0)
        assert decision == Matched(name="alice", similarity=1.0)

    def test_similarity_below_threshold_reports_nearest_person(self) -> None:
        store = PeopleStore(people=[Person(name="alice", embeddings=[[0.0, 1.0]])])
        decision = decide_match([1.0, 0.0], store, threshold=0.35)
        assert decision == BelowThreshold(nearest_name="alice", nearest_similarity=0.0)

    def test_best_sample_across_a_person_wins(self) -> None:
        # Second sample is a perfect hit even though the first is orthogonal.
        store = PeopleStore(people=[Person(name="alice", embeddings=[[0.0, 1.0], [1.0, 0.0]])])
        decision = decide_match([1.0, 0.0], store, threshold=0.35)
        assert decision == Matched(name="alice", similarity=1.0)

    def test_best_person_across_the_store_wins(self) -> None:
        store = PeopleStore(
            people=[
                Person(name="alice", embeddings=[[0.0, 1.0]]),
                Person(name="bob", embeddings=[[1.0, 0.0]]),
            ]
        )
        decision = decide_match([1.0, 0.0], store, threshold=0.35)
        assert decision == Matched(name="bob", similarity=1.0)


class TestDecisionLabel:
    def test_matched_face_shows_name_similarity_and_green(self) -> None:
        text, color = decision_label(Matched(name="alice", similarity=0.6234))
        assert text == "alice 0.62"
        assert color == MATCH_COLOR_BGR

    def test_below_threshold_face_shows_unknown_and_red(self) -> None:
        text, color = decision_label(BelowThreshold(nearest_name="bob", nearest_similarity=0.21))
        assert text == "unknown 0.21"
        assert color == UNKNOWN_COLOR_BGR

    def test_no_candidates_face_shows_unknown_and_red(self) -> None:
        assert decision_label(NoCandidates()) == ("unknown", UNKNOWN_COLOR_BGR)


class TestUpsertPerson:
    def test_new_person_is_appended(self) -> None:
        store = PeopleStore(people=[Person(name="alice", embeddings=[[0.1]])])
        updated = upsert_person(store, "bob", [[0.2]])
        assert updated == PeopleStore(
            people=[
                Person(name="alice", embeddings=[[0.1]]),
                Person(name="bob", embeddings=[[0.2]]),
            ]
        )

    def test_existing_person_gets_samples_appended_in_order(self) -> None:
        store = PeopleStore(people=[Person(name="alice", embeddings=[[0.1]])])
        updated = upsert_person(store, "alice", [[0.2], [0.3]])
        assert updated == PeopleStore(
            people=[Person(name="alice", embeddings=[[0.1], [0.2], [0.3]])]
        )

    def test_other_people_are_untouched(self) -> None:
        store = PeopleStore(
            people=[
                Person(name="alice", embeddings=[[0.1]]),
                Person(name="bob", embeddings=[[0.2]]),
            ]
        )
        updated = upsert_person(store, "alice", [[0.9]])
        assert updated.people[1] == Person(name="bob", embeddings=[[0.2]])

    def test_input_store_is_not_mutated(self) -> None:
        store = PeopleStore(people=[Person(name="alice", embeddings=[[0.1]])])
        upsert_person(store, "alice", [[0.2]])
        assert store == PeopleStore(people=[Person(name="alice", embeddings=[[0.1]])])

    def test_numpy_like_samples_are_stored_as_python_floats(self) -> None:
        import numpy as np

        sample = [np.float64(0.5), np.float64(0.25)]
        updated = upsert_person(PeopleStore(people=[]), "alice", [sample])
        stored = updated.people[0].embeddings[0]
        assert stored == [0.5, 0.25]
        assert all(type(value) is float for value in stored)


class TestScriptEntryPoint:
    def test_main_guard_is_the_last_top_level_statement(self) -> None:
        """Definitions after the __main__ guard are invisible while app() runs as a script.

        app() dispatches commands before any later statement executes, so a function
        defined below the guard raises NameError in script mode while import-based
        tests keep passing. The guard must therefore close the module.
        """
        source = inspect.getsource(poc3_fewshot_recognition)
        module = ast.parse(source)
        last = module.body[-1]
        assert isinstance(last, ast.If), "expected the __main__ guard to be the last statement"
        test = last.test
        assert isinstance(test, ast.Compare)
        assert isinstance(test.left, ast.Name) and test.left.id == "__name__"
