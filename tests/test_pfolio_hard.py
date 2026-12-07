from src.main import load_dataset


def test_pfolio_hard_contains_100_validated_unique_story_rows() -> None:
    instances = load_dataset("pfolio_hard")
    counts = [len(instance.gold_predicates) for instance in instances]
    story_keys = [instance.metadata["story_key"] for instance in instances]

    assert len(instances) == 100
    assert counts == sorted(counts, reverse=True)
    assert len(set(story_keys)) == 100
    assert all(instance.dataset == "pfolio_hard" for instance in instances)
    assert [instance.metadata["hard_selection"]["rank"] for instance in instances] == list(range(1, 101))
    assert all(instance.metadata["task_alignment"] == "unique_public_folio_claim_and_label" for instance in instances)
    assert all(instance.metadata["proof_validation"] == "references_resolved" for instance in instances)
    assert all(instance.metadata["hard_selection"]["one_per_story"] is True for instance in instances)
    assert all(
        predicate["metadata"]["p_gold_schema"] == "dataset_canonical_v1"
        for instance in instances
        for predicate in instance.gold_predicates
    )


def test_pfolio_hard_proof_references_are_resolved() -> None:
    for instance in load_dataset("pfolio_hard"):
        seen = set()
        premise_count = len(instance.metadata["premises"])
        for step in instance.metadata["derivations"]:
            assert step["id"] not in seen
            for reference in step["premises_used"]:
                if reference.upper().startswith("D"):
                    assert reference.upper() in seen
                else:
                    assert 1 <= int(reference.removeprefix("P").removeprefix("p")) <= premise_count
            seen.add(step["id"])
