from src.main import load_dataset


def test_entailmentbank_hard_top_100_are_canonical_proof_heavy() -> None:
    instances = load_dataset("entailmentbank_hard", limit=100)
    counts = [len(instance.gold_predicates) for instance in instances]
    assert len(instances) == 100
    assert min(counts) >= 17
    assert all(
        predicate["metadata"]["p_gold_schema"] == "dataset_canonical_v1"
        for instance in instances
        for predicate in instance.gold_predicates
    )
