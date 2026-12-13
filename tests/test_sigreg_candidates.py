"""Configuration controls for pooled SIGReg experiments."""

from hydra import compose, initialize


def test_pooled_sigreg_recipe_preserves_wsd_baseline():
    with initialize(version_base="1.3", config_path="../configs"):
        baseline = compose(
            config_name="train",
            overrides=["experiment=best_rq_2_3/candidates/loops/baseline"],
        )
        pooled = compose(
            config_name="train",
            overrides=["experiment=best_rq_2_3/candidates/sigreg/pooled"],
        )
    assert pooled.trainer.max_steps == baseline.trainer.max_steps == 200000
    assert pooled.trainer.accumulate_grad_batches == 1
    assert pooled.model.sigreg.on == ["clip"]
    assert pooled.model.sigreg.weight == 0.02
    assert pooled.model.sigreg.num_slices == 256
    assert pooled.model._target_.endswith("BestRQ3CandidateModule")
    for key in baseline.model:
        if key != "_target_":
            assert pooled.model[key] == baseline.model[key], key
