"""Exercise a fresh forkserver; the pytest process may already own one."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from tests.test_training_optimization_options import _write_pcm_h5


@pytest.mark.parametrize("preload", [False, True])
def test_clean_server_preloads_dependencies_and_loads_both_pools(tmp_path, preload):
    pcm = np.random.default_rng(0).integers(
        -20000, 20000, size=(4, 32000), dtype=np.int16
    )
    for name in ("train.h5", "val.h5"):
        _write_pcm_h5(tmp_path / name, pcm)
    script = tmp_path / "probe.py"
    script.write_text(
        textwrap.dedent("""\
        import multiprocessing as mp
        import sys

        def probe(connection):
            # Check before importing the loader in this child: otherwise a
            # successful batch load alone cannot demonstrate server preloading.
            loaded = all(name in sys.modules for name in
                         ("torch", "torchaudio", "numpy", "h5py"))
            assert "pandas" not in sys.modules
            if loaded:
                from pathlib import Path
                import os
                status = Path(f"/proc/{os.getppid()}/status")
                if status.exists():
                    threads = next(line for line in status.read_text().splitlines()
                                   if line.startswith("Threads:"))
                    assert int(threads.split()[1]) == 1, threads
            import torch
            connection.send((loaded, torch.cuda.is_initialized()))
            connection.close()

        if __name__ == "__main__":
            import h5py
            import torch
            from src.data.audioset_datamodule import AudioSetDataModule

            enabled = sys.argv[2] == "True"
            dm = AudioSetDataModule(
                data_dir=sys.argv[1], train_h5="train.h5", val_h5="val.h5",
                batch_size=2, num_workers=2, eval_num_workers=1, pin_memory=False,
                max_audio_length_sec=1.0, return_keys=["waveform", "index"],
                gpu_resample=True, persistent_workers=True,
                multiprocessing_context="forkserver", forkserver_preload=enabled,
            )
            context = mp.get_context("forkserver")
            parent, child = context.Pipe()
            process = context.Process(target=probe, args=(child,))
            process.start()
            child.close()
            assert parent.poll(60), "Forkserver probe timed out"
            assert parent.recv() == (enabled, False)
            parent.close()
            process.join(10)
            assert process.exitcode == 0

            dm.setup("fit")
            dm.setup("test")
            with h5py.File(sys.argv[1] + "/train.h5", "r") as source:
                expected = torch.from_numpy(source["waveform"][:]).unsqueeze(1)
            for loader in (dm.val_dataloader(), dm.test_dataloader(), dm.train_dataloader()):
                for epoch in range(2):
                    batches = list(loader)
                    indices = torch.cat([batch["index"] for batch in batches])
                    actual = torch.cat([batch["waveform"] for batch in batches])
                    torch.testing.assert_close(actual[indices.argsort()], expected)
            assert not torch.cuda.is_initialized()
    """)
    )
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(preload)],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "context,workers", [("forkserver", 0), ("spawn", 2), (None, 2)]
)
def test_preload_does_not_configure_other_worker_modes(monkeypatch, context, workers):
    import multiprocessing as mp

    from src.data.audioset_datamodule import AudioSetDataModule

    def unexpected_call(modules):
        pytest.fail(
            "Preloading should only be configured for active forkserver workers"
        )

    monkeypatch.setattr(mp, "set_forkserver_preload", unexpected_call)
    AudioSetDataModule(
        multiprocessing_context=context, num_workers=workers, forkserver_preload=True
    )


@pytest.mark.parametrize(
    "train_workers,eval_workers", [(2, 1), (2, 0), (0, 1), (0, None), (2, None)]
)
@pytest.mark.parametrize("persistent", [False, True, None])
def test_evaluation_worker_options_are_independent(
    train_workers, eval_workers, persistent
):
    from src.data.audioset_datamodule import AudioSetDataModule

    dm = AudioSetDataModule(
        num_workers=train_workers,
        eval_num_workers=eval_workers,
        persistent_workers=persistent,
        prefetch_factor=2,
        multiprocessing_context="forkserver",
    )
    # Construction checks multiprocessing-only arguments without starting pools.
    dm.train_dataset = dm.val_dataset = dm.test_dataset = [0, 1]
    expected_eval = train_workers if eval_workers is None else eval_workers
    for loader, workers in (
        (dm.train_dataloader(), train_workers),
        (dm.val_dataloader(), expected_eval),
        (dm.test_dataloader(), expected_eval),
    ):
        assert loader.num_workers == workers
        assert loader.persistent_workers == (workers > 0 and persistent is not False)
        assert loader.prefetch_factor == (2 if workers else None)
        assert (loader.multiprocessing_context is not None) == (workers > 0)


def test_negative_evaluation_worker_count_is_rejected():
    from src.data.audioset_datamodule import AudioSetDataModule

    with pytest.raises(ValueError, match="eval_num_workers"):
        AudioSetDataModule(eval_num_workers=-1)


def test_preload_is_configured_for_evaluation_only_workers(monkeypatch):
    import multiprocessing as mp

    from src.data.audioset_datamodule import AudioSetDataModule

    calls = []
    monkeypatch.setattr(mp, "set_forkserver_preload", calls.append)
    AudioSetDataModule(
        num_workers=0,
        eval_num_workers=1,
        multiprocessing_context="forkserver",
        forkserver_preload=True,
    )
    assert calls == [["src.forkserver_preload"]]


def test_initial_sanity_validation_uses_one_worker(tmp_path):
    """The first validation pass must use the evaluation pool before training."""
    import lightning as L
    import torch
    from hydra import compose, initialize
    from hydra.utils import instantiate

    pcm = np.zeros((4, 32000), dtype=np.int16)
    for name in ("train.h5", "val.h5"):
        _write_pcm_h5(tmp_path / name, pcm)
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=best_rq_2_3/candidates/loops/baseline"],
        )
    dm = instantiate(
        cfg.data,
        data_dir=str(tmp_path),
        train_h5="train.h5",
        val_h5="val.h5",
        batch_size=2,
        num_workers=2,
        pin_memory=False,
        max_audio_length_sec=1.0,
    )
    events = []

    class ProbeModel(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def training_step(self, batch, batch_idx):
            events.append(("train", self.trainer.train_dataloader.num_workers))
            return self.weight * batch["waveform"].float().mean()

        def validation_step(self, batch, batch_idx):
            phase = "sanity" if self.trainer.sanity_checking else "validation"
            loader = self.trainer.val_dataloaders
            events.append((phase, loader.num_workers))
            # Check the actual persistent worker pool after a batch is received.
            assert len(loader._iterator._workers) == 1
            assert batch["waveform"].shape == (2, 1, 16000)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(ProbeModel(), datamodule=dm)
    assert events == [("sanity", 1), ("train", 2), ("validation", 1)]
