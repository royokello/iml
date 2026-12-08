"""The job runner: stage jobs go to the stage module, train to flux3."""

from __future__ import annotations

from functools import partial

from manager import encoding, roots, stages
from manager.job import Job, Kind
from manager.paths import resolve_under


def run(job: Job, manager, progress=None, generate=None, train=None):
    if job.kind is Kind.TRAIN:
        return run_train(job.spec, manager, train=train, progress=progress)
    if job.kind in (Kind.TE, Kind.VAE_ENCODE, Kind.DENOISE, Kind.VAE_DECODE):
        return stages.run(job, manager, progress=progress)
    raise ValueError(f"unknown job kind {job.kind!r}")


def run_train(spec: dict, manager, generator=None, train=None, progress=None) -> None:
    if train is None:
        from flux3.train.main import main as train

    root = roots.server_root(manager)
    if generator is None:
        import torch

        generator = torch.Generator(device="cuda").manual_seed(int(spec["seed"]))

    source_dir = spec["sources"]
    train(
        project_dir=resolve_under(root, spec["project"]),
        checkpoint_metadata={
            "model": "flux 3 klein",
            "rank": str(spec["rank"]),
            "alpha": str(spec["alpha"]),
            "trigger": spec["trigger"],
        },
        model_root=root / "flux3" / "model",
        text_quant=spec["text_quant"],
        denoiser_quant=spec["denoiser_quant"],
        trigger=spec["trigger"],
        steps=spec["steps"],
        target_resolution=spec["target_res"],
        reference_resolution=spec["ref_res"],
        target_upscale=False,
        ref_upscale=False,
        rank=spec["rank"],
        alpha=spec["alpha"],
        resume=False,
        cache_text=False,
        cache_images=False,
        lr=spec["lr"],
        seed=spec["seed"],
        checkpoint_steps=spec["checkpoint_steps"],
        shuffle=spec["shuffle"],
        max_temp_c=spec["max_temp"],
        sources_dir=resolve_under(root, source_dir) if source_dir else None,
        text_encoder_service=partial(encoding.text_encoder_service, manager),
        vae_encoder_service=partial(encoding.vae_encoder_service, manager),
        generator=generator,
        progress=progress,
    )
