"""Diffuzer v1 training loop: accumulation, AMP, EMA, validation, checkpoints."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from ..config import DiffuzerConfig, ModelConfig
from ..data.dataset import build_epoch_indices, collate_batch
from ..flow.loss import rectified_flow_loss
from ..flow.rectified_flow import rectified_flow_batch
from ..utils.hardware import detect_hardware, gpu_memory_gb, select_precision
from ..utils.logging import MetricLogger, setup_logger
from ..utils.reproducibility import capture_rng_state, seed_everything
from .checkpoint import (
    load_checkpoint,
    load_state_json,
    prune_step_checkpoints,
    read_checkpoint_payload,
    resolve_resume_path,
    save_checkpoint,
    save_state_json,
    update_latest_link,
    warm_start_from,
)
from .distributed import (
    DistributedInfo,
    all_gather_object,
    autocast_context,
    barrier,
    wrap_ddp,
)
from .ema import EMA
from .optimizer import build_optimizer, build_scheduler, set_scheduler_position
from .validation import compute_validation_loss


class Trainer:
    def __init__(
        self,
        config: DiffuzerConfig,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Dataset | None = None,
        *,
        device: str | torch.device | None = None,
        dist_info: DistributedInfo | None = None,
        sample_fn: Callable[[int, nn.Module], None] | None = None,
        resume_path: str | Path | None = None,
        init_from: str | Path | None = None,
    ):
        self.config = config
        self.model_cfg = config.model
        self.train_cfg = config.training
        self.data_cfg = config.data
        self.log = setup_logger("diffuzer.train")
        self.hardware = detect_hardware()
        self.dist = dist_info or DistributedInfo()

        if device is None:
            if torch.cuda.is_available():
                device = torch.device(f"cuda:{self.dist.local_rank}")
            else:
                device = torch.device("cpu")
        self.device = torch.device(device)

        resolved, autocast_dtype = select_precision(
            self.train_cfg.precision, self.hardware
        )
        if self.device.type != "cuda":
            resolved, autocast_dtype = "fp32", None
        self.resolved_precision = resolved
        self.autocast_dtype = autocast_dtype
        self.scaler = None
        if resolved == "fp16" and self.device.type == "cuda":
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (AttributeError, TypeError):
                # Compatibility with older PyTorch builds.
                self.scaler = torch.cuda.amp.GradScaler(enabled=True)

        seed_everything(self.train_cfg.seed)
        self.raw_model = model
        self.raw_model.to(self.device)
        self.raw_model.set_gradient_checkpointing(
            bool(self.train_cfg.gradient_checkpointing)
        )

        self.world_size = max(1, self.dist.world_size)
        self.global_batch_size = self.train_cfg.effective_batch_size
        self.micro_batch_size = self.train_cfg.micro_batch_size
        denom = self.micro_batch_size * self.world_size
        if self.global_batch_size % denom != 0:
            raise ValueError(
                "effective_batch_size must be divisible by micro_batch_size * world_size "
                f"({self.global_batch_size} % {denom} != 0)"
            )
        self.grad_accum_steps = self.global_batch_size // denom

        self.trainable_params = [
            p for p in self.raw_model.parameters() if p.requires_grad
        ]
        self.optimizer = build_optimizer(
            self.raw_model,
            learning_rate=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
            betas=tuple(self.train_cfg.betas),
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            warmup_steps=self.train_cfg.warmup_steps,
            total_steps=self.train_cfg.max_steps,
            min_lr=self.train_cfg.min_lr,
            base_lr=self.train_cfg.learning_rate,
        )
        self.ema = EMA(self.raw_model, decay=self.train_cfg.ema_decay).to(self.device)
        self.model: nn.Module = wrap_ddp(self.raw_model, self.dist)

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.val_loader: DataLoader | None = None
        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.micro_batch_size,
                shuffle=False,
                num_workers=self.train_cfg.num_workers,
                pin_memory=self.device.type == "cuda",
                collate_fn=collate_batch,
                # Dedicated generator so validation loader creation never
                # perturbs the global training RNG state across checkpoint resume.
                generator=torch.Generator().manual_seed(self.train_cfg.seed + 7777),
            )

        self.output_dir = Path(self.train_cfg.output_dir)
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.logs_dir = self.output_dir / "logs"
        self.samples_dir = self.output_dir / "samples"
        for d in (self.checkpoints_dir, self.logs_dir, self.samples_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.metrics = MetricLogger(self.logs_dir / "metrics.jsonl")
        self.sample_fn = sample_fn

        self.step = 0
        self.best_val_loss = math.inf
        self.last_saved_step: int | None = None
        self.warm_start_meta: dict[str, Any] | None = None

        # Resume if requested; warm-start only applies when starting a new run
        # (a valid resume checkpoint takes precedence over init_from).
        path: Path | None = None
        if resume_path is not None:
            path = Path(resume_path)
            if not path.exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {path}")
        elif self.train_cfg.resume:
            path = resolve_resume_path(self.output_dir, self.train_cfg.resume)
            if path is None:
                self.log.warning(
                    "Resume requested ('%s') but no valid checkpoint found; starting fresh.",
                    self.train_cfg.resume,
                )
        if path is not None:
            self._resume_from(path)
        else:
            init_path = init_from if init_from is not None else self.train_cfg.init_from
            if init_path:
                self._warm_start_from(Path(init_path))

        self.log.info(
            "Trainer ready | device=%s precision=%s effective_batch=%d micro_batch=%d "
            "grad_accum=%d world=%d step=%d",
            self.device,
            self.resolved_precision,
            self.global_batch_size,
            self.micro_batch_size,
            self.grad_accum_steps,
            self.world_size,
            self.step,
        )

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------
    def _metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            "resolved_precision": self.resolved_precision,
            "effective_batch_size": self.global_batch_size,
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "world_size": self.world_size,
            "arch_version": self.model_cfg.arch_version,
            "resolution": self.data_cfg.resolution,
            "latent_size": self.model_cfg.latent_size,
            "num_image_tokens": self.model_cfg.num_image_tokens,
        }
        if self.warm_start_meta is not None:
            meta["warm_start"] = self.warm_start_meta
        return meta

    def _checkpoint_rng_state(self) -> dict[str, Any]:
        """Capture this rank's RNG and gather per-rank states for checkpointing.

        Every rank must call this collectively. Rank 0 saves the gathered
        snapshots so each rank can resume its own CPU/CUDA RNG stream.
        """
        local = capture_rng_state(device=self.device)
        ranks = all_gather_object(local, self.dist)
        if len(ranks) <= 1:
            return local
        return {
            "format": "per_rank_v1",
            "world_size": len(ranks),
            "ranks": ranks,
        }

    def _save_full(
        self, path: Path, rng_state: dict[str, Any] | None = None
    ) -> None:
        if rng_state is None:
            rng_state = capture_rng_state(device=self.device)
        save_checkpoint(
            path,
            model=self.raw_model,
            ema=self.ema,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            step=self.step,
            config=self.config.to_dict(),
            metadata=self._metadata(),
            rng_state=rng_state,
        )
        # NOTE: saving best.pt must not mark this step as a periodic/final
        # step save, otherwise the end-of-training save can be skipped.

    def _resume_from(self, path: Path) -> None:
        # Read the checkpoint once: validate architecture compatibility, then
        # reuse the same payload for state restoration to avoid holding two
        # multi-GB copies in host RAM on memory-limited machines.
        payload = read_checkpoint_payload(path)
        ckpt_cfg = payload.get("config")
        if not isinstance(ckpt_cfg, dict) or "model" not in ckpt_cfg:
            raise ValueError(
                "Checkpoint has no model configuration; cannot verify architecture."
            )
        try:
            ckpt_model_cfg = ModelConfig.model_validate(ckpt_cfg["model"])
        except Exception as exc:
            raise ValueError(
                "Checkpoint model configuration is invalid; cannot verify architecture."
            ) from exc
        current_model = self.model_cfg.model_dump(mode="json")
        # Compare parsed configs so older checkpoints that omit newer defaulted
        # fields (arch_version, MoE fields) remain resumable under v1 defaults.
        if ckpt_model_cfg.model_dump(mode="json") != current_model:
            raise ValueError(
                "Checkpoint model configuration does not match current model config. "
                "Refusing to resume into a mismatched architecture."
            )
        payload = load_checkpoint(
            path,
            model=self.raw_model,
            ema=self.ema,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            restore_rng=True,
            payload=payload,
            rng_rank=self.dist.rank,
            rng_device=self.device,
        )
        self.step = int(payload["step"])
        meta = payload.get("metadata") or {}
        if isinstance(meta.get("warm_start"), dict):
            self.warm_start_meta = meta["warm_start"]
        best = meta.get("best_val_loss")
        # A periodic checkpoint is written before validation at the same step;
        # state.json is written afterwards and may hold a newer best value for
        # that exact step. Only trust state.json when it matches this step (or
        # as a fallback when the checkpoint metadata has no best value).
        state = load_state_json(self.checkpoints_dir / "state.json")
        state_best = state.get("best_val_loss")
        raw_state_step = state.get("step")
        try:
            state_step = int(raw_state_step) if raw_state_step is not None else None
        except (TypeError, ValueError):
            state_step = None
        if state_step == self.step and state_best is not None:
            best = state_best
        elif (
            best is None
            and state_best is not None
            and (state_step is None or state_step <= self.step)
        ):
            best = state_best
        self.best_val_loss = float(best) if best is not None else math.inf
        self.last_saved_step = self.step
        self.log.info("Resumed from %s at step %d", path, self.step)

    def _warm_start_from(self, path: Path) -> None:
        info = warm_start_from(path, self.raw_model)
        self.warm_start_meta = info
        start_step = self.train_cfg.warm_start_step
        if start_step is None:
            raw_source_step = info.get("source_step")
            try:
                start_step = int(raw_source_step) if raw_source_step is not None else 0
            except (TypeError, ValueError):
                start_step = 0
        start_step = int(start_step)
        if start_step > self.train_cfg.max_steps:
            raise ValueError(
                f"Warm-start step {start_step} exceeds max_steps "
                f"{self.train_cfg.max_steps}; increase training.max_steps or set "
                "training.warm_start_step explicitly."
            )
        self.step = start_step
        # Recreate EMA from the loaded weights (the original EMA copy was made
        # from random initialization before warm-start loading).
        self.ema = EMA(self.raw_model, decay=self.train_cfg.ema_decay).to(self.device)
        lr = set_scheduler_position(
            self.scheduler,
            self.optimizer,
            self.step,
            warmup_steps=self.train_cfg.warmup_steps,
            total_steps=self.train_cfg.max_steps,
            min_lr=self.train_cfg.min_lr,
            base_lr=self.train_cfg.learning_rate,
        )
        self.log.info(
            "Warm-started from %s (%s weights) at step %d | lr %.2e | loaded %d keys | "
            "new DiT blocks %s, new scene blocks %s",
            path,
            info.get("source_weights"),
            self.step,
            lr,
            int(info.get("loaded_keys", 0)),
            info.get("new_dit_blocks"),
            info.get("new_scene_blocks"),
        )

    def save_checkpoint_now(
        self,
        tag: str | None = None,
        rng_state: dict[str, Any] | None = None,
    ) -> Path:
        """Save a full checkpoint immediately (e.g. final artifact)."""
        name = f"step_{self.step:07d}.pt" if tag is None else tag
        path = self.checkpoints_dir / name
        self._save_full(path, rng_state=rng_state)
        if tag is None:
            self.last_saved_step = self.step
            update_latest_link(self.checkpoints_dir, path)
            prune_step_checkpoints(
                self.checkpoints_dir, self.train_cfg.keep_last_checkpoints
            )
        return path

    # ------------------------------------------------------------------
    # Epoch index schedule (deterministic + resumable across ranks)
    # ------------------------------------------------------------------
    def _local_indices_for_epoch(
        self,
        perm: torch.Tensor,
        epoch: int,
        start_step: int,
        steps_per_epoch: int,
    ) -> list[int]:
        idx: list[int] = []
        rank = self.dist.rank
        world = self.world_size
        micro = self.micro_batch_size
        accum = self.grad_accum_steps
        gbs = self.global_batch_size
        for s in range(start_step, steps_per_epoch):
            base = s * gbs
            for mi in range(accum):
                start = base + (mi * world + rank) * micro
                idx.extend(perm[start : start + micro].tolist())
        return idx

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, stop_at_step: int | None = None) -> dict[str, Any]:
        """Run training until config max_steps or an optional earlier stop step.

        ``stop_at_step`` allows a caller to stop mid-schedule (e.g. session time
        limit) without changing the LR schedule horizon, so a later resume from
        the saved checkpoint reproduces an uninterrupted run exactly.
        """
        cfg = self.train_cfg
        n_train = len(self.train_dataset)
        steps_per_epoch = n_train // self.global_batch_size
        if steps_per_epoch < 1:
            raise ValueError(
                f"Training split has {n_train} samples, smaller than effective batch "
                f"{self.global_batch_size}. Reduce batch size or add data."
            )
        max_steps = cfg.max_steps if stop_at_step is None else min(cfg.max_steps, int(stop_at_step))
        if self.step >= max_steps:
            self.log.info("Already at max_steps=%d; nothing to train.", max_steps)
            self.metrics.close()
            return {"step": self.step, "best_val_loss": self.best_val_loss}

        epoch = self.step // steps_per_epoch
        step_in_epoch = self.step % steps_per_epoch
        self.log.info(
            "Starting training: step %d -> %d (schedule horizon %d) | dataset=%d steps_per_epoch=%d",
            self.step,
            max_steps,
            cfg.max_steps,
            n_train,
            steps_per_epoch,
        )

        try:
            while self.step < max_steps:
                perm = build_epoch_indices(
                    n_train, self.global_batch_size, cfg.seed, epoch
                )
                local_idx = self._local_indices_for_epoch(
                    perm, epoch, step_in_epoch, steps_per_epoch
                )
                subset = Subset(self.train_dataset, local_idx)
                loader = DataLoader(
                    subset,
                    batch_size=self.micro_batch_size,
                    shuffle=False,
                    num_workers=cfg.num_workers,
                    pin_memory=self.device.type == "cuda",
                    drop_last=False,
                    collate_fn=collate_batch,
                    generator=torch.Generator().manual_seed(
                        cfg.seed + epoch * 1009 + 1
                    ),
                )
                it = iter(loader)
                steps_this_epoch = steps_per_epoch - step_in_epoch
                for _ in range(steps_this_epoch):
                    if self.step >= max_steps:
                        break
                    step_t0 = time.time()
                    self.model.train()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss_sum = 0.0
                    aux_loss_sum = 0.0
                    for micro_i in range(self.grad_accum_steps):
                        batch = next(it)
                        x1 = batch["x1"].to(self.device, non_blocking=True)
                        text_emb = batch["text_emb"].to(self.device, non_blocking=True)
                        text_mask = batch["text_mask"].to(self.device, non_blocking=True)
                        scene_tokens = {
                            k: v.to(self.device, non_blocking=True)
                            for k, v in batch["scene"].items()
                        }
                        if x1.shape[0] != self.micro_batch_size:
                            raise RuntimeError(
                                f"Expected microbatch {self.micro_batch_size}, got {x1.shape[0]}"
                            )
                        flow = rectified_flow_batch(
                            x1, time_distribution=cfg.time_distribution
                        )
                        with autocast_context(self.device, self.autocast_dtype):
                            v_pred = self.model(
                                flow["x_t"],
                                flow["t"],
                                text_emb,
                                text_mask,
                                scene_tokens,
                            )
                            flow_loss = rectified_flow_loss(v_pred, flow["v_target"])
                            aux_loss = self.raw_model.last_aux_loss
                            if aux_loss is not None:
                                loss = flow_loss + aux_loss
                                aux_loss_sum += (
                                    float(aux_loss.detach().item()) / self.grad_accum_steps
                                )
                            else:
                                loss = flow_loss
                        loss_scaled = loss / self.grad_accum_steps
                        if self.scaler is not None and self.scaler.is_enabled():
                            self.scaler.scale(loss_scaled).backward()
                        else:
                            loss_scaled.backward()
                        loss_sum += float(flow_loss.detach().item()) / self.grad_accum_steps

                    scaler_active = (
                        self.scaler is not None and self.scaler.is_enabled()
                    )
                    skipped_step = False
                    scale_before = 1.0
                    scale_after = 1.0
                    if scaler_active:
                        self.scaler.unscale_(self.optimizer)
                    if cfg.grad_clip > 0:
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                self.trainable_params, cfg.grad_clip
                            )
                        )
                    else:
                        grad_norm = float("nan")
                    if scaler_active:
                        scale_before = float(self.scaler.get_scale())
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        scale_after = float(self.scaler.get_scale())
                        # GradScaler halves the scale when inf/nan gradients
                        # cause the optimizer step to be skipped. Detect that
                        # via the public scale value so EMA/scheduling/logging
                        # stay consistent on fp16 overflow instead of raising.
                        skipped_step = bool(scale_after < scale_before)
                    else:
                        self.optimizer.step()
                    self.scheduler.step()
                    if not skipped_step:
                        self.ema.update(self.raw_model)
                    self.step += 1
                    lr = float(self.optimizer.param_groups[0]["lr"])
                    step_time = time.time() - step_t0
                    if skipped_step:
                        self.log.warning(
                            "step %d | non-finite gradients: optimizer step skipped "
                            "(GradScaler scale %.1f -> %.1f)",
                            self.step,
                            scale_before,
                            scale_after,
                        )

                    is_main = self.dist.is_main
                    if is_main and (self.step % max(1, cfg.log_every) == 0 or self.step == 1):
                        record = {
                            "type": "train",
                            "step": self.step,
                            "epoch": epoch,
                            "loss": loss_sum,
                            "aux_loss": aux_loss_sum,
                            "total_loss": loss_sum + aux_loss_sum,
                            "grad_norm": grad_norm,
                            "lr": lr,
                            "step_time_s": step_time,
                            "images_processed": self.step * self.global_batch_size,
                            "precision": self.resolved_precision,
                            "skipped_step": skipped_step,
                        }
                        if self.device.type == "cuda":
                            record["gpu_mem"] = gpu_memory_gb(self.device)
                        self.metrics.log(record)
                        self.log.info(
                            "step %d | loss %.4f | grad_norm %.3f | lr %.2e | %.2fs",
                            self.step,
                            loss_sum,
                            grad_norm,
                            lr,
                            step_time,
                        )

                    if cfg.checkpoint_every > 0 and self.step % cfg.checkpoint_every == 0:
                        rng_snapshot = self._checkpoint_rng_state()
                        if is_main:
                            path = self.checkpoints_dir / f"step_{self.step:07d}.pt"
                            self._save_full(path, rng_state=rng_snapshot)
                            update_latest_link(self.checkpoints_dir, path)
                            pruned = prune_step_checkpoints(
                                self.checkpoints_dir, cfg.keep_last_checkpoints
                            )
                            save_state_json(
                                self.checkpoints_dir / "state.json",
                                {
                                    "step": self.step,
                                    "best_val_loss": self.best_val_loss
                                    if math.isfinite(self.best_val_loss)
                                    else None,
                                    "latest_checkpoint": str(path),
                                    "pruned": [str(p) for p in pruned],
                                },
                            )
                            self.metrics.log(
                                {"type": "checkpoint", "step": self.step, "path": str(path)}
                            )
                        self.last_saved_step = self.step
                        barrier(self.dist)

                    if (
                        cfg.validate_every > 0
                        and self.step % cfg.validate_every == 0
                        and self.val_loader is not None
                    ):
                        # Validation uses local generators only, so the RNG
                        # snapshot is identical before/after it; gather now so
                        # all ranks participate in the collective.
                        rng_snapshot = self._checkpoint_rng_state()
                        if is_main:
                            stats = compute_validation_loss(
                                self.ema.ema_model,
                                self.val_loader,
                                device=self.device,
                                autocast_dtype=self.autocast_dtype,
                                time_distribution=cfg.time_distribution,
                                max_batches=cfg.val_batches,
                                seed=cfg.seed + 1234,
                            )
                            self.metrics.log(
                                {
                                    "type": "validation",
                                    "step": self.step,
                                    **stats,
                                }
                            )
                            self.log.info(
                                "step %d | val_loss %.4f (%d samples)",
                                self.step,
                                stats["val_loss"],
                                int(stats["val_samples"]),
                            )
                            if stats["val_loss"] < self.best_val_loss:
                                self.best_val_loss = stats["val_loss"]
                                best_path = self.checkpoints_dir / "best.pt"
                                self._save_full(best_path, rng_state=rng_snapshot)
                                state = load_state_json(self.checkpoints_dir / "state.json")
                                state.update(
                                    {
                                        "step": self.step,
                                        "best_val_loss": self.best_val_loss,
                                    }
                                )
                                save_state_json(
                                    self.checkpoints_dir / "state.json", state
                                )
                                self.metrics.log(
                                    {
                                        "type": "best_checkpoint",
                                        "step": self.step,
                                        "val_loss": self.best_val_loss,
                                    }
                                )
                        barrier(self.dist)

                    # All ranks must enter this block on scheduled sample
                    # steps. Only rank 0 has sample_fn (workers set it to
                    # None), so conditioning the barrier on sample_fn would
                    # deadlock DDP after the first sample.
                    if (
                        cfg.sample_every > 0
                        and self.step % cfg.sample_every == 0
                    ):
                        if is_main and self.sample_fn is not None:
                            try:
                                self.sample_fn(self.step, self.ema.ema_model)
                            except Exception as exc:  # do not kill training on sample failure
                                self.log.error("Sample generation failed at step %d: %s", self.step, exc)
                                self.metrics.log(
                                    {
                                        "type": "sample_error",
                                        "step": self.step,
                                        "error": str(exc),
                                    }
                                )
                        barrier(self.dist)

                if self.step >= max_steps:
                    break
                epoch += 1
                step_in_epoch = 0

            # Save final checkpoint if the last step was not already checkpointed.
            if self.step > 0 and self.last_saved_step != self.step:
                rng_snapshot = self._checkpoint_rng_state()
                if self.dist.is_main:
                    path = self.save_checkpoint_now(rng_state=rng_snapshot)
                    save_state_json(
                        self.checkpoints_dir / "state.json",
                        {
                            "step": self.step,
                            "best_val_loss": self.best_val_loss
                            if math.isfinite(self.best_val_loss)
                            else None,
                            "latest_checkpoint": str(path),
                        },
                    )
                self.last_saved_step = self.step
            barrier(self.dist)
        finally:
            self.metrics.close()

        result = {
            "step": self.step,
            "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            "resolved_precision": self.resolved_precision,
            "images_processed": self.step * self.global_batch_size,
        }
        self.log.info("Training finished: %s", result)
        return result
