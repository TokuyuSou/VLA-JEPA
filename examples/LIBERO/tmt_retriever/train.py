"""Train H=7 TMT and save a train+val action dictionary plus held-out metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.latent_predictor.utils import (
    atomic_torch_save,
    atomic_write_json,
    parameter_report,
    seed_everything,
    setup_logging,
)

from examples.LIBERO.latent_compression import SlotPCAKeyStore

from .config import ModelConfig
from .data import TMTCorpus, TMTSuiteCorpus, load_corpus
from .model import TMTEncoder
from .training import (
    TensorStore,
    n1_candidates,
    offline_ladder,
    retrieval_metrics,
    self_mine_candidates,
    training_loss,
)


def _embedding_metadata(model: TMTEncoder) -> dict[str, np.ndarray]:
    """Shape/fusion metadata used to reject mismatched deployment artifacts."""

    return {
        "embedding_dim": np.asarray(model.embedding_dim, dtype=np.int32),
        "latent_pool_weight": np.asarray(
            model.latent_pool_weight().detach().cpu().item(), dtype=np.float32
        ),
    }


def _task_metadata(model: TMTEncoder, task_id: int) -> dict[str, np.ndarray]:
    """Dictionary metadata needed only by task-conditioned checkpoints."""

    if model.task_embedding is None:
        return {}
    if not 0 <= task_id < model.config.task_count:
        raise ValueError(f"task_id {task_id} is outside the model task vocabulary")
    return {"task_id": np.asarray(task_id, dtype=np.int32)}


def _sample_candidates(
    rng: np.random.RandomState,
    corpus: TMTCorpus,
    anchors: np.ndarray,
    anchor_positions: np.ndarray,
    db_by_task: dict[int, np.ndarray],
    n1: np.ndarray,
    self_mined: np.ndarray,
    hard_count: int,
    random_count: int,
) -> np.ndarray:
    result = np.empty((len(anchors), hard_count + random_count), dtype=np.int64)
    for index, (anchor, position) in enumerate(zip(anchors, anchor_positions)):
        pool = np.unique(np.concatenate([n1[position], self_mined[position]]))
        pool = pool[pool >= 0]
        hard = rng.choice(pool, min(hard_count, len(pool)), replace=False)
        need = hard_count + random_count - len(hard)
        task_rows = db_by_task[int(corpus.task[anchor])]
        valid = task_rows[corpus.episode[task_rows] != corpus.episode[anchor]]
        if not len(valid):
            raise ValueError(f"row {anchor} has no same-task cross-episode candidates")
        random = rng.choice(valid, need, replace=len(valid) < need)
        result[index] = np.concatenate([hard, random])
    return result


def _save_dictionary(
    path: Path,
    model: TMTEncoder,
    store: TensorStore,
    corpus: TMTCorpus,
    rows: np.ndarray,
) -> None:
    model.set_deployment_weight(0.5)
    keys = store.embed(model, rows, key=True)
    np.savez(
        path,
        keys=keys.astype(np.float32),
        values=corpus.target_actions[rows].astype(np.float32),
        episode=corpus.episode[rows],
        frame=corpus.frame[rows],
        source_rows=corpus.source_rows[rows],
        instruction=np.asarray(corpus.metadata["instruction"]),
        deployment_weight=np.float32(0.5),
        **_embedding_metadata(model),
        **_task_metadata(model, 0),
    )


def _save_task_dictionaries(
    output: Path,
    model: TMTEncoder,
    store: TensorStore,
    corpus: TMTSuiteCorpus,
    rows: np.ndarray,
) -> np.ndarray:
    """One deployment dictionary per task (server-compatible fields, task-local ids);
    returns the deployment-weight keys of ``rows`` for the offline ladder."""

    model.set_deployment_weight(0.5)
    keys = store.embed(model, rows, key=True).astype(np.float32)
    for index, part in enumerate(corpus.parts):
        mask = corpus.task[rows] == index
        local = rows[mask] - corpus.row_offsets[index]
        np.savez(
            output / f"dictionary_task{index:02d}.npz",
            keys=keys[mask],
            values=part.target_actions[local].astype(np.float32),
            episode=part.episode[local],
            frame=part.frame[local],
            source_rows=part.source_rows[local],
            instruction=np.asarray(part.metadata["instruction"]),
            deployment_weight=np.float32(0.5),
            **_embedding_metadata(model),
            **_task_metadata(model, index),
        )
    return keys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        nargs="+",
        required=True,
        help="one TMT cache for single-task training, or several for task-partitioned "
        "suite training of a shared encoder",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="stop after this many epochs without val_rmse1 improvement; 0 disables",
    )
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--n1-candidates", type=int, default=16)
    parser.add_argument("--self-candidates", type=int, default=16)
    parser.add_argument("--hard-candidates", type=int, default=16)
    parser.add_argument("--random-candidates", type=int, default=8)
    parser.add_argument("--target-temperature", type=float, default=0.3)
    parser.add_argument("--lambda-idm", type=float, default=0.5)
    parser.add_argument("--lambda-effect", type=float, default=0.5)
    parser.add_argument(
        "--weight-init",
        type=float,
        default=0.15,
        help="initial transformer-branch blend weight in (0, 1); the reference "
        "architecture default is 0.15",
    )
    parser.add_argument(
        "--latent-weight",
        type=float,
        default=0.0,
        help="blend weight in [0, 1] for the current-frame JEPA-latent retrieval "
        "teacher; 0 keeps the reference action-distance target unchanged",
    )
    parser.add_argument("--latent-temperature", type=float, default=0.3)
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="random-projection width of the JEPA-latent teacher embedding",
    )
    parser.add_argument(
        "--latent-aux-weight",
        type=float,
        default=0.0,
        help="Stage-A auxiliary loss weight: trunk latent-query tokens predict the "
        "SlotPCA-compressed current-frame JEPA latent (listwise target unchanged); "
        "0 keeps the reference architecture and training untouched",
    )
    parser.add_argument(
        "--latent-pca",
        type=Path,
        default=None,
        help="SlotPCA key store fitted on training episodes only; "
        "required when --latent-aux-weight > 0 with --latent-target pca",
    )
    parser.add_argument(
        "--latent-target",
        choices=("pca", "raw"),
        default="pca",
        help="Stage-A auxiliary target: 'pca' predicts the SlotPCA-compressed latent "
        "(needs --latent-pca); 'raw' predicts the unit-slot raw VLA latent straight "
        "from the oracle, the linear head acting as a learned rank-d_model decoder",
    )
    parser.add_argument(
        "--latent-input",
        choices=("learned", "initial"),
        default="learned",
        help="latent-query token source: 'learned' keeps free parameters; 'initial' "
        "projects the episode-initial VLA latent (task conditioning, available at "
        "deployment from the first exact decision); usable with any aux weight, "
        "including 0 for conditioning-only training",
    )
    parser.add_argument(
        "--latent-pool-seeds",
        type=int,
        default=0,
        help="learned attention-pooling seeds over latent-query outputs; 0 disables "
        "the branch and preserves the original 256-D embedding",
    )
    parser.add_argument("--latent-pool-dim", type=int, default=64)
    parser.add_argument("--latent-pool-heads", type=int, default=4)
    parser.add_argument("--latent-pool-output-dim", type=int, default=64)
    parser.add_argument("--latent-pool-max-weight", type=float, default=0.2)
    parser.add_argument("--latent-pool-init-weight", type=float, default=0.05)
    parser.add_argument(
        "--task-conditioning",
        action="store_true",
        help="add a shared zero-initialized learned task offset to the [EMB] token "
        "and every latent query; disabled by default for strict compatibility",
    )
    parser.add_argument(
        "--no-previous-observation",
        dest="use_previous_observation",
        action="store_false",
        help="ablate the 7-step-old ('1 chunk ago') observation: the retrieval "
        "trunk drops that image-token block and the IDM auxiliary loss is skipped "
        "(it is defined only across two frames). Default keeps the reference "
        "behavior with the previous observation.",
    )
    parser.add_argument(
        "--row-stride",
        type=int,
        default=1,
        help="keep every Nth row per episode (frame-ordered); feature stores stay "
        "stride-1 so kept rows remain valid. 1 keeps the reference stride-1 grid; "
        "7 mirrors the GR00T reference's coarse grid and cuts epoch cost ~7x",
    )
    parser.add_argument("--max-rows-per-split", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    args = parser.parse_args()
    if args.patience < 0:
        raise ValueError("patience must be non-negative")
    if not 0.0 < args.weight_init < 1.0:
        raise ValueError("weight-init must be in (0, 1)")
    if not 0.0 <= args.latent_weight <= 1.0:
        raise ValueError("latent-weight must be in [0, 1]")
    if args.latent_weight > 0.0 and (args.latent_dim <= 0 or args.latent_temperature <= 0.0):
        raise ValueError("latent-dim and latent-temperature must be positive")
    if args.latent_aux_weight < 0.0:
        raise ValueError("latent-aux-weight must be non-negative")
    if args.latent_aux_weight > 0.0 and args.latent_target == "pca" and args.latent_pca is None:
        raise ValueError("latent-aux-weight > 0 with --latent-target pca requires --latent-pca")
    if args.latent_target == "raw" and args.latent_pca is not None:
        raise ValueError("--latent-target raw does not use --latent-pca")
    if args.latent_pool_seeds < 0:
        raise ValueError("latent-pool-seeds must be non-negative")
    if args.latent_pool_seeds > 0:
        if args.latent_aux_weight == 0.0 and args.latent_input != "initial":
            raise ValueError(
                "latent pooling needs latent-query tokens: enable --latent-aux-weight "
                "or use --latent-input initial"
            )
        if args.latent_pool_dim <= 0 or args.latent_pool_output_dim <= 0:
            raise ValueError("latent pooling dimensions must be positive")
        if args.latent_pool_heads <= 0 or args.latent_pool_dim % args.latent_pool_heads:
            raise ValueError("latent-pool-dim must be divisible by latent-pool-heads")
        if not 0.0 < args.latent_pool_max_weight < 1.0:
            raise ValueError("latent-pool-max-weight must be in (0, 1)")
        if not 0.0 < args.latent_pool_init_weight < args.latent_pool_max_weight:
            raise ValueError(
                "latent-pool-init-weight must be in (0, latent-pool-max-weight)"
            )
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    args.output.mkdir(parents=True)
    logger = setup_logging(args.output / "train.log", False)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    if args.row_stride < 1:
        raise ValueError("row-stride must be at least 1")
    corpus = load_corpus(args.cache, row_stride=args.row_stride)
    suite = isinstance(corpus, TMTSuiteCorpus)
    split, episode_groups = corpus.split(args.seed)
    if suite:
        thin = [task for task, groups in episode_groups.items() if len(groups["train"]) < 2]
        if thin:
            raise ValueError(f"tasks {thin} need >=2 train episodes for candidate sampling")
    rows = {
        name: np.flatnonzero(split == code)
        for code, name in enumerate(("train", "val", "test"))
    }
    if args.max_rows_per_split:

        def truncate(value: np.ndarray) -> np.ndarray:
            if not suite:
                return value[: args.max_rows_per_split]
            # Evenly spaced rows per task so every truncated split still spans
            # several episodes (stride-1 rows are episode-contiguous).
            share = max(1, args.max_rows_per_split // len(corpus.parts))
            chunks = []
            for task in range(len(corpus.parts)):
                task_rows = value[corpus.task[value] == task]
                picked = np.linspace(0, len(task_rows) - 1, min(share, len(task_rows)))
                chunks.append(task_rows[np.unique(picked.astype(np.int64))])
            return np.concatenate(chunks)

        rows = {name: truncate(value) for name, value in rows.items()}
    if any(not len(value) for value in rows.values()):
        raise ValueError("train/val/test rows must all be non-empty")
    stats = corpus.statistics(rows["train"])
    oracle = (corpus.parts[0] if suite else corpus).oracle
    latent_kwargs = (
        {"latent_input": "initial", "latent_input_dim": int(oracle.keys.shape[2])}
        if args.latent_input == "initial"
        else {}
    )
    pool_kwargs = {
        "latent_pool_seeds": args.latent_pool_seeds,
        "latent_pool_dim": args.latent_pool_dim,
        "latent_pool_heads": args.latent_pool_heads,
        "latent_pool_output_dim": args.latent_pool_output_dim,
        "latent_pool_max_weight": args.latent_pool_max_weight,
        "latent_pool_init_weight": args.latent_pool_init_weight,
    }
    task_kwargs = {
        "task_count": len(corpus.parts) if suite else 1
    } if args.task_conditioning else {}
    base_kwargs = {"use_previous_observation": args.use_previous_observation}
    model_kwargs = {
        **latent_kwargs,
        **pool_kwargs,
        **task_kwargs,
        **base_kwargs,
        "weight_init": args.weight_init,
    }
    # Pool-enabled configs are constructed only after the cache/PCA supplies
    # their latent slot count.  The CLI validation above guarantees that one of
    # the latent-token branches below is taken when pooling is enabled.
    config = ModelConfig(weight_init=args.weight_init, **task_kwargs, **base_kwargs)
    latent_slots = None
    if args.latent_aux_weight > 0.0 and args.latent_target == "raw":
        slots, slot_dim = (int(value) for value in oracle.keys.shape[1:])
        config = ModelConfig(latent_tokens=slots, latent_slot_dim=slot_dim, **model_kwargs)
        latent_slots = corpus.latent_slot_targets_raw()
        logger.info(
            "latent aux enabled (raw target): weight=%.3f tokens=%d slot_dim=%d",
            args.latent_aux_weight,
            slots,
            slot_dim,
        )
    elif args.latent_aux_weight > 0.0:
        key_store = SlotPCAKeyStore.load(args.latent_pca)
        slots, slot_dim = key_store.latent_shape
        config = ModelConfig(latent_tokens=slots, latent_slot_dim=slot_dim, **model_kwargs)
        latent_slots = corpus.latent_slot_targets(key_store)
        pca_split = key_store.metadata.get("split_episodes")
        if pca_split and pca_split != episode_groups:
            logger.warning(
                "latent PCA episode split differs from the TMT split: %s vs %s",
                pca_split,
                episode_groups,
            )
        logger.info(
            "latent aux enabled: weight=%.3f tokens=%d slot_dim=%d pca=%s",
            args.latent_aux_weight,
            slots,
            slot_dim,
            Path(args.latent_pca).resolve(),
        )
    elif args.latent_input == "initial":
        # Conditioning-only (aux weight 0): latent-query tokens carry the initial
        # latent; the unused head is sized like the raw target for uniformity.
        slots, slot_dim = (int(value) for value in oracle.keys.shape[1:])
        config = ModelConfig(latent_tokens=slots, latent_slot_dim=slot_dim, **model_kwargs)
    initial_latent = None
    if args.latent_input == "initial":
        initial_latent = corpus.initial_latent_slots()
        logger.info(
            "initial-latent conditioning enabled: episodes=%d input_dim=%d",
            len(initial_latent[0]),
            config.latent_input_dim,
        )
    if config.latent_pool_seeds:
        logger.info(
            "latent pooling enabled: seeds=%d pool_dim=%d output_dim=%d "
            "weight=%.3f (max %.3f) embedding_dim=%d",
            config.latent_pool_seeds,
            config.latent_pool_dim,
            config.latent_pool_output_dim,
            config.latent_pool_init_weight,
            config.latent_pool_max_weight,
            config.embedding_dim,
        )
    if config.task_count:
        logger.info(
            "task conditioning enabled: tasks=%d targets=[EMB]+latent_queries "
            "zero_init=true",
            config.task_count,
        )
    if not config.use_previous_observation:
        logger.info(
            "previous-observation input DISABLED: retrieval trunk drops the "
            "7-step-old frame and the IDM auxiliary loss is skipped"
        )
    model = TMTEncoder(config)
    model.set_normalization(stats)
    model.to(device)
    latent = None
    if args.latent_weight > 0.0:
        latent = corpus.latent_projection(args.latent_dim, args.seed)
        logger.info(
            "latent teacher enabled: weight=%.3f dim=%d temperature=%.3f",
            args.latent_weight,
            args.latent_dim,
            args.latent_temperature,
        )
    store = TensorStore(
        corpus,
        device,
        latent=latent,
        latent_slots=latent_slots,
        initial_latent=initial_latent,
    )
    report = parameter_report(model)

    def _serialize(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            items = [_serialize(item) for item in value]
            return items[0] if len(items) == 1 else items
        return value

    run_config = {k: _serialize(v) for k, v in vars(args).items()}
    atomic_write_json(args.output / "run_config.json", run_config)
    atomic_write_json(args.output / "parameters.json", report)
    resolved_caches = [str(Path(c).resolve()) for c in args.cache]
    atomic_write_json(
        args.output / "dataset_summary.json",
        {
            "cache": resolved_caches if suite else resolved_caches[0],
            "instruction": corpus.metadata["instruction"],
            "horizon": 7,
            "stride": 1,
            "row_stride": args.row_stride,
            "rows": {name: len(value) for name, value in rows.items()},
            "episode_splits": episode_groups,
        },
    )
    logger.info("rows=%s episodes=%s", {k: len(v) for k, v in rows.items()}, episode_groups)
    logger.info("parameters=%s", report)

    database = rows["train"]
    anchors = rows["train"]
    db_by_task = {
        int(task): database[corpus.task[database] == task]
        for task in np.unique(corpus.task[database])
    }
    n1 = n1_candidates(corpus, anchors, database, args.n1_candidates)
    self_mined = np.full((len(anchors), args.self_candidates), -1, dtype=np.int64)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = max(1, len(anchors) // args.batch_size)
    if args.max_train_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_train_steps)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(args.warmup_epochs * steps_per_epoch, total_steps)

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        phase = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * phase))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    rng = np.random.RandomState(args.seed)
    action_std = torch.as_tensor(stats["action_std"], device=device)
    best_rmse, best_epoch, best_state = float("inf"), -1, None
    stale_epochs = 0
    history = []
    started = time.time()

    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(anchors))
        sums: dict[str, float] = {}
        samples = 0
        for start in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            positions = order[start : start + args.batch_size]
            anchor_rows = anchors[positions]
            candidates = _sample_candidates(
                rng,
                corpus,
                anchor_rows,
                positions,
                db_by_task,
                n1,
                self_mined,
                args.hard_candidates,
                args.random_candidates,
            )
            anchor_t = torch.as_tensor(anchor_rows, device=device)
            candidate_t = torch.as_tensor(candidates, device=device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                loss, metrics = training_loss(
                    model,
                    store,
                    anchor_t,
                    candidate_t,
                    action_std,
                    args.target_temperature,
                    args.lambda_idm,
                    args.lambda_effect,
                    latent_weight=args.latent_weight,
                    latent_temperature=args.latent_temperature,
                    lambda_latent=args.latent_aux_weight,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            scheduler.step()
            for name, value in metrics.items():
                sums[name] = sums.get(name, 0.0) + value * len(anchor_rows)
            samples += len(anchor_rows)

        train_keys = store.embed(model, database, key=True)
        val_query = store.embed(model, rows["val"], key=False)
        val_breakdown = None
        if suite:
            validation, val_breakdown = retrieval_metrics(
                val_query,
                train_keys,
                corpus.target_actions[rows["val"]],
                corpus.target_actions[database],
                stats["action_std"],
                query_task=corpus.task[rows["val"]],
                key_task=corpus.task[database],
            )
        else:
            validation = retrieval_metrics(
                val_query,
                train_keys,
                corpus.target_actions[rows["val"]],
                corpus.target_actions[database],
                stats["action_std"],
            )
        record = {
            "epoch": epoch,
            **{name: value / samples for name, value in sums.items()},
            "val_rmse1": validation["rmse1"],
            "val_rmse5": validation["rmse5"],
            "weight": float(torch.sigmoid(model.weight_logit.detach())),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        if model.latent_pool is not None:
            record["latent_pool_weight"] = (
                model.latent_pool_weight().detach().cpu().item()
            )
        history.append(record)
        metrics_text = " ".join(
            f"{name}={value:.4f}"
            for name, value in record.items()
            if name != "epoch"
        )
        logger.info("epoch=%03d %s", epoch, metrics_text)
        if val_breakdown is not None:
            worst = max(val_breakdown, key=lambda task: val_breakdown[task]["rmse1"])
            logger.info(
                "        worst task=%02d val_rmse1=%.4f", worst, val_breakdown[worst]["rmse1"]
            )
            if epoch % 10 == 0 or epoch == args.epochs - 1:
                for task in sorted(
                    val_breakdown, key=lambda task: -val_breakdown[task]["rmse1"]
                ):
                    logger.info(
                        "        task=%02d val_rmse1=%.4f val_rmse5=%.4f",
                        task,
                        val_breakdown[task]["rmse1"],
                        val_breakdown[task]["rmse5"],
                    )
        if record["val_rmse1"] < best_rmse:
            best_rmse = record["val_rmse1"]
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1

        anchor_query = store.embed(model, anchors, key=False)
        self_mined = self_mine_candidates(
            corpus, anchors, database, anchor_query, train_keys, args.self_candidates
        )

        if args.patience and stale_epochs >= args.patience:
            logger.info(
                "early stopping: no val_rmse1 improvement for %d epochs (best_epoch=%d)",
                stale_epochs,
                best_epoch,
            )
            break

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    checkpoint = {
        "schema_version": 1,
        "purpose": "vla_jepa_tmt_h7_retriever",
        "model_config": config.to_dict(),
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_rmse1": best_rmse,
        "normalization": {k: v.tolist() for k, v in stats.items()},
        "cache": resolved_caches if suite else resolved_caches[0],
        "instruction": corpus.metadata["instruction"],
        "episode_splits": episode_groups,
        "run_config": run_config,
        "history": history,
    }
    atomic_torch_save(args.output / "model_best.pt", checkpoint)
    dictionary_rows = np.concatenate([rows["train"], rows["val"]])
    if suite:
        dictionary_keys = _save_task_dictionaries(
            args.output, model, store, corpus, dictionary_rows
        )
    else:
        _save_dictionary(args.output / "dictionary.npz", model, store, corpus, dictionary_rows)
        dictionary_keys = np.load(args.output / "dictionary.npz", allow_pickle=False)["keys"]

    test_query = store.embed(model, rows["test"], key=False)
    test = offline_ladder(
        corpus,
        rows["test"],
        dictionary_rows,
        test_query,
        dictionary_keys,
        stats["action_std"],
        task_masked=suite,
    )
    test_per_task = test.pop("per_task", None)
    summary = {
        "best_epoch": best_epoch,
        "best_val_rmse1": best_rmse,
        "epochs_completed": len(history),
        "early_stopped": len(history) < args.epochs,
        "patience": args.patience,
        "test": test,
        "rows": {name: len(value) for name, value in rows.items()},
        "dictionary_rows": len(dictionary_rows),
        "elapsed_seconds": time.time() - started,
        "parameters": report,
    }
    if model.latent_pool is not None:
        summary["embedding_dim"] = model.embedding_dim
        summary["latent_pool_weight"] = (
            model.latent_pool_weight().detach().cpu().item()
        )
    if suite:
        summary["tasks"] = len(corpus.parts)
        summary["test_per_task"] = test_per_task
    atomic_write_json(args.output / "summary.json", summary)
    atomic_write_json(args.output / "history.json", history)
    with (args.output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    logger.info("complete: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
