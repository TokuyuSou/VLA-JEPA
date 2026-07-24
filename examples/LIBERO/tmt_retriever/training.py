"""Training and retrieval metrics shared by the TMT CLI and verification."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import TMTCorpus


def model_task_ids(task: np.ndarray) -> np.ndarray:
    """Map corpus task labels to artifact-local model IDs."""

    task = np.asarray(task, dtype=np.int64)
    unique_tasks = np.unique(task)
    if len(unique_tasks) == 1:
        return np.zeros_like(task)
    expected = np.arange(len(unique_tasks), dtype=np.int64)
    if not np.array_equal(unique_tasks, expected):
        raise ValueError(
            "multi-task model IDs must be contiguous cache-order IDs, "
            f"got {unique_tasks.tolist()}"
        )
    return task


class TensorStore:
    def __init__(
        self,
        corpus: TMTCorpus,
        device: torch.device,
        latent: np.ndarray | None = None,
        latent_slots: np.ndarray | None = None,
        initial_latent: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.image = torch.as_tensor(
            np.array(corpus.features.visual_tokens, copy=True),
            dtype=torch.float16,
            device=device,
        )
        self.current = torch.as_tensor(corpus.current_feature, device=device)
        self.previous = torch.as_tensor(corpus.previous_feature, device=device)
        self.actions = torch.as_tensor(corpus.previous_actions, device=device)
        self.targets = torch.as_tensor(corpus.target_actions, device=device)
        self.proprio = torch.as_tensor(corpus.proprio, device=device)
        # Model task IDs are local to the training artifact. A single cache can
        # retain a non-zero canonical LIBERO task number, while TMTSuiteCorpus
        # deliberately remaps cache order to contiguous 0..N-1. Keep the corpus
        # column untouched for candidate masking, but normalize the model input.
        model_task = model_task_ids(corpus.task)
        self.task = torch.as_tensor(model_task, dtype=torch.long, device=device)
        self.effect_scene = torch.as_tensor(
            corpus.effect_scene(np.arange(len(corpus.source_rows))),
            dtype=torch.float16,
            device=device,
        )
        self.effect_proprio = torch.as_tensor(corpus.delta_proprio, device=device)
        # Optional compact JEPA-latent embedding, one unit-norm row per corpus
        # row, used only as a retrieval teacher during training.
        self.latent = (
            torch.as_tensor(latent, dtype=torch.float32, device=device)
            if latent is not None
            else None
        )
        # Optional unit-slot compressed JEPA latents [rows, slots, slot_dim],
        # the regression target of the Stage-A latent auxiliary head.
        self.latent_slots = (
            torch.as_tensor(latent_slots, dtype=torch.float16, device=device)
            if latent_slots is not None
            else None
        )
        # Optional episode-initial unit-slot latents ([episodes, slots, dim] plus a
        # per-row episode ordinal), the conditioning input of latent_input="initial".
        if initial_latent is not None:
            slots, row_index = initial_latent
            self.initial_slots = torch.as_tensor(
                slots, dtype=torch.float16, device=device
            )
            self.initial_index = torch.as_tensor(row_index, device=device)
        else:
            self.initial_slots = None
            self.initial_index = None
        self.device = device

    def args(self, rows: torch.Tensor, key: bool) -> dict[str, torch.Tensor]:
        result = {
            "image_current": self.image[self.current[rows]].float(),
            "image_previous": self.image[self.previous[rows]].float(),
            "previous_actions": self.actions[rows],
            "current_proprio": self.proprio[rows],
            "task_id": self.task[rows],
        }
        if key:
            result.update(
                {
                    "effect_scene": self.effect_scene[rows].float(),
                    "effect_proprio": self.effect_proprio[rows],
                }
            )
        initial = self.initial(rows)
        if initial is not None:
            result["initial_latent"] = initial
        return result

    def initial(self, rows: torch.Tensor) -> torch.Tensor | None:
        """Episode-initial latent conditioning for ``rows`` (None when disabled)."""

        if self.initial_slots is None:
            return None
        return self.initial_slots[self.initial_index[rows]].float()

    @torch.inference_mode()
    def embed(self, model, rows: np.ndarray, key: bool, batch_size: int = 256) -> np.ndarray:
        model.eval()
        output = []
        for start in range(0, len(rows), batch_size):
            index = torch.as_tensor(rows[start : start + batch_size], device=self.device)
            embedding, _ = model.embed(**self.args(index, key))
            output.append(embedding.float().cpu())
        return torch.cat(output).numpy()


def exclusion_mask(corpus: TMTCorpus, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """True where a (left, right) pair is invalid: same episode or different task."""

    return (corpus.episode[left, None] == corpus.episode[None, right]) | (
        corpus.task[left, None] != corpus.task[None, right]
    )


def _blocked_topk(
    corpus: TMTCorpus,
    anchors: np.ndarray,
    database: np.ndarray,
    count: int,
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """Nearest database rows per anchor from (left, right) features, one task at a time.

    Equivalent to one anchors-x-database cdist under ``exclusion_mask`` (cross-task
    pairs are excluded anyway), but never materializes the full suite-size matrix.
    """

    result = np.full((len(anchors), count), -1, dtype=np.int64)
    for task in np.unique(corpus.task[anchors]):
        anchor_index = np.flatnonzero(corpus.task[anchors] == task)
        block = database[corpus.task[database] == task]
        if not len(block):
            continue
        distance = torch.cdist(
            torch.from_numpy(left[anchors[anchor_index]]), torch.from_numpy(right[block])
        )
        distance.masked_fill_(
            torch.from_numpy(exclusion_mask(corpus, anchors[anchor_index], block)),
            float("inf"),
        )
        values, positions = distance.topk(min(count, len(block)), largest=False)
        selected = block[positions.numpy()]
        selected[~torch.isfinite(values).numpy()] = -1
        result[anchor_index, : selected.shape[1]] = selected
    return result


def n1_candidates(
    corpus: TMTCorpus,
    anchors: np.ndarray,
    database: np.ndarray,
    count: int,
) -> np.ndarray:
    raw = np.concatenate(
        [corpus.proprio, corpus.previous_actions.reshape(len(corpus.source_rows), -1)], axis=1
    )
    mean = raw[database].mean(0)
    std = np.maximum(raw[database].std(0), 1e-6)
    normalized = (raw - mean) / std
    return _blocked_topk(corpus, anchors, database, count, normalized, normalized)


def self_mine_candidates(
    corpus: TMTCorpus,
    anchors: np.ndarray,
    database: np.ndarray,
    anchor_embedding: np.ndarray,
    key_embedding: np.ndarray,
    count: int,
) -> np.ndarray:
    """Embedding-space nearest same-task, cross-episode database rows per anchor."""

    left = np.empty((len(corpus.source_rows), anchor_embedding.shape[1]), dtype=np.float32)
    right = np.empty_like(left)
    left[anchors] = anchor_embedding
    right[database] = key_embedding
    return _blocked_topk(corpus, anchors, database, count, left, right)


def retrieval_metrics(
    query: np.ndarray,
    keys: np.ndarray,
    query_actions: np.ndarray,
    values: np.ndarray,
    action_std: np.ndarray,
    query_task: np.ndarray | None = None,
    key_task: np.ndarray | None = None,
) -> dict[str, float] | tuple[dict[str, float], dict[int, dict[str, float]]]:
    """Top-1/5 retrieval RMSE; with task arrays, retrieval is task-masked to match
    deployment and a per-task breakdown is returned alongside the means."""

    distance = torch.cdist(torch.from_numpy(query), torch.from_numpy(keys))
    if query_task is not None:
        distance.masked_fill_(
            torch.from_numpy(query_task[:, None] != key_task[None, :]), float("inf")
        )
    nearest = distance.topk(min(5, len(keys)), largest=False).indices.numpy()
    top1_actions = values[nearest[:, 0]]
    top5_actions = values[nearest[:, :5]].mean(1)

    def zrmse(predicted: np.ndarray) -> np.ndarray:
        return np.sqrt(
            (((predicted - query_actions) / action_std) ** 2).mean(axis=(1, 2))
        )

    rmse1, rmse5 = zrmse(top1_actions), zrmse(top5_actions)
    result = {"rmse1": float(rmse1.mean()), "rmse5": float(rmse5.mean())}
    if query_task is None:
        return result
    breakdown = {
        int(task): {
            "rmse1": float(rmse1[query_task == task].mean()),
            "rmse5": float(rmse5[query_task == task].mean()),
        }
        for task in np.unique(query_task)
    }
    return result, breakdown


def offline_ladder(
    corpus: TMTCorpus,
    query_rows: np.ndarray,
    dictionary_rows: np.ndarray,
    query_embedding: np.ndarray,
    key_embedding: np.ndarray,
    action_std: np.ndarray,
    seed: int = 0,
    task_masked: bool = False,
) -> dict[str, float]:
    """Random/state/TMT/oracle action retrieval on held-out episodes.

    With ``task_masked`` every rung (random draw, TMT retrieval, oracle minimum)
    is restricted to the query's own task, matching per-task deployment
    dictionaries, and a ``per_task`` breakdown is added to the result.
    """

    query_actions = corpus.target_actions[query_rows]
    values = corpus.target_actions[dictionary_rows]
    scale = np.tile(action_std, query_actions.shape[1]).astype(np.float32)
    action_distance = torch.cdist(
        torch.from_numpy(query_actions.reshape(len(query_rows), -1) / scale),
        torch.from_numpy(values.reshape(len(dictionary_rows), -1) / scale),
    ).numpy() / np.sqrt(query_actions.shape[1] * query_actions.shape[2])
    embedding_distance = torch.cdist(
        torch.from_numpy(query_embedding), torch.from_numpy(key_embedding)
    )
    diff_task = None
    if task_masked:
        diff_task = (
            corpus.task[query_rows][:, None] != corpus.task[dictionary_rows][None, :]
        )
        embedding_distance.masked_fill_(torch.from_numpy(diff_task), float("inf"))
    embedding_order = embedding_distance.topk(
        min(5, len(dictionary_rows)), largest=False
    ).indices.numpy()
    tmt1 = action_distance[np.arange(len(query_rows)), embedding_order[:, 0]]
    tmt5_actions = values[embedding_order[:, :5]].mean(1)
    tmt5 = np.sqrt(
        (((tmt5_actions - query_actions) / action_std) ** 2).mean(axis=(1, 2))
    )
    state_rows = n1_candidates(corpus, query_rows, dictionary_rows, 1)[:, 0]
    dictionary_position = {int(row): index for index, row in enumerate(dictionary_rows)}
    state_columns = np.asarray([dictionary_position[int(row)] for row in state_rows])
    state = action_distance[np.arange(len(query_rows)), state_columns]
    rng = np.random.RandomState(seed)
    if not task_masked:
        random = action_distance[
            np.arange(len(query_rows)), rng.randint(0, len(dictionary_rows), len(query_rows))
        ]
        oracle = action_distance.min(1)
    else:
        columns_by_task = {
            int(task): np.flatnonzero(corpus.task[dictionary_rows] == task)
            for task in np.unique(corpus.task[dictionary_rows])
        }
        random_columns = np.asarray(
            [
                columns_by_task[int(task)][rng.randint(len(columns_by_task[int(task)]))]
                for task in corpus.task[query_rows]
            ]
        )
        random = action_distance[np.arange(len(query_rows)), random_columns]
        oracle = np.where(diff_task, np.inf, action_distance).min(1)
    rungs = {
        "random_rmse1": random,
        "state_rmse1": state,
        "tmt_rmse1": tmt1,
        "tmt_rmse5": tmt5,
        "oracle_rmse1": oracle,
    }
    result = {name: float(value.mean()) for name, value in rungs.items()}
    result["tmt_oracle_gap"] = float(tmt1.mean() - oracle.mean())
    if task_masked:
        result["per_task"] = {
            int(task): {
                name: float(value[corpus.task[query_rows] == task].mean())
                for name, value in rungs.items()
            }
            for task in np.unique(corpus.task[query_rows])
        }
    return result


def training_loss(
    model,
    store: TensorStore,
    anchors: torch.Tensor,
    candidates: torch.Tensor,
    action_std: torch.Tensor,
    temperature: float,
    lambda_idm: float,
    lambda_effect: float,
    latent_weight: float = 0.0,
    latent_temperature: float = 0.3,
    lambda_latent: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    unique, inverse = torch.unique(candidates, sorted=True, return_inverse=True)
    query, hidden, latent_prediction = model.embed_with_latent(
        **store.args(anchors, key=False)
    )
    unique_keys, _ = model.embed(**store.args(unique, key=True))
    keys = unique_keys[inverse].view(len(anchors), candidates.shape[1], -1)
    scores = model.scores(query, keys)
    error = (store.targets[candidates] - store.targets[anchors, None]) / action_std
    distance = torch.sqrt(error.square().mean(dim=(-1, -2)))
    target = torch.softmax(-distance / temperature, dim=1)
    if latent_weight > 0.0:
        # Blend in a teacher whose candidate ranking is defined by current-frame
        # JEPA-latent similarity: distil the rich latent-space neighbourhood into
        # the compact retrieval key without enlarging the deployed dictionary.
        if store.latent is None:
            raise ValueError("latent_weight > 0 needs a TensorStore built with latent projections")
        latent_similarity = torch.einsum(
            "bd,bcd->bc", store.latent[anchors], store.latent[candidates]
        )
        latent_target = torch.softmax(latent_similarity / latent_temperature, dim=1)
        target = (1.0 - latent_weight) * target + latent_weight * latent_target
    listwise = -(target * torch.log_softmax(scores, dim=1)).sum(1).mean()
    # IDM is an inverse-dynamics auxiliary defined only across the (previous,
    # current) frame pair. When the model ablates the previous observation the
    # term is undefined, so it is dropped (logged as 0.0) and the retriever
    # trains on listwise + effect alone.
    if model.config.use_previous_observation:
        idm_prediction = model.idm(
            store.image[store.current[anchors]].float(),
            store.image[store.previous[anchors]].float(),
            initial_latent=store.initial(anchors),
            task_id=store.task[anchors],
        )
        idm_target = (
            (store.actions[anchors] - model.action_mean) / model.action_std
        ).flatten(1)
        idm = F.mse_loss(idm_prediction, idm_target)
    else:
        idm = query.new_zeros(())
    effect_target = (
        store.effect_proprio[anchors] - model.delta_proprio_mean
    ) / model.delta_proprio_std
    effect = F.mse_loss(model.predict_effect(hidden), effect_target)
    loss = listwise + lambda_idm * idm + lambda_effect * effect
    metrics = {
        "loss": float(loss.detach()),
        "listwise": float(listwise.detach()),
        "idm": float(idm.detach()),
        "effect": float(effect.detach()),
    }
    if lambda_latent > 0.0:
        # Stage A: mean per-slot cosine distance to the compressed exact latent.
        # This shapes trunk features only; the listwise target stays purely
        # action-metric, unlike the latent_weight teacher blend above.
        if store.latent_slots is None or latent_prediction is None:
            raise ValueError(
                "lambda_latent > 0 needs latent_slots targets and latent_tokens > 0"
            )
        latent_target = store.latent_slots[anchors].float()
        latent_aux = 1.0 - (latent_prediction * latent_target).sum(-1).mean()
        loss = loss + lambda_latent * latent_aux
        metrics["latent_aux"] = float(latent_aux.detach())
        metrics["loss"] = float(loss.detach())
    return loss, metrics
