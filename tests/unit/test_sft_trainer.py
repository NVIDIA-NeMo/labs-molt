# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import math
import sys
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from molt.datasets import SFTDataset
from molt.trainer.sft_trainer import SFTTrainer
from molt.utils.distributed_sampler import DistributedSampler


class _Strategy:
    def __init__(self):
        self.args = SimpleNamespace(
            model=SimpleNamespace(aux_loss_coef=0.0),
            logger=SimpleNamespace(
                wandb=SimpleNamespace(key=None, org=None, project=None, group=None, run_name="test"),
                tensorboard_dir=None,
            ),
        )
        self.cp_size = 1
        self.dp_size = 1

    def is_rank_0(self):
        return True

    def global_token_count(self, mask):
        return mask.sum()

    def all_reduce(self, data, op="mean"):
        return data

    def backward(self, *args, **kwargs):
        raise AssertionError("eval microbatch path must not run backward")

    def optimizer_step(self, *args, **kwargs):
        raise AssertionError("eval microbatch path must not step the optimizer")

    def get_grad_norm(self, model):
        return 0.0


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(()))
        self.seen_mm_inputs = None
        self.seen_cp_context_stack = "unset"
        self.cp_context_closed = False

    def forward(
        self,
        input_ids,
        attention_mask=None,
        cp_context_stack=None,
        return_entropy=False,
        **mm_inputs,
    ):
        # Mirror Actor.forward's signature: cp_context_stack is a named param, so
        # it must not leak into mm_inputs.
        self.seen_mm_inputs = mm_inputs
        self.seen_cp_context_stack = cp_context_stack
        if cp_context_stack is not None:
            # Stand in for the CP train context the real Actor parks here; the
            # trainer must close it (after backward) to fire this callback.
            cp_context_stack.callback(lambda: setattr(self, "cp_context_closed", True))
        log_probs = self.param + torch.zeros(input_ids.shape[0], input_ids.shape[1] - 1, device=input_ids.device)
        # Single named output dict (matches the real Actor.forward).
        return {"log_probs": log_probs}


class _TrainStrategy(_Strategy):
    """Strategy that permits backward/optimizer_step and records the CP loss scale."""

    def __init__(self, cp_size=1):
        super().__init__()
        self.cp_size = cp_size
        self.dp_size = 1
        self.dp_cp_size = cp_size
        self.backward_calls = 0
        self.optimizer_steps = 0

    def backward(self, loss, model, optimizer, **kwargs):
        self.backward_calls += 1
        loss.backward()

    def optimizer_step(self, optimizer, model, scheduler, **kwargs):
        self.optimizer_steps += 1


def _make_trainer(model=None, strategy=None):
    strategy = strategy or _Strategy()
    model = model or _Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    return SFTTrainer(
        model=model,
        strategy=strategy,
        optim=optimizer,
        train_dataloader=[],
        eval_dataloader=None,
        scheduler=scheduler,
    )


@pytest.mark.parametrize("rows, ranks", [(3, 2), (1, 4), (4, 2), (5, 3), (7, 4)])
def test_eval_sampler_marks_the_rows_it_repeats(rows, ranks):
    """With drop_last off the sampler repeats rows until every rank has as many: each row comes
    out unmarked exactly once over the ranks, and every other copy is marked as a repeat."""
    per_rank = [
        list(DistributedSampler(range(rows), num_replicas=ranks, rank=rank, shuffle=True, mark_repeats=True))
        for rank in range(ranks)
    ]
    assert {len(pairs) for pairs in per_rank} == {math.ceil(rows / ranks)}
    assert sorted(index for pairs in per_rank for index, is_repeat in pairs if not is_repeat) == list(range(rows))


def test_sft_dataset_gives_a_repeated_row_no_loss_tokens():
    dataset = object.__new__(SFTDataset)
    dataset.rows = [{"conversation": json.dumps([5, 6]), "images": None}]
    dataset.text_tokenizer = SimpleNamespace(apply_chat_template=lambda reply, **kwargs: reply)
    dataset._tokenize = lambda reply, images: ([10, *reply, 11], None, 16)
    dataset.reply_open, dataset.reply_close, dataset.supervise_close = [10], 11, False
    dataset.max_length, dataset.train_on_last_turn_only = 16, False

    ids, _, loss_mask, _ = dataset[0]
    repeat_ids, _, repeat_loss_mask, _ = dataset[(0, True)]

    assert loss_mask.sum() == 2
    assert torch.equal(repeat_ids, ids) and repeat_loss_mask.sum() == 0
    assert torch.equal(dataset[(0, False)][2], loss_mask)


def test_sft_eval_microbatch_path_preserves_loss_mask_and_mm_inputs():
    model = _Model()
    trainer = _make_trainer(model)

    batch = (
        torch.tensor([[1, 2, 3, 4]]),
        torch.ones(1, 4, dtype=torch.long),
        torch.tensor([[0.0, 1.0, 1.0, 0.0]]),
        {"pixel_values": torch.ones(1, 3)},
    )

    prepared, batch_num_tokens = trainer._prepare_accum_window([batch], torch.device("cpu"))
    inputs, attention_mask, shifted_loss_mask, mm_inputs = prepared[0]

    torch.testing.assert_close(inputs, torch.tensor([[1, 2, 3, 4]]))
    torch.testing.assert_close(attention_mask, torch.ones(1, 4, dtype=torch.long))
    torch.testing.assert_close(shifted_loss_mask, torch.tensor([[0.0, 1.0, 1.0]]))
    torch.testing.assert_close(batch_num_tokens, torch.tensor(2.0))
    assert "pixel_values" in mm_inputs

    logs, loss = trainer._run_microbatch(prepared[0], batch_num_tokens, accum_steps=1, backward=False)

    assert loss == 0.0
    assert logs == {"sft_loss": 0.0}
    assert "pixel_values" in model.seen_mm_inputs
    # cp_context_stack is a named Actor arg, so it must not leak into mm_inputs.
    assert "cp_context_stack" not in model.seen_mm_inputs


def _single_batch():
    return (
        torch.tensor([[1, 2, 3, 4]]),
        torch.ones(1, 4, dtype=torch.long),
        torch.tensor([[0.0, 1.0, 1.0, 0.0]]),
        {},
    )


def test_sft_noncp_microbatch_passes_no_cp_context():
    model = _Model()
    trainer = _make_trainer(model, _TrainStrategy(cp_size=1))

    prepared, batch_num_tokens = trainer._prepare_accum_window([_single_batch()], torch.device("cpu"))
    # Unified prepared format is always a tuple now (no dict CP branch).
    assert isinstance(prepared[0], tuple)
    trainer._run_microbatch(prepared[0], batch_num_tokens, accum_steps=1, backward=True)

    assert model.seen_cp_context_stack is None


def test_sft_cp_microbatch_delegates_to_actor_and_closes_context():
    # CP is owned by the Actor: the trainer must pass a real ExitStack (so the
    # Actor can park its CP train context on it) and close it after backward.
    model = _Model()
    strategy = _TrainStrategy(cp_size=2)
    trainer = _make_trainer(model, strategy)

    prepared, _ = trainer._prepare_accum_window([_single_batch()], torch.device("cpu"))
    # No trainer-side CP padding/sharding anymore: the dense sequence flows to the Actor.
    inputs, _, shifted_loss_mask, _ = prepared[0]
    assert inputs.shape[1] == 4
    assert shifted_loss_mask.shape[1] == 3

    trainer._run_microbatch(prepared[0], torch.tensor(2.0), accum_steps=1, backward=True)

    assert isinstance(model.seen_cp_context_stack, ExitStack)
    assert model.cp_context_closed is True  # closed after backward
    assert strategy.backward_calls == 1
    assert strategy.optimizer_steps == 1


@pytest.mark.parametrize("stage", ["forward", "loss"])
def test_sft_closes_cp_context_on_microbatch_error(stage):
    trainer = _make_trainer(strategy=_TrainStrategy(cp_size=2))
    prepared, batch_num_tokens = trainer._prepare_accum_window([_single_batch()], torch.device("cpu"))

    def fail(*args):
        raise RuntimeError("microbatch failed")

    module = trainer.model if stage == "forward" else trainer.loss_fn
    module.register_forward_hook(fail)
    with pytest.raises(RuntimeError, match="microbatch failed"):
        trainer._run_microbatch(prepared[0], batch_num_tokens, accum_steps=1)

    assert trainer.model.cp_context_closed
    assert trainer.strategy.backward_calls == trainer.strategy.optimizer_steps == 0


def test_sft_cp_loss_value_scale_uses_dp_size_not_dp_cp():
    # The loss-VALUE scale passed to the loss fn must be dp_size (CP ranks share
    # the sample and each computes the full gathered loss), NOT dp_cp_size — so
    # the reported/logged loss (all_reduce-mean over the world) stays the true
    # global token-mean. The CP *gradient* compensation for FSDP averaging over
    # the extra dp_cp dim is applied separately in FsdpStrategy.backward
    # (loss *= cp_size); see test_backward_applies_cp_size_grad_compensation.
    model = _Model()
    strategy = _TrainStrategy(cp_size=2)  # dp_size=1, dp_cp_size=2
    trainer = _make_trainer(model, strategy)

    captured = {}
    real_loss_fn = trainer.loss_fn

    def _recording_loss_fn(*args, **kwargs):
        captured.update(kwargs)
        return real_loss_fn(*args, **kwargs)

    trainer.loss_fn = _recording_loss_fn

    prepared, batch_num_tokens = trainer._prepare_accum_window([_single_batch()], torch.device("cpu"))
    trainer._run_microbatch(prepared[0], batch_num_tokens, accum_steps=1, backward=True)

    assert captured["dp_size"] == strategy.dp_size == 1


def _bare_strategy(cp_size, accumulated_gradient=1):
    # Build an FsdpStrategy without the full distributed bring-up: only the
    # attributes FsdpStrategy.backward touches are needed.
    from molt.trainer.fsdp.strategy import FsdpStrategy

    strat = FsdpStrategy.__new__(FsdpStrategy)
    strat.cp_size = cp_size
    strat.accumulated_gradient = accumulated_gradient
    strat.dp_size = 1
    strat.dp_cp_size = cp_size
    strat.moe_mesh = None
    return strat


def test_backward_does_not_scale_main_loss_by_cp_size():
    # The CP gradient factor comes from the sharder's gather_token_tensor, whose
    # differentiable all-gather SUMS grads across CP (local grad = cp_size× the
    # replicated-loss grad); that cancels FSDP's mean over dp_cp. So backward()
    # must NOT itself multiply the main loss by cp_size — a plain leaf param's
    # grad is cp_size-invariant. (The ungathered MoE aux loss keeps its cp factor
    # via main_loss_backward_scale, exercised only when moe_mesh is set.)
    model = torch.nn.Linear(1, 1)

    for cp_size in (1, 2, 4):
        strat = _bare_strategy(cp_size)
        w = torch.tensor([1.0], requires_grad=True)
        loss = (w * 3.0).sum()
        strat.backward(loss, model, optimizer=None)
        assert w.grad.item() == 3.0, f"cp_size={cp_size}: {w.grad.item()} != 3.0 (no cp scaling)"


def test_backward_divides_main_loss_by_accumulated_gradient():
    # Gradient accumulation still averages the per-microbatch loss over the window;
    # cp_size does not enter (see above). w.grad = 3 / accum, not 3 * cp_size / accum.
    model = torch.nn.Linear(1, 1)
    strat = _bare_strategy(cp_size=2, accumulated_gradient=4)
    w = torch.tensor([1.0], requires_grad=True)
    loss = (w * 3.0).sum()
    strat.backward(loss, model, optimizer=None)
    assert w.grad.item() == 3.0 / 4


def test_optimizer_step_skips_the_update_when_the_gradient_norm_is_not_finite(capsys):
    # The plain optimizer and the CPU-offloaded one.
    cpu_offloader = SimpleNamespace(step=lambda optimizer, params: optimizer.step())
    for offloader in (None, cpu_offloader):
        model = torch.nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        before = model.weight.detach().clone()
        model.weight.grad = torch.tensor([[float("nan"), 1.0]])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        strat = _bare_strategy(cp_size=1)
        strat.max_norm, strat._max_norm_by_optimizer = 1.0, {}
        strat.device_mesh, strat._optimizer_offloader = None, offloader

        strat.optimizer_step(optimizer, model, scheduler, name="actor", accumulate=False)

        assert math.isnan(strat.get_grad_norm(model))
        torch.testing.assert_close(model.weight, before)  # no NaN written into the weights
        assert scheduler.last_epoch == 1 and model.weight.grad is None  # the schedule still advances
    assert capsys.readouterr().out.count("[actor] gradient norm is nan") == 2


def test_optimizer_step_synchronizes_tp_replica_gradients_once_per_update_before_the_clip(monkeypatch):
    """AutoModel leaves the gradients of TP-replicated parameters to the training loop (Qwen3's q_norm
    and k_norm hold one partial gradient per TP rank): one sync per optimizer update, after the
    accumulation window and before the norm and the clip, as in AutoModel's train_ft."""
    import nemo_automodel.components.distributed.tp_replicas as tp_replicas
    import nemo_automodel.components.training.utils as training_utils

    calls = []
    monkeypatch.setattr(
        tp_replicas, "synchronize_tp_replica_gradients", lambda parts, mesh: calls.append(("sync", parts, mesh))
    )
    monkeypatch.setattr(
        training_utils, "scale_grads_and_clip_grad_norm", lambda *args, **kwargs: calls.append(("clip",)) or 0.5
    )
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    strat = _bare_strategy(cp_size=1, accumulated_gradient=2)
    strat.max_norm, strat._max_norm_by_optimizer = 1.0, {}
    strat.device_mesh, strat._optimizer_offloader = "mesh", None
    strat.time_steps = defaultdict(int)

    for _ in range(4):  # two accumulation windows of two microbatches each
        model.weight.grad = torch.ones(1, 2)
        strat.optimizer_step(optimizer, model, None, name="actor")

    assert [call[0] for call in calls] == ["sync", "clip", "sync", "clip"]
    assert calls[0][1:] == ([model], "mesh")


@pytest.mark.parametrize(
    "name, lowest_lr",
    [("linear", 0.0), ("cosine", 0.0), ("cosine_with_min_lr", 0.2), ("cosine_warmup_with_min_lr", 0.2)],
)
def test_prepare_passes_min_lr_ratio_only_to_the_schedulers_that_take_it(name, lowest_lr):
    strat = _bare_strategy(cp_size=1)
    strat.max_norm, strat._max_norm_by_optimizer, strat.offload_optimizer = 1.0, {}, False
    cfg = {
        "optim": "adam",
        "adam": {"lr": 1.0, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0},
        "lr_scheduler": name,
        "min_lr_ratio": 0.2,
        "scheduler_steps": 4,
    }

    _, optimizer, scheduler = strat.prepare((torch.nn.Linear(2, 1), cfg))

    lrs = []
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])
    assert min(lrs) == pytest.approx(lowest_lr)


def test_fit_logs_the_window_token_mean_not_a_microbatch_fraction():
    # Every microbatch loss is divided by the WHOLE window's token count, so one alone is
    # a 1/accum_steps fraction. The step metric must be their sum (the quantity AutoModel's
    # train_ft reports as "loss", and the units eval already uses), while the per-microbatch
    # value stays a plain per-token mean so the progress bar shows a real loss.
    accum, batch_size, seqlen = 4, 2, 9
    torch.manual_seed(0)
    log_probs = [-torch.rand(batch_size, seqlen - 1).abs() - 0.1 for _ in range(accum)]

    class _Scripted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.param = torch.nn.Parameter(torch.zeros(()))
            self.idx = 0

        def forward(self, input_ids, attention_mask=None, cp_context_stack=None, **mm_inputs):
            out = log_probs[self.idx] + self.param
            self.idx += 1
            return {"log_probs": out}

    class _Loader(list):
        sampler = None  # fit() only isinstance-checks this against DistributedSampler

    strategy = _TrainStrategy()
    strategy.accumulated_gradient = accum
    seen = []
    # Snapshot: fit() overwrites logs_dict["sft_loss"] in place at the window boundary.
    strategy.all_reduce = lambda data, op="mean": (seen.append(dict(data) if isinstance(data, dict) else data), data)[
        1
    ]

    trainer = _make_trainer(_Scripted(), strategy)
    ones = torch.ones(batch_size, seqlen, dtype=torch.long)
    trainer.train_dataloader = _Loader([(ones, ones, torch.ones(batch_size, seqlen), {})] * accum)
    trainer.epochs = 1
    logged = []
    trainer.save_logs_and_checkpoints = lambda a, gs, bar, logs=None, states=None: logged.append(dict(logs))

    trainer.fit(
        SimpleNamespace(
            train=SimpleNamespace(batch_size=batch_size * accum),
            eval=SimpleNamespace(steps=-1),
            ckpt=SimpleNamespace(save_steps=-1),
            logger=SimpleNamespace(logging_steps=1),
        ),
        consumed_samples=0,
        num_update_steps_per_epoch=1,
    )

    window_token_mean = sum((-lp).sum().item() for lp in log_probs) / (accum * batch_size * (seqlen - 1))
    assert len(logged) == 1
    assert abs(logged[0]["sft_loss"] - window_token_mean) < 1e-6, logged[0]["sft_loss"]
    assert "loss_mean" not in logged[0]  # one loss key, not a correct one next to a wrong one
    # Each microbatch reported its OWN per-token mean, on the same scale as the step metric.
    per_microbatch = [d["sft_loss"] for d in seen if isinstance(d, dict) and "sft_loss" in d]
    assert per_microbatch == [(-lp).mean().item() for lp in log_probs]


def test_fit_logs_mean_aux_loss_for_each_accumulation_window():
    strategy = _TrainStrategy()
    strategy.args.model.aux_loss_coef = 0.001
    strategy.accumulated_gradient = 2
    trainer = _make_trainer(strategy=strategy)
    trainer.epochs = 1
    short = _single_batch()
    short[2][0, 1] = 0  # One supervised token instead of two, but the same weight for the MoE term.
    trainer.train_dataloader = torch.utils.data.DataLoader([short, _single_batch()] * 2, batch_size=None)
    aux_losses = iter([1.0, 3.0, 8.0, 2.0])
    trainer.model.register_forward_hook(
        lambda model, inputs, output: output.update(aux_loss=next(aux_losses), _molt_aux_loss_in_backward=True)
    )
    logged = []
    trainer._wandb = SimpleNamespace(log=logged.append, finish=lambda: None)

    trainer.fit(
        SimpleNamespace(
            train=SimpleNamespace(batch_size=2),
            eval=SimpleNamespace(steps=-1),
            ckpt=SimpleNamespace(save_steps=-1),
            logger=SimpleNamespace(logging_steps=1),
        ),
        num_update_steps_per_epoch=2,
    )

    assert [step["train/aux_loss"] for step in logged] == [2.0, 5.0]


def test_wandb_run_config_is_nested_dicts_without_the_key(monkeypatch):
    # wandb shows a nested dict key by key, and a namespace as one opaque string.
    run = {}
    wandb = SimpleNamespace(
        api=SimpleNamespace(api_key="set"),
        init=lambda **kwargs: run.update(kwargs),
        define_metric=lambda *a, **k: None,
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    strategy = _Strategy()
    strategy.args.logger.wandb.key = "secret"
    _make_trainer(strategy=strategy)
    assert run["config"]["model"] == {"aux_loss_coef": 0.0}
    assert run["config"]["logger"]["wandb"]["key"] is None
    assert strategy.args.logger.wandb.key == "secret"  # only the uploaded copy loses it
