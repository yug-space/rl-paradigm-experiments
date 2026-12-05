# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.15.0", "huggingface-hub>=0.34,<2", "safetensors>=0.5,<1", "tokenizers>=0.21,<1", "numpy>=1.26,<3", "pyarrow>=18"]
# ///
"""GSM8K-to-SVAMP direct numeric generation, matched checkpoint time cutoffs.
Uses the pinned SmolLM2 model and dependencies from pretrained_distill.py.
"""

import argparse
import json
import math
import random
import re
import statistics
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from urllib.request import urlopen

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from methods import ACTION_OPD, EXTERNAL_TEACHER, synchronize
from pretrained_distill import MODEL_ID, REVISION
from smollm2 import add_adapters, load_backbone, restore, snapshot

METHODS = (
    "opd",
    "opd_action_kl",
    "opd_policy_gradient",
    "opsd",
    "sdpo",
    "reinforce",
    "rloo",
    "grpo",
)

SYMBOLS = list("0123456789.-") + ["\n"]
STOP = len(SYMBOLS) - 1
LIMIT = 12
DEVICE = torch.device("mps")


def number(text):
    s = text.strip().replace(",", "")
    if re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", s):
        try:
            return Decimal(s)
        except InvalidOperation:
            pass
    return None


@dataclass
class Row:
    key: str
    prompt: list
    reference: list
    target: list
    value: Decimal


def prepare_data(folder):
    """Fetch the exact public revisions used in this experiment on first use."""
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "train.json").exists():
        import pyarrow.parquet as pq

        parquet = hf_hub_download(
            "openai/gsm8k",
            "main/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision="740312add88f781978c0658806c59bc2815b9866",
        )
        (folder / "train.json").write_text(
            json.dumps(pq.read_table(parquet).to_pylist())
        )
    if not (folder / "SVAMP.json").exists():
        url = "https://raw.githubusercontent.com/arkilpatel/SVAMP/78e727689e1c1bebfc4be39c446898e8e10b0518/SVAMP.json"
        with urlopen(url, timeout=60) as response:
            contents = response.read()
        assert len(json.loads(contents)) == 1000
        (folder / "SVAMP.json").write_bytes(contents)


def data(tokenizer, folder):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids

    def row(key, q, gold, solution=""):
        value = number(str(gold))
        if value is None:
            raise ValueError((key, gold))
        canonical = format(value.normalize(), "f")
        target = [SYMBOLS.index(c) for c in canonical] + [STOP]
        prefix = "Question: " + q.strip()
        return Row(
            str(key),
            encode(prefix + "\nAnswer: "),
            encode(prefix + "\nWorked solution: " + solution + "\nAnswer: ")
            if solution
            else [],
            target,
            value,
        )

    gsm = json.loads((folder / "train.json").read_text())
    svamp = json.loads((folder / "SVAMP.json").read_text())
    train = [
        row(
            i,
            x["question"],
            x["answer"].rsplit("####", 1)[1],
            x["answer"].rsplit("####", 1)[0].strip(),
        )
        for i, x in enumerate(gsm)
    ]
    test = [
        row(x["ID"], x["Body"].strip() + " " + x["Question"].strip(), x["Answer"])
        for x in svamp
    ]
    assert len({x.key for x in test}) == len(test) == 1000 and len(train) == 7473
    assert max(len(x.target) for x in test + train) <= LIMIT
    assert not ({tuple(x.prompt) for x in train} & {tuple(x.prompt) for x in test})
    return train, sorted(test, key=lambda r: len(r.prompt))


class Trial:
    def __init__(self, model, params, tokenizer, seed):
        self.model, self.params, self.tokenizer = model, params, tokenizer
        enc = [tokenizer.encode(s, add_special_tokens=False).ids for s in SYMBOLS]
        assert all(len(ids) == 1 for ids in enc)
        self.ids = [ids[0] for ids in enc]
        self.vocab = torch.tensor(self.ids, device=DEVICE)
        self.rng = random.Random(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.tokens = 0
        self.examples = 0

    def score(self, prompts, traces, small):
        n = max(map(len, traces))
        inputs = [p + [self.ids[a] for a in t[:-1]] for p, t in zip(prompts, traces)]
        width = max(map(len, inputs))
        x = torch.tensor([a + [0] * (width - len(a)) for a in inputs], device=DEVICE)
        pos = torch.tensor(
            [
                [len(p) - 1 + min(i, len(t) - 1) for i in range(n)]
                for p, t in zip(prompts, traces)
            ],
            device=DEVICE,
        )
        return self.model(x, pos, self.vocab if small else None).log_softmax(-1)

    @torch.no_grad()
    def generate(self, prompts, sample):
        # Prefill once. Append each generated key/value after the padded prompt and
        # mask its padding slots. Rotary positions use the true prompt lengths.
        model = self.model
        lengths = torch.tensor(list(map(len, prompts)), device=DEVICE)
        width = max(map(len, prompts))
        x = torch.tensor([p + [0] * (width - len(p)) for p in prompts], device=DEVICE)
        idx = torch.arange(len(x), device=DEVICE)
        pos = torch.arange(width, device=DEVICE)[None, :]
        freq = model.rope_theta ** (
            -torch.arange(0, model.head_dim, 2, device=DEVICE).float() / model.head_dim
        )
        caches = []
        traces = [[] for _ in prompts]
        done = [False] * len(x)
        valid = pos < lengths[:, None]
        for step in range(LIMIT):
            h = model.embed_tokens(x)
            phase = (pos[:, :, None] * freq).repeat(1, 1, 2)[:, None]
            cos, sin = phase.cos().to(h.dtype), phase.sin().to(h.dtype)
            mask = None if step == 0 else valid[:, None, None, :]
            for j, layer in enumerate(model.layers):
                a = layer.self_attn
                norm = layer.input_layernorm(h)

                def heads(proj, num, norm=norm, a=a):
                    return proj(norm).unflatten(-1, (num, a.head_dim)).transpose(1, 2)

                def rotate(z, cos=cos, sin=sin):
                    u, v = z.chunk(2, -1)
                    return z * cos + torch.cat((-v, u), -1) * sin

                q = rotate(heads(a.q_proj, a.heads))
                k = rotate(heads(a.k_proj, a.kv_heads))
                v = heads(a.v_proj, a.kv_heads)
                if step:
                    k = torch.cat((caches[j][0], k), 2)
                    v = torch.cat((caches[j][1], v), 2)
                    caches[j] = (k, v)
                else:
                    caches.append((k, v))
                repeat = a.heads // a.kv_heads
                att = F.scaled_dot_product_attention(
                    q,
                    k.repeat_interleave(repeat, 1),
                    v.repeat_interleave(repeat, 1),
                    attn_mask=mask,
                    is_causal=(step == 0),
                )
                h = h + a.o_proj(att.transpose(1, 2).flatten(-2))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            last = h[idx, lengths - 1] if step == 0 else h[:, 0]
            logits = F.linear(
                model.norm(last), model.embed_tokens.weight[self.vocab]
            ).float()
            actions = (
                torch.multinomial(
                    logits.cpu().softmax(-1), 1, generator=self.gen
                ).flatten()
                if sample
                else logits.argmax(-1).cpu()
            ).tolist()
            for i, action in enumerate(actions):
                if not done[i]:
                    traces[i].append(action)
                    done[i] = action == STOP
            if all(done):
                break
            x = torch.tensor([[self.ids[a]] for a in actions], device=DEVICE)
            pos = (lengths + step)[:, None]
            valid = F.pad(valid, (0, 1), value=True)
        if sample:
            self.tokens += sum(map(len, traces))
        return traces

    @staticmethod
    def decode(trace):
        return "".join(SYMBOLS[i] for i in trace).strip()

    def indices(self, traces, full=False):
        n = max(map(len, traces))
        actions = torch.tensor(
            [t + [STOP] * (n - len(t)) for t in traces], device=DEVICE
        )
        mask = (
            torch.arange(n, device=DEVICE)[None, :]
            < torch.tensor(list(map(len, traces)), device=DEVICE)[:, None]
        )
        return (self.vocab[actions] if full else actions), mask

    def update(self, opt, loss):
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params.values(), 1.0)
        opt.step()

    def batch(self, rows):
        self.examples += 6
        return self.rng.choices(rows, k=6)

    def reward_step(self, rows, opt, method):
        batch = [r for r in self.batch(rows) for _ in range(4)]
        p = [r.prompt for r in batch]
        t = self.generate(p, True)
        rewards = torch.tensor(
            [
                float(number(self.decode(trace)) == r.value)
                for trace, r in zip(t, batch)
            ],
            device=DEVICE,
        ).reshape(-1, 4)
        adv = rewards
        if method == "rloo":
            adv = rewards - (rewards.sum(1, keepdim=True) - rewards) / 3
        if method == "grpo":
            adv = (rewards - rewards.mean(1, keepdim=True)) / (
                rewards.std(1, keepdim=True) + 1e-4
            )
        act, mask = self.indices(t)

        def selected():
            return self.score(p, t, True).gather(-1, act[:, :, None]).squeeze(-1)

        if method == "grpo":
            with torch.no_grad():
                old = selected()
            for _ in range(2):
                ratio = (selected() - old).exp()
                a = adv.reshape(-1, 1)
                obj = torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
                self.update(opt, -((obj * mask).sum(1) / mask.sum(1)).mean())
        else:
            self.update(opt, -((selected() * mask).sum(1) * adv.flatten()).mean())

    def distill(self, rows, opt, method, teacher, ema):
        batch = self.batch(rows)
        p = [r.prompt for r in batch]
        t = self.generate(p, True)
        small = method in ACTION_OPD
        with torch.no_grad():
            current = snapshot(self.params)
            context = p
            if method in EXTERNAL_TEACHER:
                restore(self.params, teacher)
            elif method == "opsd":
                context = [r.reference for r in batch]
            elif method == "sdpo":
                restore(self.params, ema)
                context = []
                for r, trace in zip(batch, t):
                    wrong = next(
                        (
                            i
                            for i in range(max(len(trace), len(r.target)))
                            if trace[i : i + 1] != r.target[i : i + 1]
                        ),
                        None,
                    )
                    hint = (
                        "Correct."
                        if wrong is None
                        else f"Correction at character {wrong + 1}: {SYMBOLS[r.target[min(wrong, len(r.target) - 1)]]!r}."
                    )
                    context.append(
                        r.prompt
                        + self.tokenizer.encode(
                            hint + "\nAnswer: ", add_special_tokens=False
                        ).ids
                    )
            q = self.score(context, t, small)
            restore(self.params, current)
        lp = self.score(p, t, small)
        act, mask = self.indices(t)
        if method == "opd_policy_gradient":
            selected = lp.gather(-1, act[:, :, None]).squeeze(-1)
            advantage = (q.gather(-1, act[:, :, None]).squeeze(-1) - selected).detach()
            loss = -(selected * advantage)[mask].mean()
        elif method == "opsd":
            mix = lp.logaddexp(q) - math.log(2)
            loss = (
                (0.5 * (lp.exp() * (lp - mix) + q.exp() * (q - mix)))
                .sum(-1)[mask]
                .mean()
            )
        else:
            loss = (lp.exp() * (lp - q)).sum(-1)[mask].mean()
        self.update(opt, loss)
        if method == "sdpo":
            for name, x in ema.items():
                x.lerp_(self.params[name].detach(), 0.01)

    @torch.no_grad()
    def evaluate(self, test):
        out = []
        for i in range(0, len(test), 32):
            batch = test[i : i + 32]
            for r, t in zip(batch, self.generate([r.prompt for r in batch], False)):
                prediction = self.decode(t)
                out.append(
                    {
                        "id": r.key,
                        "prediction": prediction,
                        "correct": number(prediction) == r.value,
                    }
                )
        return out


def phase(trial, seconds, step):
    synchronize(DEVICE)
    start = time.perf_counter()
    opt = torch.optim.AdamW(trial.params.values(), lr=0.001)
    accepted = snapshot(trial.params)
    iterations = updates = 0
    tokens = trial.tokens
    examples = trial.examples
    while time.perf_counter() - start < seconds:
        step(opt)
        synchronize(DEVICE)
        if time.perf_counter() - start > seconds:
            break
        accepted = snapshot(trial.params)
        iterations += 1
        updates = int(opt.state[next(iter(trial.params.values()))]["step"].item())
    elapsed = time.perf_counter() - start
    restore(trial.params, accepted)
    return {
        "budget": seconds,
        "actual": elapsed,
        "iterations": iterations,
        "updates": updates,
        "rollout_tokens": trial.tokens - tokens,
        "examples": trial.examples - examples,
    }


def summarize(output, data_folder):
    """Recompute exact match for every saved answer and verify the run matrix."""
    answers = {
        row["ID"]: Decimal(str(row["Answer"]))
        for row in json.loads((data_folder / "SVAMP.json").read_text())
    }

    def correct(predictions):
        if (
            len(predictions) != 1000
            or {row["id"] for row in predictions} != answers.keys()
        ):
            raise ValueError("SVAMP IDs do not match the answer key")
        flags = [number(row["prediction"]) == answers[row["id"]] for row in predictions]
        if flags != [row["correct"] for row in predictions]:
            raise ValueError("Stored scores disagree with the answer key")
        return sum(flags)

    baseline = correct(json.loads((output / "base.json").read_text())) / 10
    rows = []
    budgets = set()
    for method in METHODS:
        counts, seconds, updates = [], [], []
        for seed in (7, 17, 27):
            prefix = output / f"{seed}-{method}"
            record = json.loads(prefix.with_suffix(".json").read_text())
            if (record["method"], record["seed"]) != (method, seed):
                raise ValueError(f"Run identity mismatch for {prefix.name}")
            count = correct(record["predictions"])
            phases = record["phases"]
            if (
                count != record["correct"]
                or not prefix.with_suffix(".safetensors").is_file()
            ):
                raise ValueError(f"Incomplete run {prefix.name}")
            if not math.isclose(sum(p["budget"] for p in phases), record["budget"]):
                raise ValueError(f"Unaccounted training time for {prefix.name}")
            budgets.add(record["budget"])
            counts.append(count)
            seconds.append(record["attempted_training_seconds"])
            updates.append(phases[-1]["updates"])
        mean_score = statistics.mean(counts) / 10
        rows.append(
            {
                "method": method,
                "correct_by_seed": counts,
                "mean_accuracy_percent": mean_score,
                "gain_pp_per_actual_minute": (mean_score - baseline)
                * 60
                / statistics.mean(seconds),
                "mean_actual_seconds": statistics.mean(seconds),
                "mean_student_updates": statistics.mean(updates),
            }
        )
    if len(budgets) != 1:
        raise ValueError("Methods or seeds have different budgets")
    result = {
        "base_accuracy_percent": baseline,
        "seeds": [7, 17, 27],
        "budget_seconds": budgets.pop(),
        "methods": sorted(rows, key=lambda row: -row["mean_accuracy_percent"]),
    }
    (output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=Path("runs/gsm-svamp/data"))
    cli.add_argument("--budget", type=float, default=30)
    cli.add_argument(
        "--rescore",
        action="store_true",
        help="Audit a completed run against the SVAMP answer key",
    )
    args = cli.parse_args()
    if args.rescore:
        print(json.dumps(summarize(args.output, args.data), indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()):
        cli.error("Choose an empty output directory for this experiment")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    path = Path(
        hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)
    ).parent
    for filename in ("config.json", "tokenizer.json"):
        hf_hub_download(MODEL_ID, filename, revision=REVISION)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    prepare_data(args.data)
    train, test = data(tok, args.data)
    for seed in (7, 17, 27):
        torch.manual_seed(seed)
        model, _ = load_backbone(path, DEVICE)
        params = add_adapters(model, 8, 8)
        trial = Trial(model, params, tok, seed)
        if seed == 7:
            t = time.perf_counter()
            pred = trial.evaluate(test)
            (args.output / "base.json").write_text(json.dumps(pred))
            print(
                "Base",
                sum(r["correct"] for r in pred),
                "evaluation seconds",
                time.perf_counter() - t,
                flush=True,
            )
        initial = snapshot(params)
        teacherstats = phase(
            trial, args.budget * 0.25, partial(trial.reward_step, train, method="rloo")
        )
        teacher = snapshot(params)
        order = list(METHODS)
        random.Random(seed).shuffle(order)
        for method in order:
            restore(params, initial)
            trial.rng.seed(seed + 100)
            trial.gen.manual_seed(seed + 200)
            ema = snapshot(params)
            prep = [teacherstats] if method in EXTERNAL_TEACHER else []

            if method in ("reinforce", "rloo", "grpo"):
                update = partial(trial.reward_step, train, method=method)
            else:
                update = partial(
                    trial.distill, train, method=method, teacher=teacher, ema=ema
                )

            stats = phase(trial, args.budget - sum(p["budget"] for p in prep), update)
            prefix = args.output / f"{seed}-{method}"
            save_file(
                {k: v.detach().cpu() for k, v in params.items()},
                str(prefix) + ".safetensors",
            )
            t = time.perf_counter()
            predictions = trial.evaluate(test)
            phases = [*prep, stats]
            record = {
                "seed": seed,
                "method": method,
                "budget": args.budget,
                "phases": phases,
                "correct": sum(r["correct"] for r in predictions),
                "n": len(test),
                "eval_seconds": time.perf_counter() - t,
                "attempted_training_seconds": sum(r["actual"] for r in phases),
                "predictions": predictions,
            }
            Path(str(prefix) + ".json").write_text(json.dumps(record))
            print(seed, method, record["correct"], stats, flush=True)
        del trial, model, params
        torch.mps.empty_cache()
    summarize(args.output, args.data)


if __name__ == "__main__":
    main()
