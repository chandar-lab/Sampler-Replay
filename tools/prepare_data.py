# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Write the parquet files the configs read, in verl's RLHFDataset format: python tools/prepare_data.py <task> --out DIR

gsm8k           configs/gsm8k/kv4_*: GSM8K and GSM8K Platinum with ReAPO's boxed-answer instruction; the 100 Platinum
                problems Qwen2.5-0.5B (base) solved least often in 1,024 samples at T 1 go to platinum_hard100.parquet.
gsm8k_drift     configs/gsm8k/stale64_*: GSM8K in DAPO's "Answer:" prompt as the Drift and Distance blog trains and
                validates on it: all 7,473 training problems, 500 test problems (pandas' sample, random state 0).
dapo_en         configs/qwen3-4b-base-math: DAPO-Math-17k's English problems without repeats, AIME 2024 and 2025.
intellect_math  configs/intellect_math, a directory per run seed (--seeds, default 0 1 2) in the score centering paper's
                order.
sokoban         configs/sokoban: 3-box boards from Reasoning Gym's seeded generator (10,000 train, 1,000 eval) and the
                128 validation boards (eval128.parquet), stratified by room height, width and push band.
"""

import argparse
import itertools
import json
import re
from collections import deque
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from transformers import AutoTokenizer

REVISIONS = {
    "BytedTsinghua-SIA/DAPO-Math-17k": "65877096c24ffa7abc4e4fa5edb95cf3413a5674",
    "BytedTsinghua-SIA/AIME-2024": "aa49075e24ad594b79fdf0bdcefa735c2181be67",
    "math-ai/aime25": "563bb8404243c5f09de6ec262f2db674fe5bce9b",
    "PrimeIntellect/INTELLECT-2-only-math": "169e067d356aaca3cd8e860c7b900283df02f53d",
    "Qwen/Qwen3-30B-A3B-Base": "1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",  # intellect_math's length filter
}
DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)


def hub(repo, file):
    """A file of a Hugging Face dataset at its pinned revision."""
    return hf_hub_download(repo, file, repo_type="dataset", revision=REVISIONS[repo])


def row(source, prompt, ability, truth, extra, style="rule"):
    """One RLHFDataset row; ``prompt`` is a message list or the text of one user message."""
    prompt = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    reward = {"style": style, "ground_truth": truth}
    return {"data_source": source, "prompt": prompt, "ability": ability, "reward_model": reward, "extra_info": extra}


def gsm8k_answer(solution):
    """The number after GSM8K's "####", without commas."""
    return re.search("#### (\\-?[0-9\\.\\,]+)", solution).group(0).split("#### ")[1].replace(",", "")


def gsm8k(out):
    def rows(split, source):
        def process(example, idx):
            question, answer = example.pop("question"), example.pop("answer")
            text = question + " Let's think step by step and output the final answer within \\boxed{}."  # ReAPO's
            extra = {"split": split, "index": idx, "answer": answer, "question": question}
            return row(source, text, "math", gsm8k_answer(answer), extra)

        return process

    dataset = datasets.load_dataset("openai/gsm8k", "main")
    for split in ("train", "test"):
        dataset[split].map(rows(split, "openai/gsm8k"), with_indices=True).to_parquet(out / f"{split}.parquet")
    source = "madrylab/gsm8k-platinum"
    platinum = datasets.load_dataset(source, "main")["test"].map(rows("test", source), with_indices=True)
    platinum.to_parquet(out / "platinum.parquet")
    fs = HfFileSystem()  # only the pass counts, not the 2 GB of completions
    files = sorted(fs.glob("datasets/mnoukhov/gsm8k-platinum-qwen2.5-0.5b-base-1024samples/data/test-*.parquet"))
    passes = pd.concat([pd.read_parquet(fs.open(f), columns=["prompt", "pass_count"]) for f in files])
    assert list(passes["prompt"]) == [e["question"] for e in platinum["extra_info"]]
    order = passes["pass_count"].reset_index(drop=True).sort_values(kind="stable").index  # hardest first, ties in order
    rank = {idx: r for r, idx in enumerate(order)}
    hard100 = platinum.filter(lambda e, idx: rank[idx] < 100, with_indices=True)
    hard100 = hard100.map(lambda e: {"data_source": f"{source}-hard100"})  # its own data source
    hard100.to_parquet(out / "platinum_hard100.parquet")


def gsm8k_drift(out):
    def rows(df, split):  # the blog's field order: content before role, ground_truth before style
        return pd.DataFrame(
            [
                {
                    "data_source": "math_dapo",
                    "prompt": [{"content": DAPO_PREFIX + r["question"], "role": "user"}],
                    "ability": "MATH",
                    "reward_model": {"ground_truth": gsm8k_answer(r["answer"]), "style": "rule-lighteval/MATH_v2"},
                    "extra_info": {"index": str(i), "split": split},
                }
                for i, r in df.iterrows()
            ]
        )

    dataset = datasets.load_dataset("openai/gsm8k", "main")
    test = dataset["test"].to_pandas().sample(n=500, random_state=0).reset_index(drop=True)
    rows(test, "gsm8k_test").to_parquet(out / "val_gsm8k500.parquet")
    rows(dataset["train"].to_pandas(), "gsm8k_train").to_parquet(out / "train_gsm8k.parquet")


def dapo_en(out):
    for repo, split in (("BytedTsinghua-SIA/DAPO-Math-17k", "train"), ("BytedTsinghua-SIA/AIME-2024", "aime2024")):
        parquet, seen, rows = pq.ParquetFile(hub(repo, f"data/{repo.split('/')[1].lower()}.parquet")), set(), []
        for batch in parquet.iter_batches(batch_size=4096):
            for r in batch.to_pylist():
                text = "\n".join(message["content"] for message in r["prompt"])
                key = (text, r["reward_model"]["ground_truth"])
                if re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]", text) or key in seen:
                    continue  # not English, or a repeat
                seen.add(key)
                rows.append({**r, "data_source": "math_dapo" if split == "train" else "aime2024"})
        pq.write_table(pa.Table.from_pylist(rows, schema=parquet.schema_arrow), out / f"{split}.parquet")
    rows = []
    for item in map(json.loads, Path(hub("math-ai/aime25", "test.jsonl")).read_text().splitlines()):
        text = DAPO_PREFIX + item["problem"] + '\n\nRemember to put your answer on its own line after "Answer:".'
        extra = {"index": int(item["id"]), "raw_problem": item["problem"], "split": None}
        r = row("aime2025", text, "MATH", str(item["answer"]), extra, style="rule-lighteval/MATH_v2")
        rows.append({**r, "__index_level_0__": int(item["id"])})
    assert len(rows) == 30
    schema = pq.read_schema(out / "aime2024.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / "aime2025.parquet")


def intellect_math(out, seeds=(0, 1, 2)):
    """INTELLECT-2 math with solve_rate_qwen_r1_distill_7b in [0.125, 0.875] (80,965 problems), shuffle(seed=s), prompts
    over 1,024 tokens dropped (the JAX run's sequence, 21 of them); the first 128 are eval.parquet, the rest train."""
    repo, model = "PrimeIntellect/INTELLECT-2-only-math", "Qwen/Qwen3-30B-A3B-Base"
    rate = "solve_rate_qwen_r1_distill_7b"
    instruction = "Please reason step by step, and put your final answer within \\boxed{}."
    ds = datasets.load_dataset(repo, split="train", revision=REVISIONS[repo])
    ds = ds.filter(lambda x: 0.125 <= x[rate] <= 0.875)
    assert len(ds) == 80_965, len(ds)

    def process(x, i):
        truth, extra = json.loads(x["verification_info"])["ground_truth"], {"index": i, "solve_rate": x[rate]}
        return row("intellect_math", x["prompt"] + "\n" + instruction + "\n", "math", truth, extra)

    ds = ds.map(process, with_indices=True, remove_columns=ds.column_names)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISIONS[model])
    for seed in seeds:
        shuffled = ds.shuffle(seed=seed)
        prompts = [p[0]["content"] for p in shuffled["prompt"]]
        lengths = [len(t) for t in tokenizer(prompts, add_special_tokens=False).input_ids]
        kept = shuffled.select([i for i, n in enumerate(lengths) if n <= 1024])  # after the shuffle: its order
        (out / f"seed{seed}").mkdir(exist_ok=True)
        kept.select(range(128)).to_parquet(out / f"seed{seed}" / "eval.parquet")
        kept.select(range(128, len(kept))).to_parquet(out / f"seed{seed}" / "train.parquet")


# Sokoban: board i comes from Random(SEED + i), independent of the dataset size. A board is kept if its 3 boxes start
# off goal, at most MAX_ORDERS of the 36 (box order x goal) plans solve it one box at a time (the others staying put),
# and the reference solution has at least MIN_PUSHES pushes.
SEED, KWARGS_3BOX = 0, dict(min_w=6, max_w=8, min_h=6, max_h=8, min_boxes=3, max_boxes=3, max_depth=30)
MAX_ORDERS, MIN_PUSHES = 6, 6
MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def parse_board(gamestr):
    """walls, goals, boxes (sets of (row, col)) and the player cell of a Reasoning Gym gamestr."""
    lines = [line.split() for line in gamestr.strip().split("\n") if line.strip()]
    cells = [(ch, (r, c)) for r, line in enumerate(lines) for c, ch in enumerate(line)]
    walls, goals, boxes = ({p for ch, p in cells if ch in chars} for chars in ("+", "X$%", "@$"))
    return walls, goals, boxes, next(reversed([p for ch, p in cells if ch in "*%"]), None)


def count_pushes(gamestr, moves):
    walls, _, boxes, pos = parse_board(gamestr)
    pushes = 0
    for dr, dc in (MOVES[m] for m in moves):
        nxt, beyond = (pos[0] + dr, pos[1] + dc), (pos[0] + 2 * dr, pos[1] + 2 * dc)
        if nxt in walls or (nxt in boxes and (beyond in walls or beyond in boxes)):
            continue
        if nxt in boxes:
            boxes ^= {nxt, beyond}
            pushes += 1
        pos = nxt
    return pushes


def push_to_goal(obstacles, box, goal, player):
    """BFS over (player, box) with fixed obstacles; the player cell once ``box`` sits on ``goal``, else None."""
    seen = {(player, box)}
    queue = deque(seen)
    while queue:
        p, b = queue.popleft()
        if b == goal:
            return p
        for dr, dc in MOVES.values():
            n = (p[0] + dr, p[1] + dc)
            nb = (b[0] + dr, b[1] + dc) if n == b else b
            if n not in obstacles and nb not in obstacles and (n, nb) not in seen:
                seen.add((n, nb))
                queue.append((n, nb))
    return None


def one_at_a_time_plans(gamestr):
    """How many (box order, goal assignment) plans solve the board pushing one box at a time, others fixed."""
    walls, goals, boxes, player = parse_board(gamestr)
    ok = 0
    for order in itertools.permutations(sorted(boxes)):
        for targets in itertools.permutations(sorted(goals)):
            p, placed = player, []
            for i, (box, goal) in enumerate(zip(order, targets, strict=False)):
                p = push_to_goal(walls | set(order[i + 1 :]) | set(placed), box, goal, p)
                if p is None:
                    break
                placed.append(goal)
            ok += p is not None
    return ok


@cache
def dataset_3box():
    """Indexing is lazy, so a large size is free."""
    import reasoning_gym as rg

    return rg.create_dataset("sokoban", seed=SEED, size=3_000_000, **KWARGS_3BOX)


def keep_3box(index):
    """The generator entry at ``index`` if it passes the filters, else None."""
    entry = dataset_3box()[index]
    gamestr = entry["metadata"]["gamestr"]
    _, goals, boxes, _ = parse_board(gamestr)
    if len(boxes) != 3 or boxes & goals or count_pushes(gamestr, entry["answer"]) < MIN_PUSHES:
        return None
    return (index, entry) if one_at_a_time_plans(gamestr) <= MAX_ORDERS else None


def select_3box(start, size, stop, exclude):
    """The first ``size`` passing boards from generator index ``start`` (in index order), unique and not in exclude.
    One pool (8 workers) per call, terminated once ``size`` boards are found: imap queues the whole index range."""
    chosen, seen = [], set(exclude)
    with Pool(8) as pool:
        for result in pool.imap(keep_3box, range(start, stop), chunksize=64):
            if result is not None and result[1]["metadata"]["gamestr"] not in seen:
                seen.add(result[1]["metadata"]["gamestr"])
                chosen.append(result)
                if len(chosen) == size:
                    return chosen
    raise RuntimeError(f"only {len(chosen)} of {size} boards pass between indices {start} and {stop}")


def select_validation(df):
    """128 of the 1,000 eval boards by stratum (room height, width, push band 6 / 7-8 / 9+), each stratum's quota its
    share of 128, at least 1; within a stratum, evenly spaced boards in move-count order."""
    assert len(df) == 1000
    boards = df.reward_model.map(lambda r: r["ground_truth"])
    assert boards.is_unique
    features = pd.DataFrame(
        {
            "height": boards.map(lambda b: len(b.strip().splitlines())),
            "width": boards.map(lambda b: len(b.strip().splitlines()[0].split())),
            "pushes": [count_pushes(b, e["reference_solution"]) for b, e in zip(boards, df.extra_info, strict=False)],
            "moves": df.extra_info.map(lambda e: len(e["reference_solution"])),
        }
    )
    features["push_band"] = pd.cut(features.pushes, [5, 6, 8, np.inf], labels=False)
    assert features.push_band.notna().all()
    groups = features.groupby(["height", "width", "push_band"], sort=True)
    ideal = groups.size() * 128 / len(df)
    quotas = ideal.astype(int).clip(lower=1)
    remaining = 128 - quotas.sum()
    assert 0 <= remaining <= len(quotas)
    quotas.loc[(ideal - quotas).sort_values(ascending=False, kind="stable").index[:remaining]] += 1
    rng, selected = np.random.default_rng(0), []
    for key, group in groups:
        n = int(quotas[key])
        assert n <= len(group)
        ordered = group.sample(frac=1, random_state=0).sort_values("moves", kind="stable")
        selected.extend(ordered.index[((np.arange(n) + rng.random()) * len(group) / n).astype(int)])
    assert len(selected) == len(set(selected)) == 128
    return df.loc[sorted(selected)]


def sokoban(out):
    from verl.utils.reward_score.sokoban import prompt

    def board(split, index, entry):
        extra = {"split": split, "index": index, "reference_solution": entry["answer"]}
        return row("sokoban", prompt(entry), "reasoning", entry["metadata"]["gamestr"], extra)

    boards = {"eval": select_3box(1_000_000, 1_000, 2_000_000, set())}  # first generator index, size, stop
    boards["train"] = select_3box(0, 10_000, 1_000_000, {e["metadata"]["gamestr"] for _, e in boards["eval"]})
    for split in ("train", "eval"):
        pd.DataFrame([board(split, i, e) for i, e in boards[split]]).to_parquet(out / f"{split}.parquet")
    subset = select_validation(pd.read_parquet(out / "eval.parquet"))
    train = pd.read_parquet(out / "train.parquet", columns=["reward_model"])
    assert not {r["ground_truth"] for r in subset.reward_model} & {r["ground_truth"] for r in train.reward_model}
    subset.to_parquet(out / "eval128.parquet", index=False)


TASKS = {f.__name__: f for f in (gsm8k, gsm8k_drift, dapo_en, intellect_math, sokoban)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", help="intellect_math's run seeds (seed<N>/), default 0 1 2")
    args = parser.parse_args()
    if args.seeds and args.task != "intellect_math":
        parser.error("--seeds is for intellect_math only")
    args.out.mkdir(parents=True, exist_ok=True)
    TASKS[args.task](args.out, **({"seeds": args.seeds} if args.seeds else {}))
