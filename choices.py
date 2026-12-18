"""Independent multiple-choice checks. Compare A-D logits, with identical input across tiers."""

import json
import random
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_tokenizer

from build import SRC, adapter, config
from compare import ROOT
from noema import ModelArgs, ResidualNorm, Router, schedule
from reference import Source
from smoke import render

# Correct answer is stored first and shuffled at evaluation time.
TASKS = [
    (
        "python",
        "In Python, a = [[0]] * 3; a[0][0] = 7. What is a[2][0]?",
        "7",
        "0",
        "IndexError",
        "None",
    ),
    (
        "python",
        "What does list(range(10))[8:1:-3] evaluate to?",
        "[8, 5, 2]",
        "[8, 5]",
        "[7, 4, 1]",
        "[]",
    ),
    (
        "python",
        "What does bool('False') and (0 or 5) return in Python?",
        "5",
        "True",
        "False",
        "0",
    ),
    (
        "python",
        "For fns = [lambda: i for i in range(4)], what is sum(f() for f in fns)?",
        "12",
        "6",
        "0",
        "4",
    ),
    (
        "software",
        "Which shell command shows staged changes only for file hello.py?",
        "git diff --cached -- hello.py",
        "git diff -- hello.py",
        "git log -- hello.py",
        "git show HEAD:hello.py",
    ),
    (
        "software",
        "In SQL which predicate matches NULL in the column closed_at?",
        "closed_at IS NULL",
        "closed_at = NULL",
        "closed_at = 'NULL'",
        "closed_at <> NULL",
    ),
    (
        "software",
        "Which HTTP response code means Not Modified?",
        "304",
        "204",
        "301",
        "409",
    ),
    (
        "software",
        "A service accepts integers from 0 through 255 inclusive. Which pair tests the first rejected value just outside EACH boundary?",
        "-1 and 256",
        "0 and 255",
        "-1 and 255",
        "0 and 256",
    ),
    (
        "logic",
        "All poets in a room are teachers. Some teachers are runners. What follows necessarily?",
        "Every poet in the room is a teacher",
        "Some poets are runners",
        "All runners are poets",
        "At least one poet is in the room",
    ),
    (
        "logic",
        "Nia arrived before Bo, Bo before Sal. Kim came after Nia but before Bo. Who was third?",
        "Bo",
        "Sal",
        "Nia",
        "Kim",
    ),
    (
        "logic",
        "Three fair coins are tossed. Given at least one head, probability of exactly two heads?",
        "3/7",
        "3/8",
        "1/2",
        "2/3",
    ),
    (
        "logic",
        "You pass the person in second place in a race. What is your new place?",
        "second",
        "first",
        "third",
        "cannot tell",
    ),
    ("math", "What is the remainder of 7^20 divided by 5?", "1", "0", "2", "4"),
    (
        "math",
        "How many integers between 1 and 100 inclusive are divisible by 3 or 5?",
        "47",
        "53",
        "46",
        "48",
    ),
    (
        "math",
        "A value increases by 25 percent then decreases by 20 percent. Net change?",
        "0%",
        "+5%",
        "-5%",
        "+1%",
    ),
    (
        "math",
        "A train moves 90 km/h for 40 minutes and then 60 km/h for 20 minutes. Average speed in km/h?",
        "80",
        "75",
        "70",
        "85",
    ),
    (
        "language",
        "Which Spanish sentence means ‘I used to read every night’?",
        "Leía cada noche.",
        "Leeré cada noche.",
        "Leí esta noche.",
        "Leo cada mañana.",
    ),
    (
        "language",
        "What is the English meaning of 会议推迟到了下周五?",
        "The meeting was postponed to next Friday.",
        "The meeting was cancelled on Friday.",
        "The meeting started last Friday.",
        "The meeting is every Friday.",
    ),
    (
        "language",
        "Quel mot est le contraire de « rare » ?",
        "fréquent",
        "étrange",
        "précieux",
        "bizarre",
    ),
    (
        "language",
        "Which word is plural in German in the phrase ‘Die Kinder spielen im Garten’?",
        "Kinder",
        "Garten",
        "im",
        "no plural noun",
    ),
    (
        "workflow",
        "A file read reports ‘no such file; moved to lib/a.py’. The user asks for its first line. Best next call?",
        "read_file('lib/a.py')",
        "read_file('a.py')",
        "delete_file('lib/a.py')",
        "finish('empty')",
    ),
    (
        "workflow",
        "Tests returned ‘2 passed, 1 failed’. The user says never merge unless all pass. Best action?",
        "inspect the failing test",
        "merge now",
        "ignore the failure",
        "report all passed",
    ),
    (
        "workflow",
        "The tool requires an integer count and no extra keys. Which argument object conforms?",
        '{"count":3}',
        '{"count":"3"}',
        '{"count":3,"limit":3}',
        '{"limit":3}',
    ),
    (
        "workflow",
        "The file contains two copies of foo. replace_once requires a unique match. Change only the second. What next?",
        "include unique surrounding context",
        "replace all foo",
        "retry unchanged",
        "delete both copies",
    ),
]


def prompts(t):
    rng = random.Random(522)
    targets = list(range(4)) * 6
    rng.shuffle(targets)
    for (group, q, correct, *wrong), target in zip(TASKS, targets):
        opts = wrong.copy()
        rng.shuffle(opts)
        opts.insert(target, correct)
        prompt = (
            q
            + "\n"
            + "\n".join(f"{k}. {v}" for k, v in zip("ABCD", opts))
            + "\nReply only with the correct letter A, B, C or D."
        )
        yield group, render(t, [{"role": "user", "content": prompt}]), target


def streamed(seqs):
    src = Source()
    args = ModelArgs.from_dict(config())
    router = Router(args)
    router.load_weights([(k[8:], v) for k, v in adapter().items()])
    w = src.tensor("model.language_model.embed_tokens.weight")
    xs = [w[mx.array([ids])] for ids in seqs]
    mx.eval(xs)
    del w
    banks = [[] for _ in xs]
    for visit, (i, site, save) in enumerate(schedule(args)):
        layer = src.layer(args, i)
        for j, x in enumerate(xs):
            if site is not None:
                x = router.route(banks[j], site)
            xs[j] = layer(x, mask=None if layer.is_linear else create_attention_mask(x))
            if save:
                banks[j].append(xs[j])
        mx.eval(xs)
        del layer
        if not visit % 8:
            print("choices BF16", visit, flush=True)
    norm = ResidualNorm(args.hidden_size, eps=args.rms_norm_eps)
    norm.weight = src.tensor("model.language_model.norm.weight")
    return (
        norm(mx.concatenate([x[:, -1, :] for x in xs])) @ src.tensor("lm_head.weight").T
    )


def main(tier):
    mx.set_cache_limit(384 * 2**20)
    t = load_tokenizer(SRC)
    questions = list(prompts(t))
    seqs = [ids for _, ids, _ in questions]
    if tier == "BF16":
        out = streamed(seqs)
    else:
        m, _ = load("out/" + tier, lazy=True, trust_remote_code=True)
        rows = []
        for ids in seqs:
            rows.append(m.lm_head(m.hidden(mx.array([ids]))[:, -1, :]))
            mx.eval(rows[-1])
        out = mx.concatenate(rows)
    letters = [t.encode(c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(l) == 1 for l in letters)
    scores = out[:, mx.array([l[0] for l in letters])].astype(mx.float32)
    rows = [
        {
            "group": group,
            "expected": "ABCD"[target],
            "prediction": "ABCD"[pred],
            "correct": target == pred,
            "greedy": t.decode([top]),
            "scores": s,
        }
        for (group, _, target), pred, top, s in zip(
            questions,
            scores.argmax(1).tolist(),
            out.argmax(1).tolist(),
            scores.tolist(),
        )
    ]
    print(tier, sum(r["correct"] for r in rows), len(rows))
    (ROOT / f"choices-{tier}.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main(sys.argv[1])
