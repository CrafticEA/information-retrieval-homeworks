"""Train the VK MARCO ranker and build a local Kaggle CSV."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from vkmarco.consensus import extension
from vkmarco.ranking import FILES, SEED, arrays, features_for, load_data, make_groups, ndcg_queries, normalize
from vkmarco.ranking import split_groups, write_submission

WEIGHT = .3


def resolve_data(args, parser):
    if args.data is None:
        if not args.competition:
            parser.error("Provide a data directory or --competition with the Kaggle competition slug")
        import kagglehub

        path = Path(kagglehub.competition_download(args.competition))
    else:
        path = args.data
    missing = [name for name in (*FILES, "sample_submission.csv") if not (path / name).is_file()]
    if missing:
        parser.error(f"Missing files in {path}: {', '.join(missing)}")
    return path


def train_text_ranker(features, labels, groups, workers):
    from lightgbm import LGBMRanker

    rows, sizes = arrays(groups)
    ranker = LGBMRanker(
        objective="lambdarank", n_estimators=450, learning_rate=.035,
        num_leaves=45, min_child_samples=80, reg_lambda=2, colsample_bytree=.85,
        random_state=SEED, n_jobs=workers, verbosity=-1, lambdarank_truncation_level=13,
    )
    ranker.fit(features[rows], labels[rows], group=sizes)
    return ranker.booster_


def text_scores(model, features, groups, workers):
    rows, _ = arrays(groups)
    scores = np.zeros(len(features))
    scores[rows] = model.predict(features[rows], num_threads=workers)
    return normalize(scores, groups)


def atomic_json(path, contents):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("--competition", help="Download official competition files using KaggleHub")
    parser.add_argument("--train", action="store_true", help="Train MTS and LightGBM")
    parser.add_argument("--evaluate", action="store_true", help="Measure the fixed pipeline on the local holdout")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--base-model", help="Use a local snapshot of the pinned Hugging Face model")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--submission_file", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    if args.data is not None and args.competition:
        parser.error("Choose either the data directory or --competition")
    if args.workers < 1:
        parser.error("--workers must be positive")
    data = resolve_data(args, parser)

    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import torch
    from lightgbm import Booster

    from vkmarco.neural import BASE, configure_torch, load_model, predict, train_and_average
    from vkmarco.ranking import load_passages

    source = args.base_model or BASE
    checkpoint = args.model_dir / "mts-average.pt"
    booster_path = args.model_dir / "lightgbm.txt"
    if not args.train and not (checkpoint.is_file() and booster_path.is_file()):
        parser.error(f"Run with --train first or supply both trained models in {args.model_dir}")

    queries, pairs, labels, objects = load_data(data)
    groups = make_groups(pairs)
    train, tune, audit, test = split_groups(groups, labels)
    features, passage_path = features_for(data, queries, pairs, groups, args.cache, args.workers)
    passages = load_passages(passage_path, len(labels))
    agreement = extension(groups, pairs, queries, passages, passage_path, features, args.cache)
    features = np.column_stack((features, agreement))

    if args.train:
        args.model_dir.mkdir(parents=True, exist_ok=True)
        weights = train_and_average(source, (pairs, queries, passages, labels), train, tune)
        booster = train_text_ranker(features, labels, train + tune + audit, args.workers)
        torch.save(weights, checkpoint.with_suffix(".tmp"))
        booster.save_model(str(booster_path.with_suffix(".tmp")))
        os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
        os.replace(booster_path.with_suffix(".tmp"), booster_path)
        if not args.evaluate:
            return

    device = configure_torch()
    tokenizer, model = load_model(source, device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    # Scoring the same groups in the same batches preserves the competition run's BF16 evaluation order.
    scores = predict(tokenizer, model, pairs, queries, passages, audit + test, device)
    neural = normalize(scores, audit + test)
    booster = Booster(model_file=str(booster_path))
    lexical = text_scores(booster, features, test, args.workers)
    final = (1 - WEIGHT) * neural + WEIGHT * lexical
    write_submission(args.submission_file, objects, final[labels < 0], data / "sample_submission.csv")
    print(f"Wrote {len(objects):,} candidate scores to {args.submission_file}", flush=True)

    if args.evaluate:
        held_out_model = train_text_ranker(features, labels, train, args.workers)
        text = text_scores(held_out_model, features, audit, args.workers)
        blended = (1 - WEIGHT) * neural + WEIGHT * text
        metrics = {
            "audit_queries": len(audit),
            "bm25f": float(ndcg_queries(labels, features[:, 0], audit).mean()),
            "mts": float(ndcg_queries(labels, neural, audit).mean()),
            "mts_lightgbm": float(ndcg_queries(labels, blended, audit).mean()),
        }
        atomic_json(args.model_dir / "metrics.json", metrics)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
