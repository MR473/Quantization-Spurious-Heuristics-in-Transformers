#!/usr/bin/env python3
"""Evaluate cached NNCF/OpenVINO INT8 BERT on MNLI, without retraining.

Run from the repository root:

    uv run python scripts/evaluate_openvino_int8_mnli.py --seed 42 --split validation_matched
    uv run python scripts/evaluate_openvino_int8_mnli.py --seed 42 --split validation_mismatched
    # Repeat for seeds 123, 456.
    uv run python scripts/evaluate_openvino_int8_mnli.py --aggregate

The per-example CSV schema matches scripts/evaluate_weight_only_mnli.py. Original
MNLI evaluation outputs and the three-model analysis are never edited.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 456)
SPLITS = ("validation_matched", "validation_mismatched")
N_EXAMPLES = {"validation_matched": 9815, "validation_mismatched": 9832}
LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
PREDICTION_COLS = [
    "example_index", "prob_entailment", "prob_neutral", "prob_contradiction",
    "gold_label_id", "prediction_id", "correct",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--aggregate", action="store_true", help="Combine all six OpenVINO evaluations with existing FP32/TorchAO results")
    p.add_argument("--seed", type=int, choices=SEEDS, help="Fine-tuning seed (required unless --aggregate)")
    p.add_argument("--split", choices=SPLITS, help="MNLI validation split (required unless --aggregate)")
    p.add_argument("--threads", type=int, default=8, help="OpenVINO CPU threads (default: 8)")
    p.add_argument("--batch-size", type=int, default=32, help="Inference batch size (default: 32)")
    p.add_argument("--limit", type=int, default=None, help="Pilot: evaluate first N examples; saves with _nN suffix")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "models/experiment3_openvino")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/mnli/openvino_int8")
    p.add_argument("--analysis-dir", type=Path, default=ROOT / "results/analysis/four_model_mnli")
    p.add_argument("--overwrite", action="store_true", help="Allow intentionally replacing existing evaluation/analysis outputs")
    return p.parse_args()


def output_paths(args):
    suffix = f"openvino_int8_seed{args.seed}_{args.split}"
    if args.limit is not None:
        suffix += f"_n{args.limit}"
    return args.out_dir / f"{suffix}.csv", args.out_dir / f"{suffix}_summary.json"


def refuse_overwrite(paths, overwrite):
    existing = [p for p in paths if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output already exists; refusing to overwrite:\n" +
            "\n".join(f"  {p}" for p in existing) +
            "\nUse --overwrite only if you intend to replace these files."
        )


def read_cached_model(seed, cache_dir):
    """Verify that the cached OpenVINO export corresponds to the FP32 checkpoint."""
    checkpoint = ROOT / "models" / "fp32" / f"seed{seed}" / "final"
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Missing fine-tuned checkpoint: {checkpoint}")

    export = cache_dir / f"seed{seed}"
    model_xml = export / "int8_sym.xml"
    metadata_path = export / "model_export_metadata.json"
    for path in (model_xml, model_xml.with_suffix(".bin"), metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing cached OpenVINO file: {path}\n"
                "Generate the export using scripts/experiment3_openvino_cpu.py first."
            )
    metadata = json.loads(metadata_path.read_text())
    signature = {
        path.name: [path.stat().st_size, path.stat().st_mtime_ns]
        for path in checkpoint.iterdir()
        if path.is_file() and path.suffix in (".json", ".safetensors", ".bin")
    }
    if metadata.get("checkpoint_signature") != signature:
        raise ValueError(
            f"Checkpoint signature does not match the cached OpenVINO export for seed {seed}. "
            "Do not evaluate a stale model: verify/rebuild the export deliberately."
        )
    if int(metadata.get("int8_constant_nodes", 0)) < 1:
        raise ValueError("OpenVINO export metadata does not confirm INT8 weight constants")
    return checkpoint, model_xml, metadata


def load_mnli(split, limit):
    from datasets import load_dataset

    print(f"Loading nyu-mll/glue mnli, split={split} ...", flush=True)
    ds = load_dataset("nyu-mll/glue", "mnli", split=split)
    expected = N_EXAMPLES[split]
    if len(ds) != expected:
        raise ValueError(f"Expected {expected} samples in {split}; found {len(ds)}")
    required = {"premise", "hypothesis", "label"}
    if not required <= set(ds.column_names):
        raise ValueError(f"MNLI dataset is missing required fields: {required - set(ds.column_names)}")
    # Guard against a silent label-id mismatch with the existing checkpoint.
    label_feature = ds.features.get("label")
    if hasattr(label_feature, "names"):
        names = [str(x).lower() for x in label_feature.names]
        expected_names = [LABELS[i] for i in range(3)]
        if names != expected_names:
            raise ValueError(f"MNLI label mapping changed: {names}; expected {expected_names}")
    if limit is not None:
        if not (1 <= limit <= len(ds)):
            raise ValueError(f"--limit must be between 1 and {len(ds)} for {split}")
        ds = ds.select(range(limit))
    return ds


def softmax(logits):
    logits = logits.astype(np.float64, copy=False)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / np.sum(exps, axis=1, keepdims=True)


def run_evaluation(args):
    if args.seed is None or args.split is None:
        raise ValueError("Specify both --seed and --split, or use --aggregate")
    if args.threads < 1 or args.batch_size < 1:
        raise ValueError("--threads and --batch-size must both be >= 1")

    output_csv, output_json = output_paths(args)
    refuse_overwrite((output_csv, output_json), args.overwrite)
    checkpoint, model_xml, meta = read_cached_model(args.seed, args.cache_dir)
    ds = load_mnli(args.split, args.limit)

    # Keep the same label interpretation and tokenizer settings as the TorchAO MNLI evaluation.
    from transformers import AutoConfig, AutoTokenizer, DataCollatorWithPadding
    import openvino as ov
    import torch

    cfg = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True)
    id2label = {int(k): str(v).lower() for k, v in cfg.id2label.items()}
    if id2label != LABELS:
        raise ValueError(f"Model label mapping {id2label} != expected {LABELS}")

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")
    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)

    core = ov.Core()
    device_config = {
        "INFERENCE_NUM_THREADS": str(args.threads),
        "NUM_STREAMS": "1",
        "INFERENCE_PRECISION_HINT": "f32",
    }
    compiled = core.compile_model(str(model_xml), "CPU", device_config)
    infer_request = compiled.create_infer_request()

    all_logits = []
    all_gold = []
    keys = ("input_ids", "attention_mask", "token_type_ids")
    n = len(ds)
    print(f"Evaluating seed {args.seed} / {args.split}: {n:,} MNLI examples", flush=True)
    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        batch_rows = ds[start:end]
        enc = tokenizer(
            batch_rows["premise"], batch_rows["hypothesis"],
            truncation=True, max_length=128, padding=False,
        )
        if any(k not in enc for k in keys):
            raise ValueError(f"Tokenizer did not produce all three expected BERT inputs: {keys}")
        features = [{k: enc[k][i] for k in keys} for i in range(end - start)]
        padded = collator(features)
        ov_inputs = {k: np.ascontiguousarray(padded[k].numpy()) for k in keys}
        output = infer_request.infer(ov_inputs)
        logits = np.asarray(next(iter(output.values()))).copy()
        if logits.shape != (end - start, 3) or not np.isfinite(logits).all():
            raise RuntimeError(f"Bad logits at examples {start}:{end}: shape {logits.shape}")
        all_logits.append(logits)
        all_gold.extend(int(x) for x in batch_rows["label"])
        if end % 1600 == 0 or end == n:
            print(f"  {end:,}/{n:,} processed", flush=True)

    logits = np.concatenate(all_logits, axis=0)
    gold = np.asarray(all_gold, dtype=np.int64)
    if len(gold) != n or not np.isin(gold, [0, 1, 2]).all():
        raise ValueError("Unexpected MNLI gold label IDs")
    probabilities = softmax(logits)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
        raise RuntimeError("Invalid OpenVINO probability output")
    predicted = probabilities.argmax(axis=1)
    results = pd.DataFrame({
        "example_index": np.arange(n, dtype=np.int64),
        "prob_entailment": probabilities[:, 0],
        "prob_neutral": probabilities[:, 1],
        "prob_contradiction": probabilities[:, 2],
        "gold_label_id": gold,
        "prediction_id": predicted,
        "correct": predicted == gold,
    })
    if results.columns.tolist() != PREDICTION_COLS:
        raise AssertionError("Prediction format does not match the original weight-only MNLI script")
    accuracy = float(results["correct"].mean())

    summary = {
        "model": "google-bert/bert-base-uncased",
        "seed": args.seed,
        "quantization": "openvino_nncf_int8_sym_weight_compression",
        "device": "cpu",
        "backend": "OpenVINO",
        "split": args.split,
        "num_examples": n,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "openvino_model": str(model_xml.relative_to(ROOT)) if model_xml.is_relative_to(ROOT) else str(model_xml),
        "int8_constant_nodes_at_export": int(meta["int8_constant_nodes"]),
        "max_length": 128,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "inference_precision_hint": "f32",
        "accuracy": accuracy,
        "correct_count": int(results["correct"].sum()),
        "note": "Weight-only NNCF compression, not a TorchAO W8A8 equivalent. No recalibration/retraining.",
    }
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = output_csv.with_suffix(".csv.tmp")
    tmp_json = output_json.with_suffix(".json.tmp")
    try:
        results.to_csv(tmp_csv, index=False)
        tmp_json.write_text(json.dumps(summary, indent=2) + "\n")
        tmp_csv.replace(output_csv)
        tmp_json.replace(output_json)
    finally:
        tmp_csv.unlink(missing_ok=True)
        tmp_json.unlink(missing_ok=True)

    print(f"\nSeed {args.seed} | {args.split} | accuracy={accuracy * 100:.4f}% ({summary['correct_count']}/{n})")
    print(f"Saved: {output_csv.relative_to(ROOT) if output_csv.is_relative_to(ROOT) else output_csv}")
    print(f"Saved: {output_json.relative_to(ROOT) if output_json.is_relative_to(ROOT) else output_json}")


def check_accuracy(value, source):
    result = float(value)
    if not (0 <= result <= 1):
        raise ValueError(f"Accuracy out of bounds from {source}: {result}")
    return result


def aggregate_results(args):
    """Create four-model MNLI tables; leave three-model results/analysis/ unchanged."""
    analysis_files = [
        args.analysis_dir / "mnli_accuracy_by_seed.csv",
        args.analysis_dir / "mnli_accuracy_summary.csv",
        args.analysis_dir / "mnli_accuracy_changes_vs_fp32.csv",
    ]
    refuse_overwrite(analysis_files, args.overwrite)
    records = []
    src = ROOT / "results/mnli"
    for seed in SEEDS:
        fp32_file = src / f"fp32_seed{seed}_results.json"
        w8a8_file = src / f"int8_seed{seed}_results.json"
        if not fp32_file.is_file() or not w8a8_file.is_file():
            raise FileNotFoundError(f"Missing prior FP32/W8A8 MNLI result for seed {seed}")
        fp32 = json.loads(fp32_file.read_text())
        w8a8 = json.loads(w8a8_file.read_text())
        if int(w8a8.get("seed", -1)) != seed:
            raise ValueError(f"W8A8 summary seed mismatch: {w8a8_file}")
        for suffix in ("matched", "mismatched"):
            split = f"validation_{suffix}"
            weight_file = src / "weight_only_int8" / f"weight_only_int8_seed{seed}_{split}_summary.json"
            ov_file = args.out_dir / f"openvino_int8_seed{seed}_{split}_summary.json"
            for f in (weight_file, ov_file):
                if not f.is_file():
                    raise FileNotFoundError(f"Missing evaluation summary: {f}")
            weight = json.loads(weight_file.read_text())
            ov = json.loads(ov_file.read_text())
            if int(weight.get("seed", -1)) != seed or weight.get("split") != split:
                raise ValueError(f"Wrong seed or split in {weight_file}")
            if int(ov.get("seed", -1)) != seed or ov.get("split") != split:
                raise ValueError(f"Wrong seed or split in {ov_file}")
            if int(ov.get("num_examples", -1)) != N_EXAMPLES[split]:
                raise ValueError(f"OpenVINO result is not a full-split evaluation: {ov_file}")
            entries = {
                "FP32": fp32[suffix][f"mnli_{suffix}_accuracy"],
                "W8A8": w8a8[f"{suffix}_accuracy"],
                "Weight-only": weight["accuracy"],
                "OpenVINO INT8": ov["accuracy"],
            }
            for variant, acc in entries.items():
                records.append({
                    "seed": seed,
                    "split": suffix,
                    "model": variant,
                    "accuracy": check_accuracy(acc, f"seed={seed} split={suffix} model={variant}"),
                })

    by_seed = pd.DataFrame.from_records(records)
    if len(by_seed) != 24 or by_seed.duplicated(["seed", "split", "model"]).any():
        raise AssertionError("Expected 24 unique seed/split/model evaluations")
    baseline = by_seed.loc[by_seed.model == "FP32", ["seed", "split", "accuracy"]].rename(
        columns={"accuracy": "fp32_accuracy"}
    )
    changed = by_seed.merge(baseline, on=["seed", "split"], validate="many_to_one")
    changed["delta_vs_fp32_pp"] = (changed.accuracy - changed.fp32_accuracy) * 100
    summary = changed.groupby(["split", "model"], sort=False).agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_delta_vs_fp32_pp=("delta_vs_fp32_pp", "mean"),
        std_delta_vs_fp32_pp=("delta_vs_fp32_pp", "std"),
    ).reset_index()

    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    for path, table in zip(analysis_files, (by_seed, summary, changed)):
        tmp = path.with_suffix(".csv.tmp")
        try:
            table.to_csv(tmp, index=False)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    print("\n=== FOUR-MODEL MNLI ACCURACY (3-seed mean) ===")
    for _, row in summary.iterrows():
        print(f"{row['split']:10} | {row['model']:16} | "
              f"accuracy={100 * row['mean_accuracy']:.4f}% | "
              f"delta vs FP32={row['mean_delta_vs_fp32_pp']:+.4f} pp")
    print(f"\nSaved analysis CSVs under: {args.analysis_dir}")


def main():
    args = parse_args()
    if args.aggregate:
        if args.seed is not None or args.split is not None or args.limit is not None:
            raise ValueError("--aggregate cannot be combined with --seed, --split, or --limit")
        aggregate_results(args)
    else:
        run_evaluation(args)


if __name__ == "__main__":
    main()
