#!/usr/bin/env python3
"""Isolated 12-run reproduction-protocol sensitivity study (not compression)."""

import argparse
import csv
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SELECTIONS = {
    "A_validation_best": ("train", "val_acc"),
    "A_final": ("train", None),
    "A_test_best_exploratory": ("train", "test_acc"),
    "B_final": ("trainval", None),
    "B_test_best_exploratory": ("trainval", "test_acc"),
}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(str(temporary), str(path))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_results(history, condition):
    if not history or [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Expected contiguous completed epochs starting at 1")
    results = {}
    for name, (pool, metric) in SELECTIONS.items():
        if pool != condition:
            continue
        # max returns the earliest epoch when scores tie.
        row = max(history, key=lambda row: row[metric]) if metric else history[-1]
        results[name] = {"epoch": row["epoch"], "test_acc": row["test_acc"],
                         "test_loss": row["test_loss"],
                         "exploratory_test_selected": metric == "test_acc"}
    return results


def build_runs(args):
    runs = []
    for dataset in args.datasets:
        for seed in args.seeds:
            for condition in ("train", "trainval"):
                runs.append({"dataset": dataset, "seed": seed, "condition": condition,
                             "directory": str(Path(args.output).resolve() / dataset /
                                              ("seed-{}".format(seed)) / condition)})
    return runs


def check_output_directory(output):
    output = Path(output).resolve()
    if output.exists() and not (output / 'experiment.json').exists():
        if any(path.name != 'launcher.lock' for path in output.iterdir()):
            raise ValueError('Output directory is not empty and is not a protocol-gap experiment')


def metadata_hashes(roots, datasets):
    result = {}
    for dataset in datasets:
        root = Path(roots[dataset])
        # Do not scan millions of JPEGs/pose files to find a few annotations.
        files = list((root / 'traintestlist').rglob('*.txt')) + list(root.glob('*.json'))
        if not files:
            raise ValueError('No split metadata found under ' + str(root))
        for path in sorted(files):
            result[str(path)] = sha256(path)
    return result


def split_records(records):
    """WLASL supplies lists; the MSASL archive feeder supplies NumPy arrays."""
    return records.tolist() if hasattr(records, 'tolist') else list(records)


def export_results(output, runs):
    rows = []
    for run in runs:
        path = Path(run["directory"]) / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        for name, result in summary["results"].items():
            rows.append({"dataset": run["dataset"], "seed": run["seed"],
                         "condition": run["condition"], "selection": name,
                         **result, "test_accuracy_percent": 100 * result["test_acc"]})
    fields = ["dataset", "seed", "condition", "selection", "epoch", "test_acc",
              "test_loss", "exploratory_test_selected", "test_accuracy_percent"]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = []
    for dataset, selection in sorted({(r["dataset"], r["selection"]) for r in rows}):
        group = [r for r in rows if r["dataset"] == dataset and r["selection"] == selection]
        scores = [r["test_accuracy_percent"] for r in group]
        aggregate.append({"dataset": dataset, "selection": selection,
                          "seeds": [r["seed"] for r in group], "n": len(scores),
                          "mean_percent": statistics.mean(scores),
                          "sample_std_percent": statistics.stdev(scores) if len(scores) > 1 else None})
    write_json(output / "aggregate.json", aggregate)
    paired = []
    for dataset, seed in sorted({(r['dataset'], r['seed']) for r in rows}):
        scores = {r['selection']: r['test_accuracy_percent'] for r in rows
                  if r['dataset'] == dataset and r['seed'] == seed}
        for label, left, right in (
            ('extra_data_at_final', 'B_final', 'A_final'),
            ('validation_selection_vs_final', 'A_validation_best', 'A_final'),
            ('test_selection_vs_validation_exploratory', 'A_test_best_exploratory', 'A_validation_best'),
            ('test_selection_vs_final_B_exploratory', 'B_test_best_exploratory', 'B_final'),
        ):
            if left in scores and right in scores:
                paired.append({'dataset': dataset, 'seed': seed, 'contrast': label,
                               'difference_percentage_points': scores[left] - scores[right]})
    write_json(output / 'paired_differences.json', paired)
    return rows


def capture_rng(torch, np):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state, torch, np):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def evaluate_without_rng_change(function, torch, np):
    state = capture_rng(torch, np)
    try:
        return function()
    finally:
        restore_rng(state, torch, np)


def audit_and_load(model, checkpoint, torch):
    state = checkpoint.get("state_dict", checkpoint)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    target = model.state_dict()
    loaded = {k: v for k, v in state.items()
              if k in target and target[k].shape == v.shape}
    missing = sorted(set(target) - set(loaded))
    encoder_missing = [k for k in missing if k.startswith("encoder_q.")
                       and not k.startswith("encoder_q.proj.fc.")]
    report = {"loaded_keys": sorted(loaded), "unloaded_model_keys": missing,
              "unused_checkpoint_keys": sorted(set(state) - set(loaded)),
              "missing_encoder_keys_except_classifier": encoder_missing,
              "shape_mismatches": {k: {"checkpoint": list(state[k].shape),
                                        "model": list(target[k].shape)}
                                   for k in state if k in target and state[k].shape != target[k].shape}}
    # Same compatible-key loading as the original trainers, with a visible audit.
    target.update(loaded)
    model.load_state_dict(target, strict=True)
    return report


def run_worker(spec, run):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from training.study_state import atomic_torch_save, trusted_load

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a GPU; no CUDA device is available")
    out = Path(run["directory"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configuration = {"spec": spec, "run": run}
        config_path = out / "configuration.json"
        if config_path.exists() and json.loads(config_path.read_text()) != configuration:
            raise ValueError("Existing run configuration differs; use a new output directory")
        write_json(config_path, configuration)
        if (out / "summary.json").exists():
            print("[skip completed]", out, flush=True)
            return

        family = "wlasl" if run["dataset"] == "wlasl100" else "msasl"
        trainer = importlib.import_module("training.{}.finetune".format(family))
        trainer.set_seed(run["seed"])
        dataset = trainer.WLASL if family == "wlasl" else trainer.MSASL
        adapter = trainer.WLASLSupervised if family == "wlasl" else trainer.MSASLSupervised
        kw = {"subset_num": 100} if family == "wlasl" else {"class_num": 100}
        root = spec["roots"][run["dataset"]]
        base = dataset(root, data_split="train", use_cache=False, **kw)
        test = dataset(root, data_split="test", use_cache=False, **kw)
        boundary = int(base.flag)
        if not 0 < boundary < len(base) or len(test) == 0:
            raise ValueError("Invalid or empty train/validation/test splits")
        train_indices = list(range(boundary if run["condition"] == "train" else len(base)))
        validation_indices = list(range(boundary, len(base)))
        train_ds = Subset(adapter(base, 32, True, "index"), train_indices)
        val_ds = Subset(adapter(base, 32, False, "index"), validation_indices)
        test_ds = adapter(test, 32, False, "index")

        def loader(ds, train=False):
            return DataLoader(ds, batch_size=64, shuffle=train, num_workers=spec["workers"],
                              collate_fn=trainer.collate_supervised)

        train_loader, val_loader, test_loader = loader(train_ds, True), loader(val_ds), loader(test_ds)
        split_counts = {"original_train": boundary,
                   "original_validation": len(base) - boundary, "training_used": len(train_ds),
                   "test": len(test_ds), "validation_selection_enabled": run["condition"] == "train"}
        splits = {'counts': split_counts, 'non_test_records': split_records(base.video_list),
                  'test_records': split_records(test.video_list)}
        split_path = out / 'effective_splits.json'
        if split_path.exists() and json.loads(split_path.read_text()) != splits:
            raise ValueError('Effective split membership changed since the previous attempt')
        write_json(split_path, splits)
        write_json(out / 'split_counts.json', split_counts)
        print('[splits]', json.dumps(split_counts), flush=True)
        model = trainer.MASA(skeleton_representation="graph-based", num_class=100,
                             pretrain=False, dropout=None).cuda()
        report = audit_and_load(model, trusted_load(spec["pretrained"]), torch)
        write_json(out / "weight_audit.json", report)
        print('[weights] loaded={} unused={} missing_encoder={}'.format(
            len(report['loaded_keys']), len(report['unused_checkpoint_keys']),
            len(report['missing_encoder_keys_except_classifier'])), flush=True)
        if report["missing_encoder_keys_except_classifier"]:
            raise RuntimeError("Encoder weights are missing; inspect weight_audit.json before training")
        head, body = [], []
        for name, parameter in model.named_parameters():
            (head if "encoder_q.proj.fc" in name else body).append(parameter)
        optimizer = torch.optim.SGD([{"params": body, "lr": 0.01}, {"params": head, "lr": 0.01}],
                                    momentum=0.9, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 40], gamma=0.1)
        criterion = torch.nn.CrossEntropyLoss()
        device = torch.device("cuda")
        history = []
        last = out / "last.pth.tar"
        environment = {"torch": torch.__version__, "numpy": np.__version__,
                       "python": sys.version, "gpu": torch.cuda.get_device_name(0),
                       "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                       "cudnn_benchmark": torch.backends.cudnn.benchmark,
                       "cudnn_deterministic": torch.backends.cudnn.deterministic}
        if last.exists():
            saved = trusted_load(last)
            if saved["configuration"] != configuration or saved["environment"] != environment:
                raise ValueError("Resume configuration/environment differs from the saved run")
            model.load_state_dict(saved["state_dict"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            history = saved["history"]
            restore_rng(saved["rng"], torch, np)
            print("[resume] completed epochs:", len(history), flush=True)
        write_json(out / "environment.json", environment)
        for epoch in range(len(history) + 1, spec["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_result = trainer.run_epoch(model, train_loader, criterion, optimizer, device, True)
            # Keep original train-only validation RNG behavior. Additional test
            # evaluation must not consume the next training epoch's RNG stream.
            val_result = (trainer.run_epoch(model, val_loader, criterion, optimizer, device, False)
                          if run["condition"] == "train" else None)
            test_result = evaluate_without_rng_change(
                lambda: trainer.run_epoch(model, test_loader, criterion, optimizer, device, False), torch, np)
            scheduler.step()
            row = {"epoch": epoch, "lr": lr, "train_loss": train_result.loss,
                   "train_acc": train_result.acc, "val_loss": val_result.loss if val_result else None,
                   "val_acc": val_result.acc if val_result else None,
                   "test_loss": test_result.loss, "test_acc": test_result.acc}
            history.append(row)
            # One atomic commit contains history and RNG, avoiding partial-epoch
            # resume or inconsistent best-checkpoint bookkeeping after interruption.
            atomic_torch_save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "history": history,
                               "configuration": configuration, "environment": environment,
                               "rng": capture_rng(torch, np)}, last)
            write_json(out / "metrics.json", history)
            print(json.dumps(row), flush=True)
        write_json(out / "metrics.json", history)
        write_json(out / "summary.json", {"results": select_results(history, run["condition"]),
                   "epochs_completed": len(history), "configuration": configuration,
                   "warning": "Test-best scores are exploratory oracle selections, not held-out estimates."})
        print("[DONE]", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", default="/shared/g00107537/jupyter")
    p.add_argument("--output", required=True, help="New directory, outside existing compression-study outputs")
    p.add_argument("--python", default=sys.executable, help="University MASA environment Python")
    p.add_argument("--pretrained")
    p.add_argument("--wlasl-root")
    p.add_argument("--msasl-root")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=60, help="Keep 60 for the study; smaller values are smoke tests")
    p.add_argument("--seeds", type=int, nargs="+", default=[123, 456, 789])
    p.add_argument("--datasets", nargs="+", choices=["wlasl100", "msasl100"],
                   default=["wlasl100", "msasl100"])
    p.add_argument("--execute", action="store_true", help="Without this flag, print the plan only")
    p.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker_index is not None:
        manifest = json.loads((Path(args.output) / "experiment.json").read_text())
        run_worker(manifest["spec"], manifest["runs"][args.worker_index])
        return
    if args.epochs < 1 or args.workers < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Positive epochs, nonnegative workers, and distinct seeds are required")
    if len(set(args.datasets)) != len(args.datasets):
        p.error("Datasets must be distinct")
    from experiments.run_study import dataset_root
    workspace = Path(args.workspace).resolve()
    roots = {"wlasl100": str(Path(args.wlasl_root or dataset_root(workspace, "wlasl", 100)).resolve()),
             "msasl100": str(Path(args.msasl_root or dataset_root(workspace, "msasl", 100)).resolve())}
    pretrained = Path(args.pretrained or workspace / "checkpoints/pretrained_model.pth.tar").resolve()
    runs = build_runs(args)
    print(json.dumps({"runs": runs, "epochs": args.epochs, "roots": roots,
                      "pretrained": str(pretrained)}, indent=2), flush=True)
    if not args.execute:
        print("[plan only] Add --execute to launch sequential GPU runs.")
        return
    for dataset in args.datasets:
        if not Path(roots[dataset]).is_dir():
            raise FileNotFoundError(roots[dataset])
    if not pretrained.is_file():
        raise FileNotFoundError(pretrained)
    output = Path(args.output).resolve()
    check_output_directory(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = [Path(__file__).resolve()]
        for directory in ("training", "feeder", "moco", "data_prep/msasl", "data_prep/wlasl"):
            sources.extend(sorted((REPO / directory).rglob("*.py")))
        annotations = metadata_hashes(roots, args.datasets)
        spec = {"schema": 1, "epochs": args.epochs, "workers": args.workers,
                "roots": roots, "pretrained": str(pretrained), "pretrained_sha256": sha256(pretrained),
                "source_sha256": {str(path.relative_to(REPO)): sha256(path) for path in sources},
                "annotation_sha256": annotations,
                "recipe": "dense; SGD .01/.9/wd0; milestones20,40/gamma.1; batch64; T32/index; fc_dropout=None",
                "warning": "Exploratory test-selected results do not establish the authors' protocol."}
        manifest = {"spec": spec, "runs": runs}
        path = output / "experiment.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Experiment/data/source configuration changed; use a new output directory")
        write_json(path, manifest)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
        for index, run in enumerate(runs):
            directory = Path(run["directory"])
            directory.mkdir(parents=True, exist_ok=True)
            print("[RUN {}/{}] {}".format(index + 1, len(runs), directory), flush=True)
            with (directory / "run.log").open("a") as log:
                subprocess.run([args.python, "-u", str(Path(__file__).resolve()),
                                "--output", str(output), "--worker-index", str(index)],
                               cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            export_results(output, runs)
        print("[DONE] {} runs; {} evaluation rows".format(len(runs), len(export_results(output, runs))), flush=True)


if __name__ == "__main__":
    main()
