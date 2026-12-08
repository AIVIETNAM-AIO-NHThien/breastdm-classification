"""Optuna HPO for FusionM + Semi-hard Triplet Loss + SVM-B.

SVM-B protocol:
- FusionM is trained with the P-K augmented train_loader.
- SVM is fitted on embeddings extracted from train_eval_loader:
  each original Train slice once, no oversampling, no augmentation.
- Validation is used only to calculate validation AUC for trial/epoch selection.
- Test data is not loaded or evaluated by this Optuna script.

Example:
    conda run --no-capture-output -n py39 python -u optuna_triplet_svm_b.py \
        --data-root /kaggle/input/roi-classification \
        --experiment Exp-1 --n-trials 25 --timeout 14400
"""

from __future__ import annotations

import argparse
import gc
import os
import random
from typing import Tuple

import joblib
import numpy as np
import optuna
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from data_loader_pk_fix import create_dataloaders
from Fusion_triplet_new import FusionM


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optuna for FusionM + Triplet Loss + SVM-B (original Train data)"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="/kaggle/input/roi-classification",
        help="Root folder containing train/val/test.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="Exp-1",
        choices=["Exp-1", "Exp-2"],
        help="Exp-1 uses 9 channels; Exp-2 uses 17 channels.",
    )
    parser.add_argument("--vit-path", type=str, default="./model/vit_base_patch16_224_in21k.pth")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--n-trials", type=int, default=25)
    parser.add_argument("--timeout", type=int, default=14400, help="Optuna timeout in seconds.")
    parser.add_argument("--study-name", type=str, default=None)
    parser.add_argument("--storage", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="optuna_results_svm_b")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


ARGS = parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Bạn yêu cầu CUDA nhưng torch.cuda.is_available() == False.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = resolve_device(ARGS.device)
IN_CHANNELS = 9 if ARGS.experiment == "Exp-1" else 17


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_classes(labels: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    return {
        "Benign": int(np.sum(labels == 0)),
        "Malignant": int(np.sum(labels == 1)),
    }


def batch_semihard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Same semi-hard triplet objective used by the SVM-B training script."""
    pairwise_dist = torch.cdist(embeddings, embeddings, p=2)
    batch_indices = torch.arange(len(labels), device=embeddings.device)
    loss = embeddings.sum() * 0.0
    num_triplets = 0

    for index in range(len(labels)):
        anchor_label = labels[index]
        positive_mask = (labels == anchor_label) & (batch_indices != index)
        negative_mask = labels != anchor_label

        if not positive_mask.any() or not negative_mask.any():
            continue

        hardest_positive_dist = pairwise_dist[index][positive_mask].max()
        negative_distances = pairwise_dist[index][negative_mask]
        semi_hard_mask = (
            (negative_distances > hardest_positive_dist)
            & (negative_distances < hardest_positive_dist + margin)
        )

        if not semi_hard_mask.any():
            continue

        hardest_semihard_dist = negative_distances[semi_hard_mask].min()
        loss = loss + F.relu(
            hardest_positive_dist - hardest_semihard_dist + margin
        )
        num_triplets += 1

    if num_triplets > 0:
        loss = loss / num_triplets

    return loss


def train_one_epoch(
    model: torch.nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    device: torch.device,
    margin: float,
) -> float:
    """Train FusionM using P-K sampling + augmentation."""
    model.train()
    loss_sum = 0.0
    sampled_count = 0

    for data, target in train_loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        embeddings = model(data, return_embedding=True)
        loss = batch_semihard_triplet_loss(embeddings, target, margin)
        loss.backward()
        optimizer.step()

        batch_count = int(data.size(0))
        loss_sum += float(loss.detach().item()) * batch_count
        sampled_count += batch_count

    return loss_sum / max(sampled_count, 1)


def extract_embeddings(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract embeddings in eval mode; loader determines sampling/augmentation policy."""
    model.eval()
    embedding_batches = []
    label_batches = []

    with torch.inference_mode():
        for data, target in loader:
            data = data.to(device, non_blocking=True)
            embedding = model(data, return_embedding=True)
            embedding_batches.append(embedding.cpu().numpy())
            label_batches.append(target.numpy())

    if not embedding_batches:
        raise RuntimeError(f"Không có dữ liệu trong {split_name} loader.")

    X = np.concatenate(embedding_batches, axis=0)
    y = np.concatenate(label_batches, axis=0).astype(np.int64)

    # Critical SVM-B check: every original Train slice is extracted exactly once.
    if split_name == "SVM-B original Train" and len(X) != len(loader.dataset):
        raise RuntimeError(
            f"SVM-B nhận {len(X)} embeddings nhưng Train dataset có "
            f"{len(loader.dataset)} mẫu. Kiểm tra train_eval_loader."
        )

    if X.shape[1] != model_embedding_dim(model):
        raise RuntimeError(
            f"Embedding dimension không đúng: X có shape {X.shape}."
        )

    return X, y


def model_embedding_dim(model: torch.nn.Module) -> int:
    """Read embedding dimension from the final Linear layer of embedding_head."""
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    embedding_head = getattr(base_model, "embedding_head", None)
    if embedding_head is None:
        raise AttributeError("FusionM không có thuộc tính embedding_head.")
    for layer in reversed(list(embedding_head.modules())):
        if isinstance(layer, torch.nn.Linear):
            return int(layer.out_features)
    raise AttributeError("Không tìm thấy nn.Linear cuối trong embedding_head.")


def fit_svm_b_and_get_val_auc(
    model: torch.nn.Module,
    train_eval_loader,
    val_loader,
    device: torch.device,
    svm_c: float,
) -> Tuple[float, SVC]:
    """Fit SVM-B on original Train embeddings and score on Validation."""
    X_train, y_train = extract_embeddings(
        model, train_eval_loader, device, "SVM-B original Train"
    )
    X_val, y_val = extract_embeddings(model, val_loader, device, "Validation")

    svm = SVC(
        kernel="rbf",
        C=svm_c,
        probability=True,
        random_state=42,
        class_weight=None,
    )
    svm.fit(X_train, y_train)

    malignant_column = np.flatnonzero(svm.classes_ == 1)
    if malignant_column.size != 1:
        raise RuntimeError(f"Không tìm thấy label 1 trong SVM classes_: {svm.classes_}")

    val_probabilities = svm.predict_proba(X_val)[:, int(malignant_column[0])]
    val_auc = float(roc_auc_score(y_val, val_probabilities))
    return val_auc, svm


def objective(trial: optuna.Trial) -> float:
    """One Optuna trial: train FusionM, fit SVM-B, maximize best Validation AUC."""
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    triplet_margin = trial.suggest_float("triplet_margin", 0.3, 1.0, step=0.1)
    embedding_dim = trial.suggest_categorical("embedding_dim", [128, 256, 512])
    svm_c = trial.suggest_float("svm_C", 0.05, 1.0, log=True)
    epochs = trial.suggest_int("epochs", 10, 20, step=5)

    # Tune both dropout probabilities supported by FusionM.__init__.
    # The supplied FusionM defaults are dropout_fusion=0.0 and dropout_emb=0.1,
    # and both defaults are included in these search spaces.
    dropout_fusion = trial.suggest_float(
        "dropout_fusion", 0.0, 0.5, step=0.1
    )
    dropout_emb = trial.suggest_float(
        "dropout_emb", 0.0, 0.5, step=0.1
    )

    trial_seed = ARGS.seed + trial.number
    set_seed(trial_seed)

    print("\n" + "=" * 68, flush=True)
    print(f"OPTUNA TRIAL {trial.number} | {ARGS.experiment} | device={DEVICE}", flush=True)
    print(
        f"lr={lr:.6g}, weight_decay={weight_decay:.6g}, batch={batch_size}, "
        f"margin={triplet_margin:.2f}, embedding={embedding_dim}, "
        f"svm_C={svm_c:.5g}, epochs={epochs}",
        flush=True,
    )
    print(
        f"dropout_fusion={dropout_fusion:.1f}, dropout_emb={dropout_emb:.1f}",
        flush=True,
    )

    # Four loaders from data_loader_pk.py:
    # train_loader      = P-K + oversampling + augmentation (FusionM only)
    # train_eval_loader = original Train once, no augmentation (SVM-B)
    # val_loader        = Validation only; never used to fit SVM
    # test_loader       = deliberately not iterated during HPO
    train_loader, train_eval_loader, val_loader, _test_loader = create_dataloaders(
        root_dir=ARGS.data_root,
        experiment=ARGS.experiment,
        batch_size=batch_size,
        num_workers=ARGS.num_workers,
        use_triplet=True,
        seed=trial_seed,
    )

    model = None
    optimizer = None
    try:
        model = FusionM(
            num_classes=2,
            in_c=IN_CHANNELS,
            load_vit=True,
            embedding_dim=embedding_dim,
            vit_path=ARGS.vit_path,
            dropout_fusion=dropout_fusion,
            dropout_emb=dropout_emb,
        ).to(DEVICE)

        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
        )

        best_val_auc = 0.0
        best_epoch = -1

        for epoch in range(1, epochs + 1):
            # Match the LR schedule in Train_triplet_new_version.py (SVM-B).
            current_lr = max(lr * (0.5 ** (epoch // 20)), 1e-5)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            average_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                DEVICE,
                triplet_margin,
            )

            # SVM-B: refit SVM using original Train embeddings, once per slice.
            val_auc, _svm = fit_svm_b_and_get_val_auc(
                model,
                train_eval_loader,
                val_loader,
                DEVICE,
                svm_c,
            )

            print(
                f"Trial {trial.number} | Epoch {epoch}/{epochs} | "
                f"lr={current_lr:.6g} | triplet_loss={average_loss:.5f} | "
                f"SVM-B Val AUC={val_auc:.5f}",
                flush=True,
            )

            trial.report(val_auc, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(
                    f"Trial {trial.number} pruned at epoch {epoch}, Val AUC={val_auc:.5f}"
                )

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch

        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("trial_seed", trial_seed)
        trial.set_user_attr("svm_strategy", "SVM-B original Train, no oversampling, no augmentation")
        return best_val_auc

    finally:
        # Release GPU/RAM between trials, including when Optuna prunes a trial.
        if optimizer is not None:
            del optimizer
        if model is not None:
            del model
        del train_loader, train_eval_loader, val_loader, _test_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    os.makedirs(ARGS.output_dir, exist_ok=True)

    # Use a new study name so old trials (where dropout was fixed) are not
    # mixed with the new search space that includes both dropout parameters.
    study_name = ARGS.study_name or f"fusionm_triplet_svm_b_dropout_{ARGS.experiment.lower()}"
    storage = ARGS.storage or f"sqlite:///{study_name}.db"

    print("=" * 68)
    print("OPTUNA: FusionM + Semi-hard Triplet Loss + SVM-B")
    print("=" * 68)
    print(f"Experiment: {ARGS.experiment} ({IN_CHANNELS} input channels)")
    print(f"Data root: {ARGS.data_root}")
    print(f"Device: {DEVICE}")
    print(f"Trials: {ARGS.n_trials}; timeout: {ARGS.timeout}s")
    print("SVM-B: train original samples once, no oversampling, no augmentation")
    print("Validation: evaluation only; Test is not used during Optuna")
    print("Dropout search: dropout_fusion=[0.0, 0.5] step=0.1; dropout_emb=[0.0, 0.5] step=0.1")
    print(f"Study: {study_name}")
    print(f"Storage: {storage}")
    print("=" * 68, flush=True)

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=ARGS.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    study.optimize(
        objective,
        n_trials=ARGS.n_trials,
        timeout=ARGS.timeout,
        n_jobs=1,  # One GPU: avoid concurrent trials competing for VRAM.
        gc_after_trial=True,
    )

    completed_trials = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed_trials:
        raise RuntimeError("Optuna chưa có trial COMPLETE; không có best_params để xuất.")

    best_trial = study.best_trial
    print("\n" + "=" * 68)
    print("BEST OPTUNA RESULT – SVM-B")
    print("=" * 68)
    print(f"Best Validation AUC: {best_trial.value:.5f}")
    print(f"Best epoch within trial: {best_trial.user_attrs.get('best_epoch', 'N/A')}")
    print(f"Trial seed: {best_trial.user_attrs.get('trial_seed', 'N/A')}")
    for name, value in best_trial.params.items():
        print(f"{name}: {value}")

    # Save trials table, including parameters, objective values and trial states.
    csv_path = os.path.join(
        ARGS.output_dir,
        f"optuna_results_{ARGS.experiment.lower()}_svm_b.csv",
    )
    study.trials_dataframe().to_csv(csv_path, index=False)
    print(f"\nSaved Optuna results: {csv_path}")

    # Print a command that matches Train_triplet_new_version.py (SVM-B).
    best = best_trial.params
    best_seed = int(best_trial.user_attrs.get("trial_seed", ARGS.seed))
    final_save_dir = f"/kaggle/working/checkpoints_svm_b/{ARGS.experiment}"

    print("\n" + "=" * 68)
    print("TRAIN COMMAND USING THE BEST OPTUNA PARAMETERS (SVM-B)")
    print("=" * 68)
    print(
        "\n".join(
            [
                "conda run --no-capture-output -n py39 python -u Train_triplet_new_version.py \\",
                f"    --data-root {ARGS.data_root} \\",
                f"    --experiment {ARGS.experiment} \\",
                f"    --batch-size {best['batch_size']} \\",
                f"    --epochs {best['epochs']} \\",
                f"    --seed {best_seed} \\",
                f"    --lr {best['lr']:.8g} \\",
                f"    --weight-decay {best['weight_decay']:.8g} \\",
                f"    --svm-C {best['svm_C']:.8g} \\",
                f"    --triplet-margin {best['triplet_margin']} \\",
                f"    --embedding-dim {best['embedding_dim']} \\",
                f"    --dropout-fusion {best['dropout_fusion']:.1f} \\",
                f"    --dropout-emb {best['dropout_emb']:.1f} \\",
                "    --load-vit \\",
                f"    --vit-path {ARGS.vit_path} \\",
                f"    --save-dir {final_save_dir} \\",
                f"    --num-workers {ARGS.num_workers}",
            ]
        )
    )
    print("=" * 68)
    print(
        f"Best dropout: fusion={best['dropout_fusion']:.1f}, "
        f"embedding={best['dropout_emb']:.1f}"
    )
    print("Optuna maximizes Validation AUC; it does not evaluate the Test split.")


if __name__ == "__main__":
    main()
