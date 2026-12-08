import argparse
import os
import random
import shutil
from collections import Counter

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.svm import SVC

from data_loader_pk_fix import create_dataloaders
from Fusion_triplet_new import FusionM


# -----------------------------------------------------------------------------
# Command-line arguments
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="FusionM Triplet training + SVM-B (original Train embeddings)"
)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--num_class", type=int, default=2)
parser.add_argument(
    "--experiment", type=str, default="Exp-1", choices=["Exp-1", "Exp-2"]
)
parser.add_argument("--data-root", type=str, required=True)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--lr", type=float, default=0.0003)
parser.add_argument("--momentum", type=float, default=0.9)
parser.add_argument("--weight-decay", type=float, default=0.0005)
parser.add_argument("--load-vit", action="store_true", default=True)
parser.add_argument(
    "--vit-path",
    type=str,
    default="./model/vit_base_patch16_224_in21k.pth",
)
parser.add_argument("--save-dir", type=str, default="checkpoints")
parser.add_argument("--num-workers", type=int, default=2)
parser.add_argument("--triplet-margin", type=float, nargs="+", default=[1.0])
parser.add_argument("--embedding-dim", type=int, default=512)
parser.add_argument("--svm-C", type=float, default=0.05)
parser.add_argument("--seed", type=int, default=8)

args = parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(args.seed)

# CUDA_VISIBLE_DEVICES is ideally set before importing torch. Here --gpu is
# retained for compatibility with the existing script; the default is GPU 0.
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

if args.experiment == "Exp-1":
    in_channels = 9
else:
    in_channels = 17

# Four loaders:
# 1) train_loader: P-K + augmentation -> update FusionM
# 2) train_eval_loader: original Train, once per sample, no augmentation -> SVM-B
# 3) val_loader: validation only
# 4) test_loader: final test evaluation
(
    train_loader,
    train_eval_loader,
    val_loader,
    test_loader,
) = create_dataloaders(
    root_dir=args.data_root,
    experiment=args.experiment,
    batch_size=args.batch_size,
    num_workers=args.num_workers,
    use_triplet=True,
    seed=args.seed,
)


def count_classes(labels):
    counts = Counter(np.asarray(labels, dtype=np.int64).tolist())
    return {
        "Benign": counts.get(0, 0),
        "Malignant": counts.get(1, 0),
    }


print(f"Train dataset (original): {len(train_eval_loader.dataset)}", flush=True)
print(
    f"Train P-K batches: {len(train_loader)} "
    f"({len(train_loader) * args.batch_size} sampled items/epoch)",
    flush=True,
)
print(
    f"Train SVM-B samples (each original slice once): "
    f"{len(train_eval_loader.dataset)}",
    flush=True,
)
print(
    f"Train SVM-B class distribution: "
    f"{count_classes(train_eval_loader.dataset.labels)}",
    flush=True,
)
print(f"Val samples:  {len(val_loader.dataset)}", flush=True)
print(f"Test samples: {len(test_loader.dataset)}", flush=True)


# -----------------------------------------------------------------------------
# Semi-hard triplet loss (kept consistent with the supplied training code)
# -----------------------------------------------------------------------------
def batch_semihard_triplet_loss(embeddings, labels, margin):
    pairwise_dist = torch.cdist(embeddings, embeddings, p=2)
    loss = torch.tensor(
        0.0, device=embeddings.device, dtype=embeddings.dtype
    )
    num_triplets = 0
    device_local = embeddings.device
    batch_indices = torch.arange(len(labels), device=device_local)

    for i in range(len(labels)):
        anchor_label = labels[i]
        positive_mask = (labels == anchor_label) & (batch_indices != i)
        negative_mask = labels != anchor_label

        if not positive_mask.any() or not negative_mask.any():
            continue

        hardest_positive_dist = pairwise_dist[i][positive_mask].max()
        negative_distances = pairwise_dist[i][negative_mask]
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
    else:
        # Preserve a valid computational graph and return zero loss.
        loss = embeddings.sum() * 0.0

    return loss


# -----------------------------------------------------------------------------
# One epoch of FusionM training: P-K sampler + augmentation
# -----------------------------------------------------------------------------
def train_one_epoch(epoch, model, loader, optimizer, device_local, margin):
    model.train()
    total_loss = 0.0
    total_samples_processed = 0

    for batch_idx, (data, target) in enumerate(loader):
        data = data.to(device_local, non_blocking=True)
        target = target.to(device_local, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        embeddings = model(data, return_embedding=True)
        loss = batch_semihard_triplet_loss(embeddings, target, margin)
        loss.backward()
        optimizer.step()

        batch_size_actual = data.size(0)
        total_loss += loss.detach().item() * batch_size_actual
        total_samples_processed += batch_size_actual

        if batch_idx % 10 == 0:
            processed = total_samples_processed
            total_expected = len(loader) * loader.batch_sampler.batch_size if hasattr(
                loader.batch_sampler, "batch_size"
            ) else len(loader) * batch_size_actual
            progress = 100.0 * (batch_idx + 1) / max(len(loader), 1)
            print(
                f"Train Epoch: {epoch} [{processed}/{total_expected} "
                f"({progress:.0f}%)]\tLoss: {loss.detach().item():.6f}",
                flush=True,
            )

    average_loss = total_loss / max(total_samples_processed, 1)
    print(
        f"Train Epoch: {epoch} - Avg triplet loss: {average_loss:.4f} "
        f"(processed {total_samples_processed} sampled items)",
        flush=True,
    )
    return average_loss


# -----------------------------------------------------------------------------
# Embedding extraction helper
# -----------------------------------------------------------------------------
def extract_embeddings(model, loader, device_local, description):
    """Extract embeddings without augmentation/oversampling if loader is SVM-B."""
    model.eval()
    embeddings_list = []
    labels_list = []

    with torch.inference_mode():
        for batch_idx, (data, target) in enumerate(loader):
            data = data.to(device_local, non_blocking=True)
            embedding = model(data, return_embedding=True)
            embeddings_list.append(embedding.cpu().numpy())
            labels_list.append(target.numpy())

    if not embeddings_list:
        raise RuntimeError(f"Không có dữ liệu để trích xuất embedding: {description}")

    X = np.concatenate(embeddings_list, axis=0)
    y = np.concatenate(labels_list, axis=0).astype(np.int64)

    if len(X) != len(loader.dataset):
        raise RuntimeError(
            f"{description}: nhận {len(X)} embeddings nhưng Dataset có "
            f"{len(loader.dataset)} mẫu. Kiểm tra sampler/drop_last."
        )

    print(
        f"{description}: extracted {len(X)} embeddings, "
        f"shape={X.shape}, class_counts={count_classes(y)}",
        flush=True,
    )
    return X, y


# -----------------------------------------------------------------------------
# Load saved model + SVM and evaluate on a loader
# -----------------------------------------------------------------------------
def evaluate_with_saved_checkpoints(
    model_path,
    svm_path,
    evaluation_loader,
    in_channels,
    args,
    device_local,
    target_name="Val",
):
    print(f"Loading FusionM checkpoint for {target_name}...", flush=True)

    model_test = FusionM(
        num_classes=args.num_class,
        in_c=in_channels,
        load_vit=False,
        embedding_dim=args.embedding_dim,
        vit_path=args.vit_path,
    )
    state_dict = torch.load(model_path, map_location="cpu")
    model_test.load_state_dict(state_dict, strict=True)
    model_test = model_test.to(device_local)

    if len(args.gpu.split(",")) > 1 and device_local.type == "cuda":
        model_test = torch.nn.DataParallel(
            model_test,
            device_ids=list(range(len(args.gpu.split(",")))),
        )
    model_test.eval()

    print(f"Loading SVM checkpoint for {target_name}...", flush=True)
    clf = joblib.load(svm_path)

    X_eval, y_eval = extract_embeddings(
        model_test, evaluation_loader, device_local, f"{target_name} embeddings"
    )

    y_pred = clf.predict(X_eval)
    positive_class_index = np.where(clf.classes_ == 1)[0]
    if len(positive_class_index) != 1:
        raise ValueError(
            f"Không tìm thấy class 1 (Malignant) trong clf.classes_: {clf.classes_}"
        )
    y_proba = clf.predict_proba(X_eval)[:, int(positive_class_index[0])]

    acc = accuracy_score(y_eval, y_pred) * 100.0
    auc = roc_auc_score(y_eval, y_proba)
    cm = confusion_matrix(y_eval, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    print(
        f"{target_name} set (SVM-B): Acc: {acc:.2f}%, AUC: {auc:.4f}, "
        f"Sens: {sensitivity:.4f}, Spec: {specificity:.4f}",
        flush=True,
    )
    print("Confusion Matrix:")
    print(cm)

    if target_name == "Test":
        print(
            classification_report(
                y_eval,
                y_pred,
                labels=[0, 1],
                target_names=["Benign", "Malignant"],
                digits=4,
                zero_division=0,
            )
        )

    del model_test
    if device_local.type == "cuda":
        torch.cuda.empty_cache()

    return acc, auc, sensitivity, specificity


# -----------------------------------------------------------------------------
# Main experiment for one triplet margin
# -----------------------------------------------------------------------------
def train_with_margin(
    margin,
    args,
    train_loader,
    train_eval_loader,
    val_loader,
    test_loader,
    in_channels,
    device_local,
):
    print("\n" + "=" * 60, flush=True)
    print(f"   BẮT ĐẦU HUẤN LUYỆN VỚI MARGIN = {margin}", flush=True)
    print("=" * 60, flush=True)
    print(
        "SVM strategy: SVM-B (original Train samples, no oversampling, no augmentation)",
        flush=True,
    )

    save_dir = os.path.join(args.save_dir, f"margin_{margin}")
    os.makedirs(save_dir, exist_ok=True)

    model = FusionM(
        num_classes=args.num_class,
        in_c=in_channels,
        load_vit=args.load_vit,
        embedding_dim=args.embedding_dim,
        vit_path=args.vit_path,
    ).to(device_local)

    if len(args.gpu.split(",")) > 1 and device_local.type == "cuda":
        model = torch.nn.DataParallel(
            model,
            device_ids=list(range(len(args.gpu.split(",")))),
        )

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    best_val_auc = 0.0
    best_epoch = -1

    best_model_path = os.path.join(
        save_dir, f"best_model_triplet_only_{args.experiment}.pth"
    )
    best_svm_path = os.path.join(save_dir, f"best_svm_{args.experiment}.pkl")

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====", flush=True)

        current_lr = max(args.lr * (0.5 ** (epoch // 20)), 1e-5)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_lr
        print(f"Learning rate: {current_lr:.6f}", flush=True)

        # STEP 1: Train FusionM using P-K sampling + augmentation.
        train_loss = train_one_epoch(
            epoch, model, train_loader, optimizer, device_local, margin
        )

        # STEP 2: Save current FusionM checkpoint.
        current_model_path = os.path.join(save_dir, "current_model.pth")
        model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
        torch.save(model_to_save.state_dict(), current_model_path)
        print(f"Model checkpoint saved: {current_model_path}", flush=True)

        # STEP 3: Extract SVM-B embeddings from original Train data.
        # This loader is sequential and has no PK sampler, oversampling or augmentation.
        print("Extracting original Train embeddings for SVM-B...", flush=True)
        X_train, y_train = extract_embeddings(
            model,
            train_eval_loader,
            device_local,
            "SVM-B original Train",
        )

        # Defensive check: SVM-B must see each original Train sample once.
        if len(X_train) != len(train_eval_loader.dataset):
            raise RuntimeError("SVM-B không nhận đúng một embedding cho mỗi mẫu Train gốc.")

        # STEP 4: Fit and save SVM on original Train embeddings.
        print("Fitting SVM-B on original Train distribution...", flush=True)
        clf = SVC(
            kernel="rbf",
            C=args.svm_C,
            probability=True,
            random_state=42,
            class_weight=None,
        )
        clf.fit(X_train, y_train)

        current_svm_path = os.path.join(save_dir, "current_svm.pkl")
        joblib.dump(clf, current_svm_path)
        print(f"SVM-B checkpoint saved: {current_svm_path}", flush=True)

        # STEP 5: Reload both saved checkpoints.
        print("Loading current Model and SVM for Validation evaluation...", flush=True)

        # STEP 6: Validation is used only for evaluation / best checkpoint selection.
        val_acc, val_auc, val_sens, val_spec = evaluate_with_saved_checkpoints(
            current_model_path,
            current_svm_path,
            val_loader,
            in_channels,
            args,
            device_local,
            target_name="Val",
        )

        # STEP 7: Keep only the best model/SVM pair; delete temporary pair otherwise.
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch

            # os.replace moves/replaces the files on the same filesystem.
            os.replace(current_model_path, best_model_path)
            os.replace(current_svm_path, best_svm_path)

            print(
                f"*** Best FusionM + SVM-B saved: epoch={epoch}, "
                f"Val AUC={val_auc:.4f}, Acc={val_acc:.2f}% ***",
                flush=True,
            )
        else:
            for temporary_path in (current_model_path, current_svm_path):
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
            print(
                f"No improvement. Temporary checkpoints deleted. "
                f"Best Val AUC={best_val_auc:.4f} at epoch {best_epoch}",
                flush=True,
            )

    print(
        f"\nTraining finished for margin={margin}. "
        f"Best Validation AUC={best_val_auc:.4f} at epoch {best_epoch}",
        flush=True,
    )

    # Final Test evaluation: run once after model/SVM selection is complete.
    print("\nLoading Best FusionM + SVM-B for final Test evaluation...", flush=True)
    if os.path.exists(best_model_path) and os.path.exists(best_svm_path):
        test_acc, test_auc, test_sens, test_spec = evaluate_with_saved_checkpoints(
            best_model_path,
            best_svm_path,
            test_loader,
            in_channels,
            args,
            device_local,
            target_name="Test",
        )
        print("\nFinal Test Results (SVM-B):", flush=True)
        print(f"Accuracy:    {test_acc:.2f}%", flush=True)
        print(f"AUC:         {test_auc:.4f}", flush=True)
        print(f"Sensitivity: {test_sens:.4f}", flush=True)
        print(f"Specificity: {test_spec:.4f}", flush=True)
    else:
        raise FileNotFoundError(
            "Không tìm thấy Best Model/Best SVM. "
            "Kiểm tra Validation AUC và thư mục checkpoint."
        )

    results_path = os.path.join(save_dir, "results.txt")
    with open(results_path, "w", encoding="utf-8") as result_file:
        result_file.write("SVM strategy: SVM-B (original Train, no oversampling, no augmentation)\n")
        result_file.write(f"Experiment: {args.experiment}\n")
        result_file.write(f"Margin: {margin}\n")
        result_file.write(f"Embedding dimension: {args.embedding_dim}\n")
        result_file.write(f"SVM C: {args.svm_C}\n")
        result_file.write(f"Best validation AUC: {best_val_auc:.6f} at epoch {best_epoch}\n")
        result_file.write(f"Final Test Accuracy: {test_acc:.4f}\n")
        result_file.write(f"Final Test AUC: {test_auc:.6f}\n")
        result_file.write(f"Final Test Sensitivity: {test_sens:.6f}\n")
        result_file.write(f"Final Test Specificity: {test_spec:.6f}\n")

    print(f"Results saved to {results_path}", flush=True)


def main():
    print(f"Will run with margins: {args.triplet_margin}", flush=True)
    for margin in args.triplet_margin:
        train_with_margin(
            margin=margin,
            args=args,
            train_loader=train_loader,
            train_eval_loader=train_eval_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            in_channels=in_channels,
            device_local=device,
        )


if __name__ == "__main__":
    main()
