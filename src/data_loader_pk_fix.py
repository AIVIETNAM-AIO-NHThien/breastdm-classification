import os
import random
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms.functional as TF
from torchvision import transforms


class BreastDMDataset(Dataset):
    """BreastDM multi-channel slice dataset.

    Exp-1: 9 channels = VIBRANT + VIBRANT+C1 ... VIBRANT+C8
    Exp-2: 17 channels = Exp-1 channels + SUB1 ... SUB8
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        experiment: str = "Exp-1",
        augment: bool = False,
    ):
        self.root_dir = root_dir
        self.split = split
        self.experiment = experiment
        self.augment = augment

        if experiment == "Exp-1":
            self.folders = ["VIBRANT"] + [f"VIBRANT+C{i}" for i in range(1, 9)]
        elif experiment == "Exp-2":
            self.folders = (
                ["VIBRANT"]
                + [f"VIBRANT+C{i}" for i in range(1, 9)]
                + [f"SUB{i}" for i in range(1, 9)]
            )
        else:
            raise ValueError("experiment phải là 'Exp-1' hoặc 'Exp-2'.")

        self.num_channels = len(self.folders)
        self.label_dict = {"Benign": 0, "Malignant": 1}
        self.samples = self._build_samples()
        self.labels = [sample["label"] for sample in self.samples]

        if augment:
            # Cùng một phép biến đổi hình học được áp dụng đồng bộ lên toàn bộ
            # channel vì transform nhận tensor CxHxW trong một lần gọi.
            self.augmentation = transforms.Compose(
                [
                    transforms.Resize([256, 256]),
                    transforms.RandomCrop(224),
                    transforms.Resize([96, 96]),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(15),
                ]
            )
        else:
            # SVM-B và Validation/Test dùng ảnh gốc, không augmentation.
            self.augmentation = transforms.Resize([96, 96])

    def _build_samples(self) -> List[dict]:
        samples = []
        split_dir = os.path.join(self.root_dir, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Không tìm thấy thư mục split: {split_dir}")

        for label_name in sorted(os.listdir(split_dir)):
            label_dir = os.path.join(split_dir, label_name)
            if not os.path.isdir(label_dir):
                continue

            label = self.label_dict.get(label_name)
            if label is None:
                continue

            for patient_id in sorted(os.listdir(label_dir)):
                patient_path = os.path.join(label_dir, patient_id)
                if not os.path.isdir(patient_path):
                    continue

                vibrant_dir = os.path.join(patient_path, "VIBRANT")
                if not os.path.isdir(vibrant_dir):
                    continue

                slice_names = sorted(
                    filename
                    for filename in os.listdir(vibrant_dir)
                    if filename.lower().endswith((".jpg", ".jpeg", ".png"))
                )

                for slice_name in slice_names:
                    # Chỉ giữ slice có đủ tất cả channel cần thiết của experiment.
                    if all(
                        os.path.isfile(os.path.join(patient_path, folder, slice_name))
                        for folder in self.folders
                    ):
                        samples.append(
                            {
                                "patient_dir": patient_path,
                                "slice_name": slice_name,
                                "label": label,
                                "patient_id": patient_id,
                            }
                        )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_and_stack(self, patient_dir: str, slice_name: str) -> torch.Tensor:
        channels = []
        for folder in self.folders:
            image_path = os.path.join(patient_dir, folder, slice_name)
            with Image.open(image_path) as image:
                image = image.convert("L")
                image_tensor = TF.to_tensor(image)  # (1, H, W), float32 [0, 1]
            channels.append(image_tensor)
        return torch.cat(channels, dim=0)  # (C, H, W)

    @staticmethod
    def _intensity_normalize(tensor: torch.Tensor) -> torch.Tensor:
        # Tensor vẫn ở CPU tại thời điểm gọi hàm này.
        array = tensor.numpy()
        low = np.percentile(array, 0.1)
        high = np.percentile(array, 99.9)
        clipped = np.clip(array, low, high)
        mean = clipped.mean()
        std = clipped.std()
        if std == 0:
            std = 1e-8
        normalized = (clipped - mean) / std
        return torch.from_numpy(normalized).float()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = self._load_and_stack(sample["patient_dir"], sample["slice_name"])

        # Train dataset: augmentation=True.
        # Train-eval / Val / Test dataset: resize only, no augmentation.
        image = self.augmentation(image)
        image = self._intensity_normalize(image)

        return image, sample["label"]


class PKTripletBatchSampler(Sampler):
    """P-K sampler for two-class metric learning.

    Each batch contains P classes and K samples per class.
    In this project P=2 (Benign, Malignant), so each batch is balanced.
    The minority class is oversampled by repeating sample indices.

    Note: num_batches uses floor division, matching the sampler supplied by the
    user. Therefore, a remainder smaller than K is not included in that epoch.
    """

    def __init__(self, dataset, batch_size, P=2, shuffle=True, seed=None):
        if P != 2:
            raise ValueError("PKTripletBatchSampler hiện được thiết kế cho đúng 2 lớp.")
        if batch_size <= 0 or batch_size % P != 0:
            raise ValueError("batch_size phải là số dương và chia hết cho P.")

        self.dataset = dataset
        self.P = P
        self.K = batch_size // P
        self.shuffle = shuffle
        self.rng = random.Random(seed)

        if self.K < 2:
            raise ValueError("K phải >= 2 để mỗi anchor có ít nhất một positive khác.")

        self.class_indices = {}
        for index, label in enumerate(self.dataset.labels):
            self.class_indices.setdefault(int(label), []).append(index)

        if 0 not in self.class_indices or 1 not in self.class_indices:
            raise ValueError(
                "Dataset phải có đủ hai lớp (0=Benign, 1=Malignant) cho PK sampler."
            )

        if len(self.class_indices[0]) < 2 or len(self.class_indices[1]) < 2:
            raise ValueError("Mỗi lớp cần ít nhất 2 mẫu để tạo positive pairs.")

        self.max_len = max(len(indices) for indices in self.class_indices.values())
        self.num_batches = self.max_len // self.K
        if self.num_batches < 1:
            raise ValueError("Không đủ mẫu để tạo một batch P-K.")

    def __iter__(self):
        indices_dict = {label: indices.copy() for label, indices in self.class_indices.items()}

        # Oversampling CHỈ được áp dụng trên loader dùng huấn luyện FusionM.
        for label in indices_dict:
            if len(indices_dict[label]) < self.max_len:
                indices_dict[label] = self._oversample(
                    indices_dict[label], self.max_len
                )
            if self.shuffle:
                self.rng.shuffle(indices_dict[label])

        batches = []
        labels_in_order = sorted(indices_dict.keys())
        for batch_index in range(self.num_batches):
            start = batch_index * self.K
            end = start + self.K
            batch = []

            for label in labels_in_order:
                batch.extend(indices_dict[label][start:end])

            if len(batch) != self.P * self.K:
                raise RuntimeError(
                    f"Batch {batch_index} có {len(batch)} mẫu, "
                    f"mong đợi {self.P * self.K}."
                )

            if self.shuffle:
                self.rng.shuffle(batch)
            batches.append(batch)

        if self.shuffle:
            self.rng.shuffle(batches)

        yield from batches

    @staticmethod
    def _oversample(indices, target_len):
        if not indices:
            raise ValueError("Không thể oversample một lớp không có mẫu.")
        oversampled = []
        while len(oversampled) < target_len:
            oversampled.extend(indices)
        return oversampled[:target_len]

    def __len__(self):
        return self.num_batches


def _worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _class_counts(labels):
    labels = np.asarray(labels, dtype=np.int64)
    return {
        "Benign": int(np.sum(labels == 0)),
        "Malignant": int(np.sum(labels == 1)),
    }


def create_dataloaders(
    root_dir: str,
    experiment: str = "Exp-1",
    batch_size: int = 16,
    num_workers: int = 4,
    use_triplet: bool = False,
    seed: int = 8,
):
    """Create four loaders for the SVM-B training pipeline.

    Returns:
        train_loader:      P-K sampling + augmentation; used only for FusionM training.
        train_eval_loader: original Train samples once each, no augmentation;
                           used only to extract embeddings for SVM-B.
        val_loader:        original Validation samples, no augmentation; evaluation only.
        test_loader:       original Test samples, no augmentation; final evaluation only.
    """

    # Loader A: P-K + augmentation for updating FusionM.
    train_dataset = BreastDMDataset(
        root_dir=root_dir,
        split="train",
        experiment=experiment,
        augment=True,
    )

    # Loader B: original Train distribution, each dataset index exactly once.
    # No PK sampler, no oversampling, no augmentation, no dropped last batch.
    train_eval_dataset = BreastDMDataset(
        root_dir=root_dir,
        split="train",
        experiment=experiment,
        augment=False,
    )

    val_dataset = BreastDMDataset(
        root_dir=root_dir,
        split="val",
        experiment=experiment,
        augment=False,
    )
    test_dataset = BreastDMDataset(
        root_dir=root_dir,
        split="test",
        experiment=experiment,
        augment=False,
    )

    if len(train_dataset) != len(train_eval_dataset):
        raise RuntimeError(
            "Train dataset và Train-eval dataset không khớp số lượng mẫu."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    if use_triplet:
        sampler = PKTripletBatchSampler(
            train_dataset,
            batch_size=batch_size,
            P=2,
            shuffle=True,
            seed=seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            worker_init_fn=_worker_init_fn,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True,
            worker_init_fn=_worker_init_fn,
            generator=generator,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
        )

    # Crucial SVM-B loader: sequential, non-oversampled, non-augmented.
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=_worker_init_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=_worker_init_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        worker_init_fn=_worker_init_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    return train_loader, train_eval_loader, val_loader, test_loader


if __name__ == "__main__":
    root = "/kaggle/input/roi-classification"
    train_loader, train_eval_loader, val_loader, test_loader = create_dataloaders(
        root_dir=root,
        experiment="Exp-2",
        batch_size=32,
        num_workers=2,
        use_triplet=True,
        seed=8,
    )

    print("Train samples (original):", len(train_eval_loader.dataset))
    print("Train samples used per P-K epoch:", len(train_loader) * 32)
    print("Train-eval samples (SVM-B):", len(train_eval_loader.dataset))
    print("Val samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))
    print("P-K batch shape:", tuple(images.shape))
    print("P-K batch class counts:", _class_counts(labels.numpy()))

    eval_images, eval_labels = next(iter(train_eval_loader))
    print("SVM-B batch shape:", tuple(eval_images.shape))
    print("SVM-B first batch class counts:", _class_counts(eval_labels.numpy()))
