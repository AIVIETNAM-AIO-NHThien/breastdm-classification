import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision import transforms
from typing import Tuple, List
import random


class BreastDMDataset(Dataset):
    """
    - Exp-1: 9 kênh (VIBRANT + VIBRANT+C1 ... +C8)
    - Exp-2: 17 kênh (VIBRANT + 8 post-contrast + 8 subtraction)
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
            self.folders = ["VIBRANT"] + [f"VIBRANT+C{i}" for i in range(1, 9)] + [f"SUB{i}" for i in range(1, 9)]
        else:
            raise ValueError("Experiment phải là 'Exp-1' hoặc 'Exp-2'")

        self.num_channels = len(self.folders)
        self.label_dict = {"Benign": 0, "Malignant": 1}
        self.samples = self._build_samples()

        # Lưu danh sách nhãn để sampler dùng
        self.labels = [s["label"] for s in self.samples]

        if augment:
            self.augmentation = transforms.Compose([
                transforms.Resize([256, 256]),
                transforms.RandomCrop(224),
                transforms.Resize([96, 96]),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
            ])
        else:
            self.augmentation = transforms.Compose([
                transforms.Resize([96, 96]),
            ])

    def _build_samples(self) -> List[dict]:
        samples = []
        split_dir = os.path.join(self.root_dir, self.split)
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Không tìm thấy thư mục split: {split_dir}")
        # Duyệt qua label name (Benign, Malignant)
        for label_name in sorted(os.listdir(split_dir)):
            label_dir = os.path.join(split_dir, label_name)
            if not os.path.isdir(label_dir):
                continue
            label = self.label_dict.get(label_name)
            if label is None:
                continue
            # Duyệt qua từng patient_id trong label_dir
            for patient_id in sorted(os.listdir(label_dir)):
                patient_path = os.path.join(label_dir, patient_id)
                if not os.path.isdir(patient_path):
                    continue
                # Kiểm tra xem thư mục VIBRANT có tồn tại không
                vibrant_dir = os.path.join(patient_path, "VIBRANT")
                if not os.path.exists(vibrant_dir):
                    continue
                # Lấy danh sách các slice từ thư mục VIBRANT
                slice_names = sorted(
                    f for f in os.listdir(vibrant_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                )
                # Kiểm tra xem tất cả các kênh có tồn tại cho mỗi slice không
                for slice_name in slice_names:
                    valid = True
                    for folder in self.folders:
                        img_path = os.path.join(patient_path, folder, slice_name)
                        if not os.path.exists(img_path):
                            valid = False
                            break
                    if valid:
                        samples.append({
                            "patient_dir": patient_path,
                            "slice_name": slice_name,
                            "label": label,
                        })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_and_stack(self, patient_dir: str, slice_name: str) -> torch.Tensor:
        channels = []
        # Duyệt qua từng folder trong folders được định nghĩa bên trên
        for folder in self.folders:
            # Tạo đường dẫn đầy đủ đến ảnh
            img_path = os.path.join(patient_dir, folder, slice_name)
            img = Image.open(img_path).convert("L")
            img_tensor = TF.to_tensor(img)  # (1, H, W)
            channels.append(img_tensor)
        return torch.cat(channels, dim=0)  # (C, H, W)

    def _intensity_normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = tensor.numpy()
        low = np.percentile(arr, 0.1)
        high = np.percentile(arr, 99.9)
        arr_clipped = np.clip(arr, low, high)
        mean = arr_clipped.mean()
        std = arr_clipped.std()
        if std == 0:
            std = 1e-8
        arr_norm = (arr_clipped - mean) / std
        return torch.from_numpy(arr_norm).float()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[index]
        patient_dir = sample["patient_dir"]
        slice_name = sample["slice_name"]
        label = sample["label"]

        # 1. Đọc và xếp chồng kênh
        img = self._load_and_stack(patient_dir, slice_name)  # (C, H, W)

        # 2. Augmentation (chỉ train)
        if self.augmentation is not None:
            img = self.augmentation(img)
        else:
            img = TF.resize(img, [96, 96])

        # 3. Chuẩn hóa cường độ
        img = self._intensity_normalize(img)

        return img, label


class PKTripletBatchSampler(Sampler):
    """
    P-K Sampling: P lớp (mặc định 2 lớp Benign/Malignant), mỗi lớp K ảnh.
    Tự động Oversampling lớp thiểu số để đảm bảo dùng 100% dữ liệu của lớp đa số.
    """
    def __init__(self, dataset, batch_size, P=2, shuffle=True, seed=None):
        self.dataset = dataset
        self.P = P
        self.K = batch_size // P  # K = 32 // 2 = 16
        self.shuffle = shuffle
        self.rng = random.Random(seed)

        # Gom index theo lớp
        self.class_indices = {}
        for idx, label in enumerate(self.dataset.labels):
            if label not in self.class_indices:
                self.class_indices[label] = []
            self.class_indices[label].append(idx)

        if 0 not in self.class_indices or 1 not in self.class_indices:
            raise ValueError("Dataset phải có đủ 2 lớp (0 và 1) cho PKTripletBatchSampler")

        # Tìm lớp có số lượng ảnh lớn nhất
        self.max_len = max(len(v) for v in self.class_indices.values())
        
        # Số batch dựa trên lớp lớn nhất (để dùng hết dữ liệu)
        self.num_batches = self.max_len // self.K

    def __iter__(self):
        indices_dict = {k: v.copy() for k, v in self.class_indices.items()}
        
        # OVERSAMPLING: Nếu lớp nào ít hơn max_len, lặp lại nó cho đủ
        for k in indices_dict:
            if len(indices_dict[k]) < self.max_len:
                indices_dict[k] = self._oversample(indices_dict[k], self.max_len)
            
            # Xáo trộn từng lớp
            if self.shuffle:
                self.rng.shuffle(indices_dict[k])

        batches = []
        for i in range(self.num_batches):
            batch = []
            start = i * self.K
            end = start + self.K
            
            # Lấy K ảnh từ mỗi lớp (P lớp)
            for k in indices_dict:
                batch.extend(indices_dict[k][start:end])
                
            self.rng.shuffle(batch)
            batches.append(batch)

        if self.shuffle:
            self.rng.shuffle(batches)

        for batch in batches:
            yield batch

    def _oversample(self, indices, target_len):
        """Hàm phụ trợ lặp lại index cho đủ độ dài."""
        oversampled = []
        while len(oversampled) < target_len:
            oversampled.extend(indices)
        return oversampled[:target_len]

    def __len__(self):
        return self.num_batches


def _worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def create_dataloaders(
    root_dir: str,
    experiment: str = "Exp-1",
    batch_size: int = 16,
    num_workers: int = 4,
    use_triplet: bool = False,
    seed: int = 8,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = BreastDMDataset(
        root_dir=root_dir,
        split="train",
        experiment=experiment,
        augment=True,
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

    g = torch.Generator()
    g.manual_seed(seed)

    if use_triplet:
        # Sử dụng PKTripletBatchSampler thay vì TripletBatchSampler cũ
        sampler = PKTripletBatchSampler(
            train_dataset, batch_size=batch_size, shuffle=True, seed=seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            worker_init_fn=_worker_init_fn,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True,
            worker_init_fn=_worker_init_fn,
            generator=g,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=_worker_init_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=_worker_init_fn,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    root = "/kaggle/input/roi-classification"
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=root,
        experiment="Exp-2",
        batch_size=8,
        num_workers=2,
        use_triplet=True, # Đổi thành True để test P-K Sampler
        seed=8,
    )
    for imgs, labels in train_loader:
        print(f"Batch shape: {imgs.shape}")
        print(f"Labels: {labels}")
        break