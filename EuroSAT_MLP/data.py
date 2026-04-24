import numpy as np
import os
from PIL import Image
from sklearn.model_selection import train_test_split
from utils import progress_iter


class EuroSATData:
    EUROSAT_CLASSES = [
        "AnnualCrop",
        "Forest",
        "HerbaceousVegetation",
        "Highway",
        "Industrial",
        "Pasture",
        "PermanentCrop",
        "Residential",
        "River",
        "SeaLake",
    ]

    def __init__(self, data_dir="EuroSAT_RGB", img_size=64, cache=True, allowed_exts=(".jpg",)):
        self.data_dir = self._resolve_data_dir(data_dir)
        self.img_size = img_size
        self.cache = cache
        self.allowed_exts = tuple(ext.lower() for ext in allowed_exts)
        self.classes = list(self.EUROSAT_CLASSES)
        self.num_classes = len(self.classes)
        self.class_counts = self._count_images_per_class()

        if self.num_classes == 0:
            raise ValueError(f"未在数据目录中找到类别子文件夹: {self.data_dir}")

    def _count_images_per_class(self):
        counts = {}
        for cls in self.classes:
            cls_dir = os.path.join(self.data_dir, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"缺少类别目录: {cls_dir}")
            count = 0
            for img_name in os.listdir(cls_dir):
                img_path = os.path.join(cls_dir, img_name)
                if os.path.isfile(img_path) and os.path.splitext(img_name)[1].lower() in self.allowed_exts:
                    count += 1
            if count == 0:
                raise ValueError(f"类别 {cls} 下未找到扩展名为 {self.allowed_exts} 的图像")
            counts[cls] = count
        return counts

    def _resolve_data_dir(self, data_dir):
        if os.path.isabs(data_dir) and os.path.isdir(data_dir):
            return data_dir

        base_dir = os.path.dirname(os.path.abspath(__file__))
        for path in (
            os.path.abspath(data_dir),
            os.path.abspath(os.path.join(base_dir, "..", data_dir)),
        ):
            if os.path.isdir(path):
                return path

        raise FileNotFoundError(f"找不到数据目录: {data_dir}")

    def _collect_samples(self):
        paths = []
        labels = []
        for idx, cls in enumerate(self.classes):
            cls_dir = os.path.join(self.data_dir, cls)
            for img_name in sorted(os.listdir(cls_dir)):
                img_path = os.path.join(cls_dir, img_name)
                ext = os.path.splitext(img_name)[1].lower()
                if os.path.isfile(img_path) and ext in self.allowed_exts:
                    paths.append(img_path)
                    labels.append(idx)
        return np.array(paths), np.array(labels, dtype=np.int64)

    def _load_images(self, img_paths):
        images = np.empty((len(img_paths), self.img_size, self.img_size, 3), dtype=np.float32)
        for i, img_path in enumerate(progress_iter(img_paths, total=len(img_paths), desc="Loading images")):
            with Image.open(img_path) as img:
                img = img.convert("RGB").resize((self.img_size, self.img_size))
                images[i] = np.asarray(img, dtype=np.float32) / 255.0
        return images

    def _cache_path(self, val_ratio, test_ratio, random_state):
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
        os.makedirs(cache_dir, exist_ok=True)
        count_signature = "-".join(str(self.class_counts[c]) for c in self.classes)
        key = (
            f"eurosat_{self.img_size}_v{int(val_ratio*1000)}_t{int(test_ratio*1000)}_"
            f"s{random_state}_n{count_signature}.npz"
        )
        return os.path.join(cache_dir, key)

    def load_data(self):
        img_paths, labels = self._collect_samples()
        images = self._load_images(img_paths)
        return images, labels

    def flatten(self, x):
        return x.reshape(x.shape[0], -1)

    def get_split(self, val_ratio=0.15, test_ratio=0.15, random_state=42):
        if val_ratio <= 0 or test_ratio <= 0 or (val_ratio + test_ratio) >= 1:
            raise ValueError("val_ratio 与 test_ratio 需大于0且和小于1")

        cache_path = self._cache_path(val_ratio, test_ratio, random_state)
        if self.cache and os.path.exists(cache_path):
            cached = np.load(cache_path)
            return (
                cached["x_train"], cached["y_train"],
                cached["x_val"], cached["y_val"],
                cached["x_test"], cached["y_test"],
            )

        img_paths, labels = self._collect_samples()
        p_temp, p_test, y_temp, y_test = train_test_split(
            img_paths,
            labels,
            test_size=test_ratio,
            random_state=random_state,
            stratify=labels,
        )
        val_ratio_temp = val_ratio / (1 - test_ratio)
        p_train, p_val, y_train, y_val = train_test_split(
            p_temp,
            y_temp,
            test_size=val_ratio_temp,
            random_state=random_state,
            stratify=y_temp,
        )

        x_train = self.flatten(self._load_images(p_train))
        x_val = self.flatten(self._load_images(p_val))
        x_test = self.flatten(self._load_images(p_test))

        if self.cache:
            np.savez_compressed(
                cache_path,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                x_test=x_test,
                y_test=y_test,
            )

        return x_train, y_train, x_val, y_val, x_test, y_test