import io
import zipfile

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from htb_ai_library import data as data_module


class DummyMNISTDataset(torch.utils.data.Dataset):
    def __init__(self, *_, transform=None, **__):
        self.transform = transform
        self.samples = [torch.ones(1, 28, 28) * idx for idx in range(4)]
        self.targets = torch.tensor([0, 1, 2, 3])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        if self.transform:
            sample = self.transform(sample)
        return sample, self.targets[index]


def test_get_mnist_loaders_uses_configured_batch(monkeypatch):
    from torchvision import transforms, datasets
    monkeypatch.setattr(transforms, "Compose", lambda steps: lambda x: x)
    monkeypatch.setattr(datasets, "MNIST", DummyMNISTDataset)

    train_loader, test_loader = data_module.get_mnist_loaders(batch_size=2, data_dir="ignored")

    assert isinstance(train_loader, DataLoader)
    assert isinstance(test_loader, DataLoader)
    assert len(train_loader.dataset) == 4
    assert len(test_loader.dataset) == 4


def test_get_mnist_loaders_with_normalization(monkeypatch):
    from torchvision import transforms, datasets

    compose_calls = []
    original_compose = transforms.Compose

    def tracking_compose(steps):
        compose_calls.append(steps)
        return lambda x: x

    monkeypatch.setattr(transforms, "Compose", tracking_compose)
    monkeypatch.setattr(datasets, "MNIST", DummyMNISTDataset)

    train_loader, test_loader = data_module.get_mnist_loaders(
        batch_size=2, data_dir="ignored", normalize=True
    )

    assert len(compose_calls) > 0
    # Verify that normalization was added to transform steps
    assert len(compose_calls[0]) == 2  # ToTensor + Normalize
    assert isinstance(train_loader, DataLoader)
    assert isinstance(test_loader, DataLoader)


def _fake_urlretrieve_factory(contents: bytes):
    def _fake_urlretrieve(url, filename):
        with open(filename, "wb") as fh:
            fh.write(contents)
        return filename, None

    return _fake_urlretrieve


def _build_sms_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("SMSSpamCollection", "ham\tHello\nspam\tBuy now\n")
        zf.writestr("readme", "dummy")
    return buffer.getvalue()


def test_download_sms_spam_dataset_creates_csv(tmp_path, monkeypatch):
    import urllib.request
    monkeypatch.chdir(tmp_path)
    zipped_bytes = _build_sms_zip()
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve_factory(zipped_bytes))

    df = data_module.download_sms_spam_dataset(data_dir=".")

    assert (tmp_path / "sms_spam.csv").exists()
    assert list(df.columns) == ["label", "message"]
    assert df.shape == (2, 2)
    assert not (tmp_path / "smsspamcollection.zip").exists()
    assert not (tmp_path / "SMSSpamCollection").exists()
    assert not (tmp_path / "readme").exists()


def test_download_sms_spam_dataset_uses_cache(tmp_path, monkeypatch):
    import urllib.request
    monkeypatch.chdir(tmp_path)
    csv_path = tmp_path / "sms_spam.csv"
    pd.DataFrame({"label": ["ham"], "message": ["hello"]}).to_csv(csv_path, index=False)

    calls = []

    def _tracking_urlretrieve(url, filename):
        calls.append(url)
        raise AssertionError("Should not be called when cache exists")

    monkeypatch.setattr(urllib.request, "urlretrieve", _tracking_urlretrieve)

    df = data_module.download_sms_spam_dataset(data_dir=".")

    assert df.shape[0] == 1
    assert not calls


def test_cifar_normalize_applies_stats():
    tensor = torch.ones(1, 3, 2, 2)
    normalized = data_module.cifar_normalize(tensor)

    mean = torch.tensor([0.4914, 0.4822, 0.4465])
    std = torch.tensor([0.2470, 0.2435, 0.2616])
    expected = ((torch.ones(3) - mean) / std).view(1, 3, 1, 1)

    assert torch.allclose(normalized, expected)


def test_mnist_denormalize_inverts_normalization():
    # Test denormalization with typical normalized values
    normalized = torch.tensor([[[[-1.0, 0.0, 1.0], [2.0, -2.0, 0.5]]]])
    denormalized = data_module.mnist_denormalize(normalized)

    # Check that values are in [0, 1] range
    assert denormalized.min() >= 0.0
    assert denormalized.max() <= 1.0

    # Test specific values
    mean, std = 0.1307, 0.3081
    expected = torch.clamp(normalized * std + mean, 0.0, 1.0)
    assert torch.allclose(denormalized, expected)


def test_mnist_denormalize_handles_extreme_values():
    # Test clamping behavior with extreme values
    extreme = torch.tensor([[[[10.0, -10.0]]]])
    denormalized = data_module.mnist_denormalize(extreme)

    # Should be clamped to [0, 1]
    assert denormalized.min() >= 0.0
    assert denormalized.max() <= 1.0


# =============================================================================
# CIFAR-10 Loader Tests
# =============================================================================

class DummyCIFAR10Dataset(torch.utils.data.Dataset):
    """Dummy CIFAR-10 dataset for testing."""

    def __init__(self, root, train=True, download=False, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        # 4 samples of 3x32x32 images
        self.data = [torch.ones(3, 32, 32) * idx for idx in range(4)]
        self.targets = [0, 1, 2, 3]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = self.data[index]
        if self.transform:
            sample = self.transform(sample)
        return sample, self.targets[index]


def test_get_cifar10_transform_returns_compose():
    transform = data_module.get_cifar10_transform()
    # Should be a Compose object with ToTensor and Normalize
    assert hasattr(transform, "transforms")
    assert len(transform.transforms) == 2


def test_get_cifar10_loaders_returns_datasets_and_loaders(monkeypatch):
    import torchvision

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", DummyCIFAR10Dataset)

    train_dataset, test_dataset, train_loader, test_loader = data_module.get_cifar10_loaders(
        batch_size=2, download=False, data_root="./ignored"
    )

    assert len(train_dataset) == 4
    assert len(test_dataset) == 4
    assert isinstance(train_loader, DataLoader)
    assert isinstance(test_loader, DataLoader)
    assert train_loader.batch_size == 2
    assert test_loader.batch_size == 2


def test_get_cifar10_loaders_train_flag(monkeypatch):
    import torchvision

    train_flags = []

    class TrackingCIFAR10(DummyCIFAR10Dataset):
        def __init__(self, root, train=True, download=False, transform=None):
            super().__init__(root, train, download, transform)
            train_flags.append(train)

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", TrackingCIFAR10)

    data_module.get_cifar10_loaders(batch_size=2)

    assert train_flags == [True, False]


# =============================================================================
# Adult Census Dataset Tests
# =============================================================================

def _create_mock_adult_df(n_samples: int = 100):
    """Create a mock Adult Census DataFrame for testing."""
    import numpy as np
    return pd.DataFrame({
        "age": np.random.randint(18, 65, n_samples),
        "workclass": np.random.choice(["Private", "Self-emp", "Gov"], n_samples),
        "fnlwgt": np.random.randint(10000, 500000, n_samples),
        "education": np.random.choice(["HS-grad", "Bachelors", "Masters"], n_samples),
        "education-num": np.random.randint(1, 16, n_samples),
        "marital-status": np.random.choice(["Married", "Single", "Divorced"], n_samples),
        "occupation": np.random.choice(["Tech", "Sales", "Exec"], n_samples),
        "relationship": np.random.choice(["Husband", "Wife", "Own-child"], n_samples),
        "race": np.random.choice(["White", "Black", "Asian"], n_samples),
        "sex": np.random.choice(["Male", "Female"], n_samples),
        "capital-gain": np.random.randint(0, 10000, n_samples),
        "capital-loss": np.random.randint(0, 1000, n_samples),
        "hours-per-week": np.random.randint(20, 60, n_samples),
        "native-country": np.random.choice(["United-States", "Mexico", "Canada"], n_samples),
        "income": np.random.choice(["<=50K", ">50K"], n_samples),
    })


def test_load_adult_census_returns_correct_shapes(monkeypatch):
    import numpy as np
    from htb_ai_library.data import adult as adult_module

    mock_df = _create_mock_adult_df(100)
    monkeypatch.setattr(adult_module, "_download_adult_data", lambda data_dir: mock_df)

    X_target, y_target, X_shadow, y_shadow, X_eval, y_eval, num_features = data_module.load_adult_census(
        test_size=0.5, random_state=42
    )

    # Check that all arrays are numpy arrays
    assert isinstance(X_target, np.ndarray)
    assert isinstance(y_target, np.ndarray)
    assert isinstance(X_shadow, np.ndarray)
    assert isinstance(y_shadow, np.ndarray)
    assert isinstance(X_eval, np.ndarray)
    assert isinstance(y_eval, np.ndarray)

    # Check that features match (14 features, excluding income)
    assert X_target.shape[1] == num_features
    assert X_shadow.shape[1] == num_features
    assert X_eval.shape[1] == num_features
    assert num_features == 14

    # Check label shapes match feature shapes
    assert len(y_target) == len(X_target)
    assert len(y_shadow) == len(X_shadow)
    assert len(y_eval) == len(X_eval)


def test_load_adult_census_splits_data(monkeypatch):
    from htb_ai_library.data import adult as adult_module

    mock_df = _create_mock_adult_df(200)
    monkeypatch.setattr(adult_module, "_download_adult_data", lambda data_dir: mock_df)

    X_target, y_target, X_shadow, y_shadow, X_eval, y_eval, _ = data_module.load_adult_census(
        test_size=0.5, random_state=42
    )

    total = len(X_target) + len(X_shadow) + len(X_eval)
    assert total == 200


def test_load_adult_census_uses_cache(monkeypatch, tmp_path):
    """Test that cached files are used when present."""
    import urllib.request
    from htb_ai_library.data import adult as adult_module

    # Create fake cached files with proper format
    train_row = "25, Private, 226802, 11th, 7, Never-married, Machine-op, Own-child, Black, Male, 0, 0, 40, United-States, <=50K\n"
    test_row = "25, Private, 226802, 11th, 7, Never-married, Machine-op, Own-child, Black, Male, 0, 0, 40, United-States, <=50K.\n"

    # Training file: just data rows
    (tmp_path / "adult.data").write_text(train_row * 50)
    # Test file: comment line first (skipped), then data rows
    (tmp_path / "adult.test").write_text("|1x3 Cross validator\n" + test_row * 50)

    download_calls = []

    def tracking_urlretrieve(url, filename):
        download_calls.append(url)
        raise AssertionError("Should not download when cache exists")

    monkeypatch.setattr(urllib.request, "urlretrieve", tracking_urlretrieve)

    # Should use cached files without downloading
    df = adult_module._download_adult_data(str(tmp_path))

    assert len(download_calls) == 0
    assert len(df) == 100  # 50 train + 50 test


# --- Purchase-100 ----------------------------------------------------------

def _mock_purchase_arrays(n_samples: int = 300):
    """Create mock Purchase-100 arrays: 600 binary features, 100 classes."""
    import numpy as np
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(n_samples, 600), dtype=np.uint8)
    y = rng.integers(0, 100, size=n_samples).astype("int64")
    return X, y


def test_load_purchase100_returns_correct_shapes(monkeypatch):
    import numpy as np
    from htb_ai_library.data import purchase as purchase_module

    monkeypatch.setattr(purchase_module, "_download_purchase_data",
                        lambda data_dir: _mock_purchase_arrays(300))

    (X_target, y_target, X_shadow, y_shadow, X_eval, y_eval,
     num_features, num_classes) = data_module.load_purchase100(
        target_size=50, shadow_pool_size=100, eval_pool_size=100, random_state=42
    )

    for arr in (X_target, y_target, X_shadow, y_shadow, X_eval, y_eval):
        assert isinstance(arr, np.ndarray)

    assert num_features == 600
    assert num_classes == 100
    assert X_target.shape == (50, 600)
    assert X_shadow.shape == (100, 600)
    assert X_eval.shape == (100, 600)
    assert len(y_target) == 50 and len(y_shadow) == 100 and len(y_eval) == 100
    # features must be float for torch, labels must be integer class indices
    assert X_target.dtype == np.float32
    assert y_target.min() >= 0 and y_target.max() <= 99


def test_load_purchase100_splits_are_disjoint(monkeypatch):
    """Overlapping splits would leak members into the evaluation set."""
    import numpy as np
    from htb_ai_library.data import purchase as purchase_module

    monkeypatch.setattr(purchase_module, "_download_purchase_data",
                        lambda data_dir: _mock_purchase_arrays(300))

    X_target, _, X_shadow, _, X_eval, _, _, _ = data_module.load_purchase100(
        target_size=50, shadow_pool_size=100, eval_pool_size=100, random_state=42
    )

    def rows(a):
        return {r.tobytes() for r in np.ascontiguousarray(a)}

    t, s, e = rows(X_target), rows(X_shadow), rows(X_eval)
    assert not (t & s)
    assert not (t & e)
    assert not (s & e)


def test_load_purchase100_rejects_oversized_request(monkeypatch):
    from htb_ai_library.data import purchase as purchase_module

    monkeypatch.setattr(purchase_module, "_download_purchase_data",
                        lambda data_dir: _mock_purchase_arrays(100))

    with pytest.raises(ValueError, match="Purchase-100 holds"):
        data_module.load_purchase100(
            target_size=50, shadow_pool_size=50, eval_pool_size=50
        )


def test_load_purchase100_is_deterministic(monkeypatch):
    import numpy as np
    from htb_ai_library.data import purchase as purchase_module

    monkeypatch.setattr(purchase_module, "_download_purchase_data",
                        lambda data_dir: _mock_purchase_arrays(300))

    kwargs = dict(target_size=50, shadow_pool_size=100, eval_pool_size=100,
                  random_state=1337)
    a = data_module.load_purchase100(**kwargs)
    b = data_module.load_purchase100(**kwargs)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_load_purchase100_uses_cache(monkeypatch, tmp_path):
    """A present purchase100.npz must short-circuit the download."""
    import urllib.request
    import numpy as np
    from htb_ai_library.data import purchase as purchase_module

    X, y = _mock_purchase_arrays(120)
    np.savez_compressed(tmp_path / "purchase100.npz", X=X, y=y)

    def refuse(url, filename):
        raise AssertionError("Should not download when cache exists")

    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)

    Xc, yc = purchase_module._download_purchase_data(str(tmp_path))
    assert Xc.shape == (120, 600)
    assert len(yc) == 120
