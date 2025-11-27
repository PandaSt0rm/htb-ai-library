import torch

from htb_ai_library.models import (
    MNISTClassifierWithDropout,
    ResNetCIFAR,
    SimpleCNN,
    SimpleLeNet,
    CIFAR10CNN,
    MLP,
    AttackModel,
)


def test_simple_lenet_forward_shape():
    model = SimpleLeNet()
    output = model(torch.randn(2, 1, 28, 28))
    assert output.shape == (2, 10)


def test_simple_lenet_log_probs_sum_to_one():
    model = SimpleLeNet()
    log_probs = model.forward_log_probs(torch.randn(3, 1, 28, 28))
    probs = log_probs.exp().sum(dim=1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-5)


def test_simple_cnn_forward_shape():
    model = SimpleCNN()
    output = model(torch.randn(2, 1, 28, 28))
    assert output.shape == (2, 10)


def test_mnist_classifier_with_dropout():
    model = MNISTClassifierWithDropout()
    model.train()
    output = model(torch.randn(3, 1, 28, 28))
    assert output.shape == (3, 10)


def test_resnet_cifar_forward_shape():
    model = ResNetCIFAR()
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 10)


def test_simple_lenet_serialization_roundtrip(tmp_path, monkeypatch):
    from htb_ai_library.utils import load_model, save_model

    monkeypatch.chdir(tmp_path)
    source = SimpleLeNet()
    for param in source.parameters():
        torch.nn.init.normal_(param)

    save_model(source, "lenet_state.pth")
    loaded = load_model(SimpleLeNet(), "lenet_state.pth", device="cpu")
    assert isinstance(loaded, SimpleLeNet)

    for p_loaded, p_source in zip(loaded.parameters(), source.parameters()):
        assert torch.allclose(p_loaded, p_source)


# =============================================================================
# CIFAR10CNN Tests
# =============================================================================

def test_cifar10cnn_forward_shape():
    model = CIFAR10CNN()
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 10)


def test_cifar10cnn_single_sample():
    model = CIFAR10CNN()
    output = model(torch.randn(1, 3, 32, 32))
    assert output.shape == (1, 10)


# =============================================================================
# MLP Tests
# =============================================================================

def test_mlp_forward_shape():
    model = MLP(input_size=10, hidden_layers=[64, 32], num_classes=5)
    output = model(torch.randn(4, 10))
    assert output.shape == (4, 5)


def test_mlp_single_hidden_layer():
    model = MLP(input_size=20, hidden_layers=[50], num_classes=3)
    output = model(torch.randn(2, 20))
    assert output.shape == (2, 3)


def test_mlp_predict_proba_sums_to_one():
    model = MLP(input_size=10, hidden_layers=[32], num_classes=4)
    probs = model.predict_proba(torch.randn(3, 10))

    assert probs.shape == (3, 4)
    # Probabilities should sum to 1 for each sample
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_mlp_predict_proba_in_range():
    model = MLP(input_size=10, hidden_layers=[32], num_classes=4)
    probs = model.predict_proba(torch.randn(5, 10))

    assert (probs >= 0).all()
    assert (probs <= 1).all()


def test_mlp_dropout_parameter():
    model = MLP(input_size=10, hidden_layers=[32, 16], num_classes=2, dropout=0.5)
    # Should have 2 dropout layers (one per hidden layer)
    assert len(model.dropouts) == 2


def test_mlp_train_eval_mode():
    model = MLP(input_size=10, hidden_layers=[64], num_classes=3)
    x = torch.randn(10, 10)

    model.train()
    out_train = model(x)

    model.eval()
    out_eval = model(x)

    # Outputs should be valid in both modes
    assert out_train.shape == (10, 3)
    assert out_eval.shape == (10, 3)


# =============================================================================
# AttackModel Tests
# =============================================================================

def test_attack_model_forward_shape():
    # Input: num_classes predictions + num_classes one-hot = 2 * num_classes
    input_size = 10 + 10  # 10-class predictions + one-hot
    model = AttackModel(input_size=input_size, hidden_layers=[64, 32])
    output = model(torch.randn(4, input_size))
    assert output.shape == (4, 2)  # Binary classification


def test_attack_model_predict_proba():
    input_size = 20
    model = AttackModel(input_size=input_size, hidden_layers=[32])
    probs = model.predict_proba(torch.randn(3, input_size))

    assert probs.shape == (3, 2)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_attack_model_dropout_parameter():
    model = AttackModel(input_size=20, hidden_layers=[64, 32], dropout=0.3)
    assert len(model.dropouts) == 2


def test_attack_model_output_is_binary():
    model = AttackModel(input_size=15, hidden_layers=[32])
    output = model(torch.randn(5, 15))
    # Should always output 2 classes (member/non-member)
    assert output.shape[1] == 2
