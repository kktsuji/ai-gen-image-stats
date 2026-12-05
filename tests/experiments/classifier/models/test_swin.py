"""Tests for the Swin-T classifier (CPU only, random init: no weight download)."""

import pytest
import torch

from src.experiments.classifier.models.swin import STAGE_NAMES, SwinClassifier


def _trainable(model: SwinClassifier) -> set:
    """Top-level layer names with at least one trainable parameter."""
    names = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            names.add(name.split(".")[0])
    return names


@pytest.fixture(scope="module")
def frozen_model():
    return SwinClassifier(num_classes=2, pretrained=False, freeze_backbone=True)


@pytest.mark.unit
class TestSwinInstantiation:
    def test_named_stages_cover_torchvision_features(self, frozen_model):
        for name in STAGE_NAMES:
            assert isinstance(getattr(frozen_model, name), torch.nn.Module)
        assert frozen_model.fc.in_features == 768
        assert frozen_model.fc.out_features == 2

    def test_invalid_variant(self):
        with pytest.raises(ValueError, match="Unsupported Swin variant"):
            SwinClassifier(num_classes=2, variant="swin_b", pretrained=False)

    def test_dropout_layer(self):
        model = SwinClassifier(num_classes=3, pretrained=False, dropout=0.3)
        assert isinstance(model.dropout_layer, torch.nn.Dropout)
        assert model.dropout_layer.p == 0.3

    def test_no_dropout_is_identity(self, frozen_model):
        assert isinstance(frozen_model.dropout_layer, torch.nn.Identity)


@pytest.mark.unit
class TestSwinFreezing:
    def test_freeze_backbone_head_only(self, frozen_model):
        assert _trainable(frozen_model) == {"fc"}

    def test_unfrozen_all_trainable(self):
        model = SwinClassifier(num_classes=2, pretrained=False, freeze_backbone=False)
        assert all(p.requires_grad for p in model.parameters())

    def test_last_stage(self):
        model = SwinClassifier(
            num_classes=2,
            pretrained=False,
            freeze_backbone=True,
            trainable_layers=["merge4", "stage4", "norm"],
        )
        assert _trainable(model) == {"merge4", "stage4", "norm", "fc"}

    def test_last_two_stages_with_wildcard(self):
        model = SwinClassifier(
            num_classes=2,
            pretrained=False,
            freeze_backbone=True,
            trainable_layers=["*3", "*4", "norm"],
        )
        assert _trainable(model) == {
            "merge3",
            "stage3",
            "merge4",
            "stage4",
            "norm",
            "fc",
        }

    def test_unknown_pattern_is_an_error(self):
        with pytest.raises(ValueError, match="matches no Swin layer"):
            SwinClassifier(
                num_classes=2,
                pretrained=False,
                freeze_backbone=True,
                trainable_layers=["layer4*"],
            )

    def test_get_trainable_parameters(self, frozen_model):
        params = list(frozen_model.get_trainable_parameters())
        assert len(params) == 2  # fc weight and bias


@pytest.mark.component
class TestSwinForward:
    def test_forward_shape_and_gradient(self):
        model = SwinClassifier(
            num_classes=2,
            pretrained=False,
            freeze_backbone=True,
            trainable_layers=["merge4", "stage4", "norm"],
        )
        x = torch.randn(2, 3, 224, 224)
        logits = model(x)
        assert logits.shape == (2, 2)
        loss = model.compute_loss(logits, torch.tensor([0, 1]))
        loss.backward()
        params = dict(model.named_parameters())
        assert params["stage4.0.attn.qkv.weight"].grad is not None
        assert params["stage3.0.attn.qkv.weight"].grad is None

    def test_extract_features_shape(self):
        model = SwinClassifier(num_classes=2, pretrained=False).eval()
        with torch.no_grad():
            features = model.extract_features(torch.randn(1, 3, 224, 224))
        assert features.shape == (1, 768)

    def test_forward_matches_torchvision(self):
        """Same weights give the same logits as torchvision's swin_t."""
        from torchvision.models import swin_t

        torch.manual_seed(0)
        reference = swin_t(num_classes=2).eval()
        model = SwinClassifier(num_classes=2, pretrained=False).eval()
        state = {}
        for key, value in reference.state_dict().items():
            head, rest = key.split(".", 1)
            if head == "features":
                index, rest = rest.split(".", 1)
                state[f"{STAGE_NAMES[int(index)]}.{rest}"] = value
            elif head == "head":
                state[f"fc.{rest}"] = value
            else:
                state[key] = value
        model.load_state_dict(state)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            torch.testing.assert_close(model(x), reference(x))
