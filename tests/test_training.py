import sys
import types
import unittest


def _ensure_torch_available():
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass

    class _FakeTensor:
        def __init__(self, value):
            self.value = float(value)

        def to(self, device):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def item(self):
            return self.value

        def __add__(self, other):
            val = other.value if isinstance(other, _FakeTensor) else float(other)
            return _FakeTensor(self.value + val)

        def __radd__(self, other):
            return self.__add__(other)

        def __truediv__(self, other):
            val = other.value if isinstance(other, _FakeTensor) else float(other)
            return _FakeTensor(self.value / val)

        def __float__(self):
            return self.value

        def __format__(self, format_spec):
            return format(self.value, format_spec)

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.tensor = lambda value: _FakeTensor(value)
    sys.modules.setdefault("torch", torch_mod)


_ensure_torch_available()

import torch  # noqa: E402
from models.utils import training  # noqa: E402


class _DummyModel:
    def __init__(self, is_training=False):
        self.training = is_training

    def __call__(self, x):
        return x


class _DummyOptimizer:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1

    def zero_grad(self):
        pass


class _DummyWriter:
    def __init__(self):
        self.iteration = 0
        self.interval = 1
        self.logged = []

    def add_scalars(self, tag, values, iteration=None):
        self.logged.append((tag, values, iteration))


class TestPassEpoch(unittest.TestCase):
    def test_pass_epoch_empty_loader_eval_and_writer(self):
        model = _DummyModel(is_training=False)
        writer = _DummyWriter()

        def loss_fn(y_pred, y):
            return torch.tensor(1.0)

        loss, metrics = training.pass_epoch(
            model,
            loss_fn,
            [],
            batch_metrics={},
            show_running=True,
            writer=writer,
        )

        self.assertEqual(float(loss), 0.0)
        self.assertEqual(metrics, {})
        self.assertEqual(len(writer.logged), 1)
        self.assertEqual(writer.logged[0][0], "loss")

    def test_pass_epoch_empty_loader_train(self):
        model = _DummyModel(is_training=True)
        optimizer = _DummyOptimizer()

        def loss_fn(y_pred, y):
            return torch.tensor(1.0)

        loss, metrics = training.pass_epoch(
            model,
            loss_fn,
            [],
            optimizer=optimizer,
            batch_metrics={},
            show_running=False,
        )

        self.assertEqual(float(loss), 0.0)
        self.assertEqual(metrics, {})
        self.assertEqual(optimizer.steps, 0)

    def test_pass_epoch_non_empty_loader_averages_loss_and_metrics(self):
        model = _DummyModel(is_training=False)
        x1, y1 = torch.tensor(2.0), torch.tensor(0.0)
        x2, y2 = torch.tensor(4.0), torch.tensor(0.0)

        def loss_fn(y_pred, y):
            return y_pred

        def metric_fn(y_pred, y):
            return torch.tensor(float(y_pred) * 2.0)

        loss, metrics = training.pass_epoch(
            model,
            loss_fn,
            [(x1, y1), (x2, y2)],
            batch_metrics={"double": metric_fn},
            show_running=True,
        )

        self.assertAlmostEqual(float(loss), 3.0)
        self.assertAlmostEqual(float(metrics["double"]), 6.0)


if __name__ == "__main__":
    unittest.main()
