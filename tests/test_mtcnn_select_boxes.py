import sys
import types
import unittest
import numpy as np
from PIL import Image


def _ensure_torch_available():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return
    except ImportError:
        pass

    torch_mod = types.ModuleType("torch")
    torch_nn = types.ModuleType("torch.nn")
    torch_nn.Module = object
    torch_nn_functional = types.ModuleType("torch.nn.functional")
    torch_nn_functional.interpolate = lambda *args, **kwargs: None

    class _Tensor:
        pass

    torch_mod.Tensor = _Tensor
    torch_mod.nn = torch_nn

    tv_mod = types.ModuleType("torchvision")
    tv_transforms = types.ModuleType("torchvision.transforms")
    tv_transforms_func = types.ModuleType("torchvision.transforms.functional")
    tv_transforms_func.to_tensor = lambda x: x
    tv_ops = types.ModuleType("torchvision.ops")
    tv_ops_boxes = types.ModuleType("torchvision.ops.boxes")
    tv_ops_boxes.batched_nms = lambda *args, **kwargs: None

    sys.modules.setdefault("torch", torch_mod)
    sys.modules.setdefault("torch.nn", torch_nn)
    sys.modules.setdefault("torch.nn.functional", torch_nn_functional)
    sys.modules.setdefault("torchvision", tv_mod)
    sys.modules.setdefault("torchvision.transforms", tv_transforms)
    sys.modules.setdefault("torchvision.transforms.functional", tv_transforms_func)
    sys.modules.setdefault("torchvision.ops", tv_ops)
    sys.modules.setdefault("torchvision.ops.boxes", tv_ops_boxes)


_ensure_torch_available()

from models.mtcnn import MTCNN  # noqa: E402


def _make_mtcnn():
    mtcnn = MTCNN.__new__(MTCNN)
    mtcnn.keep_all = False
    mtcnn.image_size = 160
    mtcnn.margin = 0
    mtcnn.post_process = False
    return mtcnn


class TestMTCNNSelectBoxes(unittest.TestCase):
    def test_select_boxes_batch_mixed_face_and_no_face(self):
        mtcnn = _make_mtcnn()
        imgs = [Image.new("RGB", (100, 100)), Image.new("RGB", (100, 100))]

        box0 = np.array([[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 80.0, 80.0]])
        prob0 = np.array([0.95, 0.99])
        point0 = np.zeros((2, 5, 2))

        all_boxes = np.array([box0, None], dtype=object)
        all_probs = np.array([prob0, [None]], dtype=object)
        all_points = np.array([point0, None], dtype=object)

        selected_boxes, selected_probs, selected_points = mtcnn.select_boxes(
            all_boxes, all_probs, all_points, imgs, method="probability"
        )

        self.assertEqual(len(selected_boxes), 2)
        self.assertTrue(
            np.allclose(selected_boxes[0], np.array([[20.0, 20.0, 80.0, 80.0]]))
        )
        self.assertIsNone(selected_boxes[1])
        self.assertTrue(np.allclose(selected_probs[0], np.array([0.99])))
        self.assertEqual(selected_probs[1], [None])
        self.assertEqual(selected_points[0].shape, (1, 5, 2))
        self.assertIsNone(selected_points[1])

        faces = mtcnn.extract(imgs, selected_boxes, save_path=None)
        self.assertEqual(len(faces), 2)
        self.assertIsNotNone(faces[0])
        self.assertIsNone(faces[1])

    def test_select_boxes_batch_all_faces_and_all_none(self):
        mtcnn = _make_mtcnn()
        imgs = [Image.new("RGB", (100, 100)), Image.new("RGB", (100, 100))]

        box = np.array([[10.0, 10.0, 50.0, 50.0]])
        prob = np.array([0.98])
        point = np.zeros((1, 5, 2))

        all_boxes = np.array([box, box], dtype=object)
        all_probs = np.array([prob, prob], dtype=object)
        all_points = np.array([point, point], dtype=object)

        selected_boxes, selected_probs, selected_points = mtcnn.select_boxes(
            all_boxes, all_probs, all_points, imgs, method="largest"
        )
        self.assertEqual(len(selected_boxes), 2)
        self.assertEqual(selected_boxes[0].shape, (1, 4))
        self.assertEqual(selected_boxes[1].shape, (1, 4))

        no_boxes = np.array([None, None], dtype=object)
        no_probs = np.array([[None], [None]], dtype=object)
        no_points = np.array([None, None], dtype=object)

        sel_b, sel_p, sel_pt = mtcnn.select_boxes(
            no_boxes, no_probs, no_points, imgs, method="largest"
        )
        self.assertEqual(list(sel_b), [None, None])
        self.assertEqual(list(sel_pt), [None, None])
        self.assertEqual(len(sel_p), 2)

    def test_select_boxes_single_image(self):
        mtcnn = _make_mtcnn()
        img = Image.new("RGB", (100, 100))

        box = np.array([[10.0, 10.0, 50.0, 50.0]])
        prob = np.array([0.98])
        point = np.zeros((1, 5, 2))

        sel_b, sel_p, sel_pt = mtcnn.select_boxes(
            box, prob, point, img, method="probability"
        )
        self.assertEqual(sel_b.shape, (1, 4))
        self.assertAlmostEqual(float(sel_p), 0.98)
        self.assertEqual(sel_pt.shape, (1, 5, 2))

        sel_b_none, sel_p_none, sel_pt_none = mtcnn.select_boxes(
            None, [None], None, img, method="probability"
        )
        self.assertIsNone(sel_b_none)
        self.assertIsNone(sel_p_none)
        self.assertIsNone(sel_pt_none)


if __name__ == "__main__":
    unittest.main()
