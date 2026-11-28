import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock


DEMO_PATH = Path(__file__).resolve().parents[1] / "demo" / "video_demo_with_text.py"


def _stub_demo_dependencies(monkeypatch, resource_module):
    """Stub optional heavy dependencies so video_demo_with_text can be imported."""
    stub_names = [
        "cv2",
        "tqdm",
        "torch",
        "torch.multiprocessing",
        "mmcv",
        "mmcv.transforms",
        "mmcv.ops",
        "mmcv.ops.nms",
        "mmengine",
        "mmengine.utils",
        "mmengine.structures",
        "mmdet",
        "mmdet.apis",
        "mmdet.registry",
        "mmdet.models",
        "mmdet.models.task_modules",
        "mmdet.models.task_modules.assigners",
        "masa",
        "masa.apis",
        "masa.models",
        "masa.models.sam",
        "utils",
    ]
    for name in stub_names:
        mod = types.ModuleType(name)
        mod.__dict__.update(
            {
                "set_start_method": MagicMock(),
                "Pool": MagicMock(),
                "Compose": MagicMock(),
                "track_iter_progress": MagicMock(),
                "init_detector": MagicMock(),
                "VISUALIZERS": MagicMock(),
                "batched_nms": MagicMock(),
                "inference_masa": MagicMock(),
                "init_masa": MagicMock(),
                "inference_detector": MagicMock(),
                "build_test_pipeline": MagicMock(),
                "SamPredictor": MagicMock(),
                "sam_model_registry": {},
                "filter_and_update_tracks": MagicMock(),
                "BboxOverlaps2D": MagicMock(),
                "InstanceData": MagicMock(),
            }
        )
        monkeypatch.setitem(sys.modules, name, mod)

    if resource_module is None:
        monkeypatch.setitem(sys.modules, "resource", None)
    else:
        monkeypatch.setitem(sys.modules, "resource", resource_module)


def _load_demo_module(module_name="video_demo_with_text_under_test"):
    spec = importlib.util.spec_from_file_location(module_name, DEMO_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_succeeds_without_resource_module(monkeypatch):
    _stub_demo_dependencies(monkeypatch, resource_module=None)
    module = _load_demo_module("video_demo_no_resource")
    assert module.set_file_descriptor_limit(65536) is None


def test_set_file_descriptor_limit_uses_resource_when_available(monkeypatch):
    fake_resource = types.ModuleType("resource")
    fake_resource.RLIMIT_NOFILE = 7
    fake_resource.getrlimit = MagicMock(return_value=(1024, 1048576))
    fake_resource.setrlimit = MagicMock()

    _stub_demo_dependencies(monkeypatch, resource_module=fake_resource)
    module = _load_demo_module("video_demo_with_resource")

    fake_resource.getrlimit.assert_called_once_with(fake_resource.RLIMIT_NOFILE)
    fake_resource.setrlimit.assert_called_once_with(
        fake_resource.RLIMIT_NOFILE, (65536, 1048576)
    )
    assert callable(module.set_file_descriptor_limit)
