# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Plug-in discovery, backend selection and errors without a device."""

import importlib.util
import pickle
import re
import subprocess
import sys

import numpy as np
import pytest
from hartigan import HartiganKMeans
from hartigan._backends import choose_backend, select_backend
from hartigan.backends import get_backend, list_backends, register_backend

import hartigan_gpu
from conftest import CUDA
from hartigan_gpu import CUDABackend, _backend, _testkit_adapters

PROBLEM = dict(algorithm="hogwild", dtype=np.float32, n_features=128, n_clusters=1000,
               weighted=False)  # fmt: skip


def test_entry_point_registers_cuda():
    assert "cuda" in list_backends()
    be = get_backend("cuda")
    assert isinstance(be, CUDABackend) and be.priority > 0
    assert hartigan_gpu.make_backend().options == be.options


def test_importing_does_not_import_torch():
    code = (
        "import sys, numpy as np, hartigan, hartigan_gpu\n"
        "from hartigan.backends import list_backends, get_backend\n"
        "assert 'cuda' in list_backends()\n"
        "get_backend('cuda').supports(algorithm='hogwild', dtype=np.float32, n_samples=10,"
        " n_features=2, n_clusters=2, weighted=False)\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_supports_hogwild_only():
    be = CUDABackend()
    assert be.supports(n_samples=10, **PROBLEM)
    assert be.supports(n_samples=10, **dict(PROBLEM, dtype=np.float64, weighted=True))
    assert not be.supports(n_samples=10, **dict(PROBLEM, algorithm="sequential"))
    assert not be.supports(n_samples=10, **dict(PROBLEM, dtype=np.float16))
    with pytest.raises(ValueError, match="does not support"):
        select_backend("cuda", n_samples=10, **dict(PROBLEM, algorithm="sequential"))


@pytest.mark.parametrize("ready", [True, False])
def test_auto_selection(monkeypatch, ready):
    monkeypatch.setattr(_backend, "_cuda_ready", lambda: ready)
    big = select_backend("auto", n_samples=10**6, **PROBLEM)
    assert isinstance(big, CUDABackend) if ready else big.name == "cpu"
    assert select_backend("auto", n_samples=100, **PROBLEM).name == "cpu"
    other = select_backend("auto", n_samples=10**6, **dict(PROBLEM, algorithm="sequential"))
    assert other.name == "cpu"


def test_default_is_cpu(monkeypatch):
    """Installed and accepting the problem, the backend runs only when named
    or under the opt-in backend="auto"; the default stays on the CPU."""
    from hartigan import _backends

    monkeypatch.setattr(_backend, "_cuda_ready", lambda: True)
    be = CUDABackend(name="cuda-auto", device="cpu", kernels="torch", min_work=0)
    _backends.register_backend(be, overwrite=True)
    try:
        X = np.random.default_rng(0).normal(size=(300, 4))
        km = HartiganKMeans(5, algorithm="hogwild", random_state=0).fit(X)
        auto = HartiganKMeans(5, algorithm="hogwild", backend="auto", random_state=0).fit(X)
        assert km.backend_ == "cpu" and auto.backend_ == "cuda-auto"
        assert np.array_equal(km.labels_, auto.labels_) and km.inertia_ == auto.inertia_
    finally:
        _backends._registry.pop("cuda-auto", None)


def test_without_torch(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "torch" else real(name, *a))  # fmt: skip
    assert not _backend._cuda_ready()
    X = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(ImportError, match=r"hartigan-gpu\[cuda\]"):
        CUDABackend().run(X, None, np.array([0, 1, 0, 1], np.int32), 2, {"algorithm": "hogwild"})


@pytest.mark.skipif(CUDA, reason="a CUDA device is present")
def test_without_device():
    X = np.random.default_rng(0).normal(size=(50, 3))
    with pytest.raises(RuntimeError, match="no CUDA device"):
        HartiganKMeans(3, algorithm="hogwild", backend="cuda", random_state=0).fit(X)
    assert _testkit_adapters.hartigan_testkit_adapters() == []


def test_other_algorithms():
    X = np.random.default_rng(0).normal(size=(30, 2))
    lab = np.arange(30, dtype=np.int32) % 3
    with pytest.raises(ValueError, match="hogwild"):
        CUDABackend().run(X - X.mean(0), None, lab, 3, {"algorithm": "smartigan"})
    # the exact resumption of hartigan._kmeans runs on the CPU backend
    a = CUDABackend().run(X - X.mean(0), None, lab, 3, {"algorithm": "sequential"})
    b = get_backend("cpu").run(X - X.mean(0), None, lab, 3, {"algorithm": "sequential"})
    assert np.array_equal(a.labels, b.labels) and a.inertia == b.inertia


@pytest.mark.gpu
def test_testkit_adapters():
    from hartigan_testkit.registry import discover_adapters

    reg = discover_adapters(refresh=True)
    for name in ("hartigan_gpu.hogwild", "hartigan_gpu.hogwild_polish"):
        assert reg[name].fixed["backend"] == "cuda"


def test_explain_preference(monkeypatch):
    """backend="auto": the backend's reason, consistent with prefers()."""
    from hartigan import _backends

    list_backends()  # the entry points; then only "cpu" and "cuda" (other tests register more)
    only = {k: v for k, v in _backends._registry.items() if k in ("cpu", "cuda")}
    monkeypatch.setattr(_backends, "_registry", only)
    be = CUDABackend()
    big = dict(PROBLEM, n_samples=10**8)  # n k d = 1.28e13
    small = dict(PROBLEM, n_samples=10**4)  # 1.28e9
    assert be.explain_preference(**small) == "n*k*d = 1.3e9 < min_work 8.6e9"
    assert "algorithm='hogwild' only" in be.explain_preference(**dict(big, algorithm="sequential"))
    assert "float32 and float64" in be.explain_preference(**dict(big, dtype=np.float16))
    for ready in (True, False):
        monkeypatch.setattr(_backend, "_cuda_ready", lambda r=ready: r)
        assert be.prefers(**big) is ready
        note = be.explain_preference(**big)
        assert note.startswith("n*k*d = 1.3e13 >= min_work 8.6e9")
        assert note.endswith("a CUDA device is available" if ready else "is False)")
        _, choice = choose_backend("auto", **big)
        (row,) = [c for c in choice["considered"] if c["name"] == "cuda"]
        assert row["supports"] is True and row["prefers"] is ready and row["note"] == note
        assert choice["ran"] == ("cuda" if ready else "cpu")
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "torch" else real(name, *a))  # fmt: skip
    assert be.explain_preference(**big).endswith("but PyTorch is not installed")


def test_describe_for_show_config(monkeypatch, capsys):
    """show_config(): versions, devices and backend="auto"'s answer for the
    reference problem, as plain Python values; without PyTorch too."""
    import hartigan

    be = CUDABackend()
    desc = be.describe()
    _plain(desc, "describe()")
    ref = _backend._REFERENCE_PROBLEM
    assert desc["auto_reference"]["note"] == be.explain_preference(**ref)
    assert desc["auto_reference"]["prefers"] is be.prefers(**ref)
    assert desc["min_work"] == 2.0**33 and desc["options"]["device"] == "cuda"
    if importlib.util.find_spec("torch") is not None:
        import torch

        assert set(desc["versions"]) == {"hartigan-gpu", "torch", "triton", "cuda"}
        assert desc["versions"]["torch"] == str(torch.__version__)
        n_dev = torch.cuda.device_count() if torch.cuda.is_available() else 0
        assert len(desc["devices"]) == n_dev
        for dev in desc["devices"]:
            assert re.fullmatch(r"\d+\.\d+", dev["compute_capability"]) and dev["memory_bytes"] > 0
    (row,) = [b for b in hartigan.show_config()["backends"] if b["name"] == "cuda"]
    assert row["interface_ok"] and row["versions"] == desc["versions"]
    assert "cuda (priority 10, interface 1): hartigan-gpu " in capsys.readouterr().out
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "torch" else real(name, *a))  # fmt: skip
    desc = be.describe()
    assert desc["versions"] == {"hartigan-gpu": hartigan_gpu.__version__, "torch": None}
    assert desc["devices"] == []
    assert desc["auto_reference"]["note"].endswith("but PyTorch is not installed")


def _plain(obj, path="fit_info_"):
    """Plain Python values and numeric NumPy arrays only (no torch objects,
    not even str subclasses such as torch's TorchVersion)."""
    t = type(obj)
    assert not t.__module__.startswith(("torch", "triton")), (path, t)
    if t is dict:
        for key, v in obj.items():
            assert type(key) is str, path
            _plain(v, f"{path}[{key!r}]")
    elif t in (list, tuple):
        for i, v in enumerate(obj):
            _plain(v, f"{path}[{i}]")
    elif t is np.ndarray:
        assert obj.dtype.kind in "biuf", (path, obj.dtype)
    else:
        assert t in (str, int, float, bool, type(None)) or isinstance(obj, np.generic), (path, t)


@pytest.fixture
def torchcpu():
    """The GPU code on PyTorch's CPU device, registered as "torchcpu"."""
    from hartigan import _backends

    be = CUDABackend(name="torchcpu", device="cpu", kernels="torch")
    register_backend(be, overwrite=True)
    yield be
    _backends._registry.pop("torchcpu", None)


def test_run_record_of_a_gpu_fit(torchcpu):
    """fit_info_ of a fit through the GPU code: the device's diagnostics with
    the runtime versions, the phases with the parts that ran on the CPU, and
    nothing that needs PyTorch to unpickle."""
    import torch

    X = np.random.default_rng(0).normal(size=(500, 5))
    km = HartiganKMeans(6, algorithm="hogwild", backend="torchcpu", random_state=0).fit(X)
    ref = HartiganKMeans(6, algorithm="hogwild", random_state=0).fit(X)
    assert np.array_equal(km.labels_, ref.labels_) and km.inertia_ == ref.inertia_
    assert km.n_iter_ == ref.n_iter_
    gpu = km.fit_info_["gpu"]
    assert gpu["compute_capability"] is None  # not a CUDA device
    triton = gpu["versions"]["triton"]
    assert gpu["versions"] == {
        "hartigan-gpu": hartigan_gpu.__version__,
        "torch": str(torch.__version__),
        "triton": triton,
        "cuda": torch.version.cuda,
    }
    assert (triton is None) == (importlib.util.find_spec("triton") is None)
    rows = {(p["phase"], p["device"]): p for p in km.fit_info_["phases"]}
    assert ("search", "cpu (PyTorch)") in rows
    for part in ("init", "exact check", "moments"):
        assert (part, "cpu") in rows
    assert all(p["device"] in ("cpu", "cpu (PyTorch)") for p in km.fit_info_["phases"])
    summary = km.fit_info_["summary"]
    assert summary.startswith("hogwild on torchcpu (cpu; torch kernels, ")
    assert "; CPU phases: " in summary
    choice = km.fit_info_["backend_choice"]
    assert choice == {"requested": "torchcpu", "ran": "torchcpu",
                      "reason": "requested by name", "considered": []}  # fmt: skip
    _plain(km.fit_info_)


def test_phases_of_the_cpu_parts_of_a_gpu_fit(torchcpu):
    """The exact resumption (algorithm="sequential") and the polish of
    streamed data run on the CPU backend, and are reported so."""
    from hartigan import _backends

    X = np.random.default_rng(0).normal(size=(40, 2))
    lab = np.arange(40, dtype=np.int32) % 3
    res = torchcpu.run(X - X.mean(0), None, lab, 3, {"algorithm": "sequential"})
    assert [p["device"] for p in res.info["phases"]] == ["cpu"]
    streamed = CUDABackend(name="torchcpu-streamed", device="cpu", kernels="torch",
                           placement="streamed")  # fmt: skip
    register_backend(streamed, overwrite=True)
    try:
        X = np.random.default_rng(1).normal(size=(600, 4))
        kw = dict(algorithm="hogwild", finish="polish", patience=1, random_state=0)
        km = HartiganKMeans(5, backend="torchcpu-streamed", **kw).fit(X)
        ref = HartiganKMeans(5, **kw).fit(X)
        assert np.array_equal(km.labels_, ref.labels_) and km.n_iter_ == ref.n_iter_
        assert km.fit_info_["gpu"]["placement"] == "streamed" and km.fit_info_["n_polish"] > 0
        rows = {(p["phase"], p["device"]) for p in km.fit_info_["phases"]}
        assert {("search", "cpu (PyTorch)"), ("polish", "cpu")} <= rows
        assert "polish" in km.fit_info_["summary"]
    finally:
        _backends._registry.pop("torchcpu-streamed", None)


_BLOCK_TORCH = """
import importlib.abc, pickle, sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "triton"):
            raise ImportError("blocked: " + name)

sys.meta_path.insert(0, Block())
import numpy as np

import warnings

with open(sys.argv[1], "rb") as f, warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    km = pickle.load(f)
assert not [w for w in caught if type(w.message).__name__ == "HartiganVersionWarning"]
X, ref = np.load(sys.argv[2]), np.load(sys.argv[3])
assert (km.predict(X) == ref).all() and km.backend_ == "torchcpu"
assert np.allclose(km.transform(X[:5]) ** 2, ((X[:5, None] - km.cluster_centers_) ** 2).sum(-1))
assert km.fit_info_["gpu"]["versions"]["torch"]
assert not [m for m in sys.modules if m.split(".")[0] in ("torch", "triton")]
print("OK", type(km).__name__)
"""


def test_gpu_fitted_model_loads_without_torch(torchcpu, tmp_path):
    """A model fitted through the GPU code loads and predicts identically in
    a process where PyTorch cannot be imported."""
    X = np.random.default_rng(0).normal(size=(500, 5))
    km = HartiganKMeans(6, algorithm="hogwild", backend="torchcpu", random_state=0).fit(X)
    (tmp_path / "km.pkl").write_bytes(pickle.dumps(km))
    np.save(tmp_path / "X.npy", X)
    np.save(tmp_path / "pred.npy", km.predict(X))
    out = subprocess.run(
        [sys.executable, "-c", _BLOCK_TORCH, *(str(tmp_path / f) for f in ("km.pkl", "X.npy",
                                                                           "pred.npy"))],
        capture_output=True, text=True,
    )  # fmt: skip
    assert out.returncode == 0 and "OK HartiganKMeans" in out.stdout, out.stdout + out.stderr
