import json
from pathlib import Path

import numpy as np
import pytest
from usrp_studio.recognition import iq_input, predict, LABELS, load_model, scores
from usrp_studio.recognition import checkpoint
from usrp_studio.segments import blocks, read_block, library, read_window


def test_input_shapes_and_bounds(tmp_path):
    x = np.arange(2050) + 1j*np.arange(2050)[::-1]
    p = tmp_path / "test.npy"
    for values in [x, x[:2048].reshape(2, 1024), np.stack((x.real[:1024], x.imag[:1024])),
                   np.stack((x.real[:1024], x.imag[:1024]), axis=1)]:
        np.save(p, values)
        np.testing.assert_array_equal(read_block(p, 0), x[:1024])
        with pytest.raises(ValueError):
            read_block(p, -1)
    for bad in [x[:1023], x.real, np.array([None], dtype=object), np.full(1024, np.nan+1j)]:
        np.save(p, bad)
        with pytest.raises(ValueError):
            read_block(p, 0)


def test_library_rejects_path_escape(tmp_path):
    doc = dict(length=1024, rate=400000, kind="recovered",
               records=[dict(file="../bad.npy", count=1, tx="T3", mod="BPSK", split="test")])
    (tmp_path/"manifest.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        library(tmp_path)


@pytest.mark.parametrize("task", LABELS)
def test_recovered_iq_independent_of_other_segments(task):
    rng = np.random.default_rng(3)
    z = rng.normal(size=(7, 1024)) + 1j*rng.normal(size=(7, 1024))
    x=iq_input(z,task)
    assert x.shape==(7,1024,2)
    np.testing.assert_allclose(x[3], iq_input(z[3],task)[0], atol=2e-5)
    expected=z[3] if task=="emitter" else z[3]/np.sqrt(np.mean(abs(z[3])**2))
    np.testing.assert_allclose(x[3,:,0]+1j*x[3,:,1],expected,rtol=1e-5)
    with pytest.raises(ValueError):
        predict(z[3]*0, task, Path("."))


@pytest.mark.parametrize("task", LABELS)
def test_exported_model(task):
    folder = Path(__file__).resolve().parents[1] / "assets" / "models"
    model=load_model(folder,task)
    assert len(model[1])==8 and sum(b[2] is not None for b in model[1])==3
    result = predict(np.exp(.013j*np.arange(1024)), task, folder)
    assert set(k for k, _ in result) == set(LABELS[task])
    assert sum(v for _, v in result) == pytest.approx(1)

@pytest.mark.parametrize("count,index,first",[(1,0,0),(5,3,0),(16,8,0),(30,0,0),(30,14,6),(30,29,14)])
def test_constellation_window_is_contiguous_and_stays_in_recording(tmp_path,count,index,first):
    raw=np.arange(count*1024,dtype=np.complex64)
    path=tmp_path/"recording.npy"
    np.save(path,raw.reshape(-1,1024))
    block,window=read_window(path,index)
    assert window.first==first and window.count==min(count,16)
    np.testing.assert_array_equal(block,read_block(path,index))
    assert not np.shares_memory(block,window.samples)
    begin=first*1024
    end=begin+window.count*1024
    np.testing.assert_array_equal(window.samples,raw[begin:end])
    np.testing.assert_array_equal(window.symbols,raw[begin:end:16])


def test_recovered_rotation_preserves_samples_and_resets_between_frames():
    from usrp_studio.segments import ConstellationWindow
    from usrp_studio.labview_compat import symbol_map
    rng = np.random.default_rng(719)
    expected = rng.choice(symbol_map("64QAM"), size=1024)
    # A phase reset within a slice, followed by a different residual drift.
    parts = []
    for points, phase, rate in [(expected[:485], .45, 12), (expected[485:], -.56, -20)]:
        t = np.arange(len(points)*16)/16
        z = np.interp(t, np.arange(len(points)), points)
        parts.append(z*np.exp(1j*(phase + rate*2*np.pi/2048*t)))
    data = np.concatenate(parts).astype(np.complex64)
    original = data.copy()
    window = ConstellationWindow(data, 64, 16)
    corrected = window.display_symbols("64QAM")
    np.testing.assert_allclose(abs(corrected), abs(original[::16].astype(complex)), atol=1e-12)
    assert np.mean(abs(corrected**4-expected**4)) < .05
    for mod in ("BPSK", "QPSK", "8PSK", "16PSK", "16QAM"):
        np.testing.assert_array_equal(window.display_symbols(mod), original[::16])
    np.testing.assert_array_equal(data, original)


def test_no_phase_adjustment_for_short_or_uninformative_windows():
    from usrp_studio.segments import ConstellationWindow
    for samples in (np.zeros(1024, complex), np.full(1024, .3+.3j),
                    np.exp(.018j*np.arange(16*24))):
        window = ConstellationWindow(samples, 0, 1)
        np.testing.assert_array_equal(window.display_symbols("64QAM"), window.symbols)


def test_softmax_preserves_small_competing_probabilities(monkeypatch):
    from usrp_studio import recognition
    logits=np.array([[-13.413411,-12.269574,-8.188218,-6.1272454,22.116568,-9.794254]],dtype=np.float32)
    monkeypatch.setattr(recognition,"scores",lambda x,model:logits)
    monkeypatch.setattr(recognition,"load_model",lambda folder,task:None)
    result=recognition.predict(np.ones(1024,dtype=complex),"modulation",None)
    assert result[0][0]=="16QAM"
    assert 0.999999999999 < result[0][1] < 1
    assert all(p>0 for _,p in result)
    assert abs(sum(p for _,p in result)-1)<1e-15

@pytest.mark.parametrize("task", LABELS)
@pytest.mark.parametrize("variant", ["", "epoch1"])
def test_resnet18_pytorch_reference(task, variant):
    root=Path(__file__).resolve().parents[1]/"assets"/"models"
    folder=checkpoint(root, task, 1 if variant else {"modulation":4, "emitter":12}[task])
    with np.load(Path(__file__).parent/"reference"/variant/(task+"_reference.npz"),allow_pickle=False) as ref:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1,user_api="blas"):
            model=load_model(folder,task)
            x=iq_input(ref["raw"],task)
            out=np.concatenate([scores(x[j:j+8],model) for j in range(0,len(x),8)])
        np.testing.assert_allclose(out,ref["logits"],rtol=1e-4,atol=2e-4)
        np.testing.assert_array_equal(out.argmax(1),ref["logits"].argmax(1))

def test_recovered_model_scope_and_held_out_scores():
    import hashlib
    base = Path(__file__).resolve().parents[1]
    audit = json.loads((base/"training/audit_result.json").read_bytes())
    assert not any(audit["overlap"].values())
    for task, counts in (("modulation", (249948,84183,82262)), ("emitter",(342969,114985,113775))):
        model = checkpoint(base/"assets/models", task, {"modulation":4,"emitter":12}[task])
        first = checkpoint(base/"assets/models", task)
        meta = json.loads(first.with_suffix(".json").read_bytes())
        assert meta["task"] == task and meta["best_epoch"] == meta["epochs"] == 1
        assert meta["schedule_epochs"] == (6 if task == "modulation" else 12)
        assert meta["manifest_sha256"] == audit["manifest_sha256"]
        assert tuple(meta[k] for k in ("train","val","test")) == counts
        assert meta["model_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
        matrix = np.asarray(meta["confusion"])
        assert matrix.sum() == counts[-1] and matrix.trace()/matrix.sum() == meta["accuracy"]
        report = json.loads(model.with_suffix(".json").read_bytes())
        assert report["manifest_sha256"] == audit["manifest_sha256"]
        assert report["kind"] == "recovered" and report["architecture"] == "ResNet18-1D"
        assert tuple(report[k] for k in ("train","val","test")) == counts
        if task == "modulation":
            assert report["transmitters"] == ["T6"]
        assert report["model_sha256"] == hashlib.sha256(model.with_suffix(".npz").read_bytes()).hexdigest()
        assert report["best_epoch"] == int(np.argmax(report["validation"])) + 1
        for key in ("", "fp32_", "cpu_"):
            cm = np.asarray(report[key+"confusion"])
            assert cm.sum() == counts[-1]
            assert cm.trace()/cm.sum() == report[key+"accuracy"]


def test_original_library_is_not_an_input_for_recovered_models(tmp_path):
    doc = dict(length=1024,rate=400000,kind="original",records=[
        dict(tx="T6",mod="16QAM",split="train",file="valid_name.npy",count=4)])
    (tmp_path/"manifest.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Recovered"):
        library(tmp_path)
