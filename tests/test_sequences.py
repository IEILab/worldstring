"""Validate the input layout and pose-dependent predictions of every clip."""

import pytest
import torch

import worldstring as ws


@pytest.mark.parametrize(
    "family,count", [("articulated", 10), ("skinned", 7), ("soft", 5)]
)
def test_clips(family, count):
    model = ws.load_model(family)
    names = ws.list_examples(family)
    assert len(set(names)) == count
    if family == "skinned":
        assert set(names) == {
            "felidae",
            "canidae",
            "equidae",
            "bovidae",
            "hippopotamidae",
            "human_female",
            "human_male",
        }
    for name in names:
        clip = ws.load_sequence(name)
        assert len(clip) == 30
        for index in (0, 29):
            sample = ws.load_example(name, frame=index)
            torch.testing.assert_close(sample["keypoints"], clip[index]["keypoints"])
            if family == "skinned":
                torch.testing.assert_close(sample["betas"], clip[index]["betas"])
            else:
                assert sample["object_id"] == name
        kp = torch.stack([sample["keypoints"] for sample in clip])
        assert kp.shape[2] == 3 and kp.isfinite().all() and kp.abs().max() <= 0.5
        assert kp.unique(dim=0).shape[0] == 30
        if family == "skinned":
            n = 10 if name.startswith("human_") else 41
            assert clip[0]["betas"].shape == (n,)
            assert all(torch.equal(s["betas"], clip[0]["betas"]) for s in clip)
        else:
            assert all(s["object_id"] == name for s in clip)
        # Query the same points at the two ends and the middle of the clip.
        values = []
        for i in (0, 15, 29):
            state = model.encode(**clip[i])
            pred = model.query(state, kp[0], normals=True)
            for tensor in (pred.logits, pred.sdf, pred.normals):
                assert tensor.isfinite().all()
            values.append(pred.sdf.detach())
        assert (values[0] - values[1]).abs().max() > 1e-6


def test_invalid_clip_requests():
    for frame in (-1, 30):
        with pytest.raises(ValueError):
            ws.load_example("laptop", frame)
    with pytest.raises(ValueError):
        ws.load_sequence("unknown")
    with pytest.raises(ValueError):
        ws.load_example("duck", 1)
    with pytest.raises(ValueError):
        ws.list_examples("duck")
