from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from model.ending_pose import (EndingPoseRAG, EndingRankFusion, geometry_features,
    global_retrieve, pool_ending_predictions, reference_frame)
from scripts.evaluate_ending_pose import digest, load_split, metrics

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def package():
    return torch.load(ROOT/'artifacts/ending_pose/weights.pt', map_location='cpu')


def test_released_weights_checksum_and_training_bank(package):
    import json
    manifest = json.loads((ROOT/'artifacts/ending_pose/manifest.json').read_text())
    assert digest(ROOT/'artifacts/ending_pose/weights.pt') == manifest['export_sha256']
    assert len(package['members']) == 3
    for member in package['members']:
        assert member['keys'].shape == (1650, 256)
        assert member['values'].shape == (1650, 23, 3)
        assert torch.count_nonzero(member['values'][:, 0]) == 0
        assert torch.isfinite(member['rank_mix']).all()


def test_retrieval_is_only_global_cosine():
    torch.manual_seed(42)
    keys, query = torch.randn(1650, 256), torch.randn(2, 256)
    ids, scores = global_retrieve(query, keys)
    expected = (F.normalize(query, dim=-1) @ F.normalize(keys, dim=-1).T).topk(3)
    assert torch.equal(ids, expected.indices)
    assert torch.equal(scores, expected.values)
    with pytest.raises(ValueError):
        global_retrieve(query, keys, 0)


def test_geometry_is_translation_invariant_and_ignores_unknown_validity():
    torch.manual_seed(7)
    gaze, scene = torch.randn(2, 6, 1, 3), torch.randn(2, 64, 3)
    a, b = geometry_features(gaze, scene)
    c, d = geometry_features(gaze+2, scene+2)
    torch.testing.assert_close(a, c, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(b, d, atol=2e-6, rtol=2e-6)
    assert a.shape == (2, 6, 7) and b.shape == (2, 60)
    assert torch.count_nonzero(a[:, :, -1]) == 0
    with pytest.raises(ValueError):
        geometry_features(gaze[:, :5], scene)


def test_rank_fusion_preserves_every_pelvis_coordinate(package):
    torch.manual_seed(11)
    base, history = torch.randn(2, 10, 23, 3), torch.randn(2, 6, 23, 3)
    basis = torch.stack([reference_frame(h)[1] for h in history])
    member = package['members'][0]
    fusion = EndingRankFusion(member['rank_mix'], member['early_mix'])
    poses = member['values'][:6].reshape(2, 3, 23, 3) @ basis[:, None]
    result = fusion(base, history, poses, basis)
    assert torch.equal(result[:, :, 0], base[:, :, 0])
    assert torch.isfinite(result).all()
    assert not torch.equal(result[:, :, 1:], base[:, :, 1:])


def test_pooling_uses_only_last_four_frames_for_extra_scale():
    base = torch.zeros(1, 16, 23, 3)
    branches = [base+v for v in (1., 2., 3.)]
    unscaled = pool_ending_predictions(branches, base, 1.)
    scaled = pool_ending_predictions(branches, base, 1.5)
    assert torch.equal(scaled[:, :, 0], base[:, :, 0])
    assert torch.equal(scaled[:, :12], unscaled[:, :12])
    torch.testing.assert_close(scaled[:, -4:, 1:, 0].mean(-1), torch.tensor([[2.25, 2.5, 2.75, 3.]]))
    with pytest.raises(ValueError):
        pool_ending_predictions([], base, 1.)


class FakeScene(nn.Module):
    def forward(self, scene):
        return scene.new_zeros(len(scene), 256, 1), scene.new_ones(len(scene), 256)


class FakeGaze(nn.Module):
    def forward(self, gaze):
        return gaze.new_ones(len(gaze), 16, 256)


class FakeBackbone(nn.Module):
    input_seq_len, output_seq_len = 6, 10

    def __init__(self):
        super().__init__()
        self.traj_predictor = nn.Module()
        self.traj_predictor.pointnet = FakeScene()
        self.traj_predictor.gaze_encoder = FakeGaze()
        self.anchor = nn.Parameter(torch.ones(()))
        self.calls = 0

    def forward(self, motions, joints, scenes, gazes, occupancy, return_aux=False):
        self.calls += 1
        self.traj_predictor.pointnet(scenes)
        self.traj_predictor.gaze_encoder(gazes)
        base = joints[:, -1:].repeat(1, 16, 1, 1)
        return motions, base, {'future_hidden': motions.new_zeros(len(motions), 10, 256)}


def test_ensemble_calls_backbone_once_and_freezes_every_module(package):
    pipeline = EndingPoseRAG(FakeBackbone(), package).eval()
    assert all(not p.requires_grad for p in pipeline.parameters())
    assert not pipeline.train().backbone.training
    assert not pipeline.branches.training
    motions = torch.zeros(1, 6, 38)
    joints = torch.randn(1, 6, 23, 3)
    scene, gaze = torch.randn(1, 32768, 3), torch.randn(1, 6, 1, 3)
    _, result, aux = pipeline(motions, joints, scene, gaze, torch.zeros(1))
    assert pipeline.backbone.calls == 1
    assert len(aux['query']) == 3
    assert torch.equal(result[:, :, 0], aux['pre_rag_joints'][:, :, 0])
    with pytest.raises(ValueError):
        pipeline(motions, joints, scene[:, :4096], gaze, torch.zeros(1))


def test_metrics_are_pelvis_relative_and_endpoint_is_last_frame():
    target = torch.zeros(1, 10, 23, 3)
    prediction = target+3
    assert metrics(prediction, target)['mpjpe_mm'] == 0
    prediction[:, -1, 1:, 0] += 1
    result = metrics(prediction, target)
    assert result['endpoint_mpjpe_mm'] > result['mpjpe_mm'] > 0


def test_rejects_incomplete_cache(tmp_path):
    import pandas as pd
    pd.DataFrame(dict(sequence_path=['a'], scene=['s'], start_frame=[0])).to_csv(tmp_path/'test.csv', index=False)
    cache = tmp_path/'cache/test'
    cache.mkdir(parents=True)
    for field in ['gazes', 'poses_input', 'joints_input', 'joints_label', 'occ_map', 'scene_points_32768']:
        torch.save(torch.empty(0), cache/(field+'.pth'))
    with pytest.raises(ValueError, match='count mismatch'):
        load_split(tmp_path, 'test')
