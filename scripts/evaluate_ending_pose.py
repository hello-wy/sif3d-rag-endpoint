"""Reproduce the released terminal-pose model on every cached test window."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.ending_pose import EndingPoseRAG


def digest(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def metrics(pred, target):
    translation = (pred[:, :, 0]-target[:, :, 0]).norm(dim=-1)*1000
    relative = (pred-pred[:, :, :1])-(target-target[:, :, :1])
    error = relative.norm(dim=-1)*1000
    values = torch.stack([translation.mean(1), translation[:, -1],
        error.mean((1, 2)), error[:, -1].mean(1)], -1).mean(0).tolist()
    return dict(zip(['translation_mm', 'endpoint_translation_mm',
        'mpjpe_mm', 'endpoint_mpjpe_mm'], values))


def load_split(root, split):
    root = Path(root)
    rows = pd.read_csv(root/(split+'.csv'))
    fields = ['gazes', 'poses_input', 'joints_input', 'joints_label', 'occ_map', 'scene_points_32768']
    data = {k: torch.as_tensor(torch.load(root/'cache'/split/(k+'.pth'), map_location='cpu')).float()
            for k in fields}
    if not len(rows) or any(len(v) != len(rows) for v in data.values()):
        raise ValueError('Cache/manifest count mismatch or empty split')
    data['scenes'] = data.pop('scene_points_32768')
    data['joints_input'] = data['joints_input'][:, :, :23].clone()
    data['joints_label'] = data['joints_label'][:, :, :23].clone()
    data['metadata'] = [dict(sequence_id=str(row.sequence_path), scene_id=str(row.scene),
        sample_id=f'{row.sequence_path}:{int(row.start_frame)}') for _, row in rows.iterrows()]
    return data


def equal_tensors(actual, expected):
    if isinstance(actual, list):
        return isinstance(expected, list) and len(actual) == len(expected) and all(
            equal_tensors(a, b) for a, b in zip(actual, expected))
    return torch.equal(actual, expected)


@torch.no_grad()
def main(args):
    import smplx
    from human_body_prior.tools.model_loader import load_vposer
    from config.config import MotionFromGazeConfig
    from model.sif3d_mod import SIF3D

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    torch.set_num_threads(4)
    manifest = json.loads((args.package.parent/'manifest.json').read_text())
    if digest(args.package) != manifest['export_sha256']:
        raise ValueError('Released model package checksum mismatch')
    package = torch.load(args.package, map_location='cpu')
    if digest(args.baseline_checkpoint) != package['baseline_sha256']:
        raise ValueError('Backbone differs from the frozen training predictor')
    config = MotionFromGazeConfig().parse_args([])
    vars(config).update(package['baseline_config'])
    config.use_rag = config.use_refiner = False
    config.batch_size = 1
    if args.vposer_path:
        config.vposer_path = args.vposer_path
    if args.smplx_path:
        config.smplx_path = args.smplx_path
    if not config.occ or config.sample_points != 32768 or config.traj_fusion:
        raise ValueError('Expected occupancy enabled, 32768 points, trajectory fusion disabled')
    vposer, _ = load_vposer(config.vposer_path, vp_model='snapshot')
    body = smplx.create(config.smplx_path, model_type='smplx', gender='neutral',
                        ext='npz', num_pca_comps=12, batch_size=16)
    device = torch.device(args.device)
    backbone = SIF3D(config, vposer, body).to(device).eval()
    weights = torch.load(args.baseline_checkpoint, map_location='cpu')
    backbone.load_prediction_checkpoint(weights)
    pipeline = EndingPoseRAG(backbone, package).to(device).eval()
    data = load_split(args.data, args.split)
    if args.split == 'test' and len(data['metadata']) != 37:
        raise ValueError('The released test protocol requires all 37 windows')
    gathered = {k: [] for k in ['prediction', 'baseline', 'future_hidden', 'member_predictions']}
    branches = {k: [[] for _ in pipeline.branches] for k in ['query', 'retrieved_ids', 'scores']}
    for index in range(len(data['metadata'])):
        torch.manual_seed(config.seed+index)
        inputs = [data[name][index:index+1].to(device)
                  for name in ['poses_input', 'joints_input', 'scenes', 'gazes', 'occ_map']]
        _, prediction, aux = pipeline(*inputs)
        base = aux['pre_rag_joints']
        assert torch.equal(prediction[:, :, 0], base[:, :, 0]), 'Pelvis changed'
        assert torch.isfinite(prediction).all(), 'Non-finite prediction'
        for n, branch in enumerate(pipeline.branches):
            independent = (F.normalize(aux['query'][n], dim=-1) @ F.normalize(branch.keys, dim=-1).T).topk(3).indices
            assert torch.equal(independent, aux['retrieved_ids'][n]), 'Retrieval was not global cosine Top-3'
            for key in branches:
                branches[key][n].append(aux[key][n].cpu())
        gathered['prediction'].append(prediction[:, 6:].cpu())
        gathered['baseline'].append(base[:, 6:].cpu())
        gathered['future_hidden'].append(aux['future_hidden'].cpu())
        gathered['member_predictions'].append(torch.cat([p[:, 6:].cpu() for p in aux['member_predictions']]))
        print(f'Evaluated {index+1}/{len(data["metadata"])}', flush=True)
    saved = {k: (torch.stack(v) if k == 'member_predictions' else torch.cat(v)) for k, v in gathered.items()}
    saved.update({k: [torch.cat(v) for v in per_branch] for k, per_branch in branches.items()})
    saved.update(target=data['joints_label'], metadata=data['metadata'])
    loaded = backbone.state_dict()
    compatible = [k for k in weights if k in loaded and not k.startswith('smplx_model.')]
    assert all(torch.equal(weights[k].cpu(), loaded[k].cpu()) for k in compatible), 'Frozen backbone changed'
    result = dict(samples=len(data['metadata']), baseline=metrics(saved['baseline'], saved['target']),
        improved=metrics(saved['prediction'], saved['target']), frozen_backbone_tensors=len(compatible),
        frozen_backbone_unchanged=True, pelvis_max_change_mm=0., cosine_topk_verified=True,
        key_modalities=['gaze', 'scene'], metadata_selection=False, evaluated_split=args.split,
        member_count=3, backbone_calls_per_window=1, parameter_fitting=False,
        terminal_scale=package['terminal_scale'])
    result['target_met'] = (result['improved']['mpjpe_mm'] < 138 and
        result['improved']['endpoint_mpjpe_mm'] < 171.5) if args.split == 'test' else None
    verification = dict(package_sha256=digest(args.package), baseline_sha256=package['baseline_sha256'])
    if args.reference_predictions:
        reference = torch.load(args.reference_predictions, map_location='cpu')
        verification['all_saved_tensor_fields_bitwise_equal'] = {
            k: equal_tensors(saved[k], reference[k]) for k in saved if k != 'metadata'}
        verification['metadata_equal'] = saved['metadata'] == reference['metadata']
        assert all(verification['all_saved_tensor_fields_bitwise_equal'].values())
        assert verification['metadata_equal']
    if args.expected_metrics:
        expected = json.loads(args.expected_metrics.read_text())
        assert result == expected, f'Reproduction mismatch: {result}'
        verification['metrics_exactly_equal'] = True
    output.mkdir(parents=True, exist_ok=False)
    torch.save(saved, output/'predictions.pt')
    (output/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    (output/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=ROOT/'artifacts/ending_pose/weights.pt')
    parser.add_argument('--data', required=True)
    parser.add_argument('--baseline-checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--vposer-path')
    parser.add_argument('--smplx-path')
    parser.add_argument('--reference-predictions', type=Path)
    parser.add_argument('--expected-metrics', type=Path)
    main(parser.parse_args())
