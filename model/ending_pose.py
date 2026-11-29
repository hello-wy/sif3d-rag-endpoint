"""Final gaze/scene terminal-pose retrieval and frozen-predictor residual fusion.

Only the three branches used by run368 are retained. Retrieval accepts no
motion, future labels, sample IDs, scene IDs or recording IDs.
"""
from typing import Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

def _finite(x: Tensor) -> Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

def _as_gaze(gaze: Tensor) -> Tensor:
    if gaze.ndim == 4:
        if gaze.shape[2] != 1:
            raise ValueError(f"gaze must have one point per frame, got {tuple(gaze.shape)}")
        gaze = gaze[:, :, 0]
    if gaze.ndim != 3 or gaze.shape[-1] != 3:
        raise ValueError(f"gaze must be [B,T,3] or [B,T,1,3], got {tuple(gaze.shape)}")
    return _finite(gaze)

def reference_frame(history_joints: Tensor, pelvis_index: int = 0) -> Tuple[Tensor, Tensor]:
    """Return origin and a fixed world-to-reference basis from history only.

    GIMO uses y as vertical.  The horizontal heading is estimated from the
    last-frame shoulder/hip width and falls back to observed pelvis velocity.
    The basis columns are local right, up, and forward axes in world space.
    """
    if history_joints.ndim != 3 or history_joints.shape[-1] != 3:
        raise ValueError("history_joints must be [T,J,3]")
    h = _finite(history_joints)
    origin = h[-1, pelvis_index]
    up = h.new_tensor([0.0, 1.0, 0.0])
    right = None
    for a, b in ((2, 1), (16, 15), (1, 2)):
        if max(a, b) < h.shape[1]:
            v = h[-1, a] - h[-1, b]
            if torch.linalg.vector_norm(v[[0, 2]]) > 1e-5:
                right = F.normalize(v * torch.tensor([1.0, 0.0, 1.0], device=h.device, dtype=h.dtype), dim=0)
                break
    if right is None:
        velocity = h[-1, pelvis_index] - h[0, pelvis_index]
        if torch.linalg.vector_norm(velocity[[0, 2]]) > 1e-5:
            forward = F.normalize(velocity * torch.tensor([1.0, 0.0, 1.0], device=h.device, dtype=h.dtype), dim=0)
            right = F.normalize(torch.linalg.cross(up, forward, dim=0), dim=0)
        else:
            right = h.new_tensor([1.0, 0.0, 0.0])
    forward = F.normalize(torch.linalg.cross(right, up, dim=0), dim=0)
    right = F.normalize(torch.linalg.cross(up, forward, dim=0), dim=0)
    basis = torch.stack((right, up, forward), dim=-1)
    return origin, basis

def to_reference(points: Tensor, origin: Tensor, basis: Tensor) -> Tensor:
    return (_finite(points) - origin) @ basis

def geometry_features(history_gaze, scene):
    gaze = _as_gaze(history_gaze)
    if scene.ndim != 3 or scene.shape[-1] != 3 or scene.shape[0] != len(gaze):
        raise ValueError('Expected matching gaze[B,6,1,3] and scene[B,N,3]')
    B, T = gaze.shape[:2]
    if T != 6 or scene.shape[1] == 0:
        raise ValueError('Expected six observed frames and a nonempty scene')
    origins = gaze[:, -1]
    bases = torch.eye(3, device=gaze.device, dtype=gaze.dtype).expand(B, -1, -1)
    joints = gaze.new_zeros(B, T, 23, 3)
    gaze = torch.stack([to_reference(gaze[b], origins[b], bases[b]) for b in range(B)])
    scene_local = torch.stack([to_reference(scene[b], origins[b], bases[b]) for b in range(B)])
    pelvis = joints[:, -1:, 0:1]
    gaze_delta = torch.diff(gaze, dim=1, prepend=gaze[:, :1])
    valid = torch.zeros((B, T), dtype=torch.bool, device=gaze.device)
    gaze_feat = torch.cat([gaze - pelvis.squeeze(2), gaze_delta, valid.unsqueeze(-1).float()], dim=-1)
    scene_local = _finite(scene_local - pelvis.squeeze(1))
    scene_feat = torch.cat([scene_local, scene_local.square()], dim=-1).mean(dim=1)
    offset = scene_local - (gaze[:, -1] - pelvis[:, -1, 0])[:, None]
    weights = torch.softmax(-offset.square().sum(-1) / (2 * .5 ** 2), dim=1)
    focused = (torch.cat([offset, offset.square()], -1) * weights[..., None]).sum(1)
    scene_feat = torch.cat([scene_feat, focused], -1)
    x = ((offset[..., 0] + 3.) / 1.5).floor().long()
    y = ((offset[..., 1] + 1.5) / 1.).floor().long()
    z = ((offset[..., 2] + 3.) / 1.5).floor().long()
    inside = (x >= 0) & (x < 4) & (y >= 0) & (y < 3) & (z >= 0) & (z < 4)
    index = x.clamp(0, 3) * 12 + y.clamp(0, 2) * 4 + z.clamp(0, 3)
    histogram = scene_local.new_zeros(B, 48)
    histogram.scatter_add_(1, index, inside.to(scene_local.dtype))
    return gaze_feat, torch.cat([scene_feat, 10 * histogram / scene_local.shape[1]], -1)


class EndingPoseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        dimension = 6 * 7 + 60 + 768
        self.ending_head = nn.Sequential(nn.Linear(dimension, 128), nn.LayerNorm(128),
            nn.GELU(), nn.Dropout(.25), nn.Linear(128, 69))
        self.register_buffer('input_mean', torch.zeros(dimension))
        self.register_buffer('input_std', torch.ones(dimension))
        self.register_buffer('pose_mean', torch.zeros(69))
        self.register_buffer('pose_std', torch.ones(69))
        self.query_projection = nn.Linear(69, 69, bias=False)
        self.key_projection = nn.Linear(69, 69, bias=False)

    def forward(self, gazes, scenes, scene_global, gaze_tokens):
        step = max(1, scenes.shape[1] // 4096)
        gaze, geometry = geometry_features(gazes, scenes[:, ::step][:, :4096])
        semantic = torch.cat((F.normalize(scene_global, dim=-1),
            F.normalize(gaze_tokens.mean(1), dim=-1),
            F.normalize(gaze_tokens[:, -1], dim=-1)), -1)
        context = torch.cat((geometry, semantic.to(geometry)), -1)
        inputs = torch.cat((gaze.flatten(1), context), -1)
        posture = self.ending_head(((inputs - self.input_mean) / self.input_std).clamp(-10, 10))
        return F.normalize(F.pad(self.query_projection(posture), (0, 187)), dim=-1)


def global_retrieve(query, keys, k=3):
    if query.ndim != 2 or keys.ndim != 2 or query.shape[1] != keys.shape[1]:
        raise ValueError('Queries and keys must have matching dimensions')
    if not 1 <= k <= len(keys):
        raise ValueError('Top-K must fit the complete training bank')
    similarity = F.normalize(query, dim=-1) @ F.normalize(keys.to(query), dim=-1).T
    scores, ids = similarity.topk(k, dim=-1)
    return ids, scores


class EndingRankFusion(nn.Module):
    def __init__(self, rank_mix, early_mix):
        super().__init__()
        if rank_mix.shape != (3,) or early_mix.numel() != 1:
            raise ValueError('The final model requires three scalar rank coefficients')
        self.register_buffer('terminal_rank_mix', rank_mix)
        self.register_buffer('mix', early_mix)

    def forward(self, base, history, poses, basis):
        observed = (history[:, -1] - history[:, -1, :1]) @ basis
        time = torch.linspace(.1, 1., base.shape[1], device=base.device, dtype=base.dtype)
        prior = ((1-time)[None, None, :, None, None] * observed[:, None, None]
                 + time[None, None, :, None, None] * poses[:, :, None])
        relative = (base-base[:, :, :1]) @ basis[:, None]
        difference = prior-relative[:, None]
        early = self.mix*difference.mean(1)
        coefficients = self.terminal_rank_mix[None, :, None, None, None]
        terminal = (coefficients*difference).sum(1)
        ramp = torch.zeros_like(time)
        frames = min(4, len(time))
        ramp[-frames:] = torch.linspace(1/frames, 1, frames, device=base.device, dtype=base.dtype)
        delta = early+ramp[None, :, None, None]*(terminal-early)
        delta = (delta-delta[:, :, :1]) @ basis.transpose(-1, -2)[:, None]
        return torch.cat((base[:, :, :1], base[:, :, 1:]+delta[:, :, 1:]), 2)


def pool_ending_predictions(predictions, baseline, terminal_scale):
    if not predictions or any(p.shape != baseline.shape for p in predictions):
        raise ValueError('All branches must match the original prediction')
    if not 0 <= terminal_scale <= 2:
        raise ValueError('Terminal residual scale must lie in [0, 2]')
    correction = torch.stack([p-baseline for p in predictions]).mean(0)
    prediction = torch.cat((baseline[:, :, :1], baseline[:, :, 1:]+correction[:, :, 1:]), 2)
    future = prediction[:, 6:]
    ramp = baseline.new_zeros(future.shape[1])
    ramp[-4:] = torch.linspace(.25, 1., 4, device=baseline.device, dtype=baseline.dtype)
    future = future+(terminal_scale-1)*ramp[None, :, None, None]*(future-baseline[:, 6:])
    return torch.cat((prediction[:, :6], torch.cat((baseline[:, 6:, :1], future[:, :, 1:]), 2)), 1)


class EndingPoseBranch(nn.Module):
    def __init__(self, member):
        super().__init__()
        self.encoder = EndingPoseEncoder()
        self.encoder.load_state_dict(member['encoder'], strict=True)
        self.register_buffer('keys', member['keys'])
        self.register_buffer('values', member['values'])
        if self.keys.shape[1:] != (256,) or self.values.shape != (len(self.keys), 23, 3):
            raise ValueError('Expected 256D keys paired with individual 23-joint ending poses')
        if not torch.isfinite(self.keys).all() or not torch.isfinite(self.values).all():
            raise ValueError('The training bank contains non-finite tensors')
        self.fusion = EndingRankFusion(member['rank_mix'], member['early_mix'])


class EndingPoseRAG(nn.Module):
    def __init__(self, backbone, package):
        super().__init__()
        if package['version'] != 'ending-pose-run368-v1' or len(package['members']) != 3:
            raise ValueError('Expected the released three-branch run368 package')
        if (backbone.input_seq_len, backbone.output_seq_len) != (6, 10):
            raise ValueError('Expected the original six-observation/ten-future predictor')
        self.backbone = backbone.requires_grad_(False).eval()
        self.branches = nn.ModuleList([EndingPoseBranch(m) for m in package['members']])
        self.branches.requires_grad_(False).eval()
        self.terminal_scale = package['terminal_scale']
        self._semantic = {}
        backbone.traj_predictor.pointnet.register_forward_hook(
            lambda module, inputs, output: self._semantic.update(scene_global=output[1]))
        backbone.traj_predictor.gaze_encoder.register_forward_hook(
            lambda module, inputs, output: self._semantic.update(gaze_tokens=output))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.branches.eval()
        return self

    @torch.no_grad()
    def forward(self, motions, joints, scenes, gazes, occupancy):
        if scenes.shape[1] != 32768:
            raise ValueError('The released semantic keys require 32768 scene points')
        latent, base, aux = self.backbone(motions, joints, scenes, gazes, occupancy, return_aux=True)
        basis = torch.stack([reference_frame(item)[1] for item in joints])
        predictions, queries, retrieved, similarities = [], [], [], []
        for branch in self.branches:
            query = branch.encoder(gazes, scenes, **self._semantic)
            ids, scores = global_retrieve(query, branch.keys)
            poses = branch.values[ids] @ basis[:, None]
            future = branch.fusion(base[:, 6:], joints, poses, basis)
            predictions.append(torch.cat((base[:, :6], future), 1))
            queries.append(query)
            retrieved.append(ids)
            similarities.append(scores)
        prediction = pool_ending_predictions(predictions, base, self.terminal_scale)
        return latent, prediction, dict(aux, pre_rag_joints=base, query=queries,
            retrieved_ids=retrieved, scores=similarities, member_predictions=predictions)
