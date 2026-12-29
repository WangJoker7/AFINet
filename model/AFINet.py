import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torchvision.models as models
from model.MobileNetV3 import mobilenetv3_large


__all__ = ["AFINet"]


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DWBasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(DWBasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, groups=in_planes, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x


class DWConv3(nn.Module):
    def __init__(self, in_planes, out_planes):
        super(DWConv3, self).__init__()
        self.conv = nn.Sequential(
            DWBasicConv2d(in_planes, in_planes, 3 , padding=1),
            BasicConv2d(in_planes, out_planes, 1)
        )

    def forward(self, x):
        return self.conv(x)


class Reduction(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Reduction, self).__init__()
        self.reduce = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, 3, padding=1),
            BasicConv2d(out_channel, out_channel, 3, padding=1)
        )

    def forward(self, x):
        return self.reduce(x)


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out

        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x1 = torch.cat([avg_out, max_out], 1)
        x2 = self.conv1(x1)

        return self.sigmoid(x2)


class SpatialAttention_no_sig(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention_no_sig, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x1 = torch.cat([avg_out, max_out], 1)
        x2 = self.conv1(x1)

        return x2


class MSMF(nn.Module):
    def __init__(self, channel):
        super(MSMF, self).__init__()
        if channel % 4 != 0:
            raise ValueError("MSMF expects the channel number to be divisible by 4")

        self.groups = 4
        self.split_channel = channel // self.groups
        self.branches = nn.ModuleList([
            nn.Identity(),
            DWBasicConv2d(
                self.split_channel, self.split_channel, 3,
                padding=1, dilation=1
            ),
            DWBasicConv2d(
                self.split_channel, self.split_channel, 3,
                padding=2, dilation=2
            ),
            DWBasicConv2d(
                self.split_channel, self.split_channel, 3,
                padding=3, dilation=3
            )
        ])

    def _channel_shuffle(self, x):
        b, c, h, w = x.size()
        x = x.view(b, self.groups, c // self.groups, h, w)
        x = torch.transpose(x, 1, 2).contiguous()
        return x.view(b, c, h, w)

    @staticmethod
    def _snake_scan(x):
        b, c, h, w = x.size()
        x_snake = x.clone()
        x_snake[:, :, 1::2, :] = torch.flip(x_snake[:, :, 1::2, :], dims=[-1])

        seq = x_snake.flatten(2)
        steps = torch.arange(
            1, seq.size(-1) + 1, device=seq.device, dtype=seq.dtype
        ).view(1, 1, -1)
        forward_state = seq.cumsum(dim=-1) / steps
        reverse_state = torch.flip(seq, dims=[-1]).cumsum(dim=-1) / steps
        reverse_state = torch.flip(reverse_state, dims=[-1])

        out = 0.5 * (forward_state + reverse_state)
        out = out.view(b, c, h, w).contiguous()
        out[:, :, 1::2, :] = torch.flip(out[:, :, 1::2, :], dims=[-1])
        return out

    def _lite_mamba(self, x):
        state_h, state_v = torch.chunk(x, 2, dim=1)
        state_h = self._snake_scan(state_h)
        state_v = self._snake_scan(state_v.transpose(2, 3))
        state_v = state_v.transpose(2, 3).contiguous()
        return torch.cat((state_h, state_v), dim=1)

    def forward(self, x_in):
        parts = torch.chunk(x_in, self.groups, dim=1)
        branch_feats = [branch(part) for branch, part in zip(self.branches, parts)]
        x_multiscale = self._channel_shuffle(torch.cat(branch_feats, dim=1))
        x_scan = self._lite_mamba(x_multiscale)
        # Keep the global scan as a light refinement. Giving the cumulative
        # scan equal strength over-smooths small objects and destabilizes later
        # spatial-attention feedback rounds.
        x_enhanced = x_multiscale + 0.1 * (x_scan - x_multiscale)
        return x_in + 0.5 * x_enhanced


class LCAF(nn.Module):
    def __init__(self, channel=1):
        super(LCAF, self).__init__()
        self.smooth = nn.AvgPool2d(3, stride=1, padding=1)
        self.conv_fuse = nn.Conv2d(channel * 4, channel, 3, padding=1, bias=True)
        nn.init.zeros_(self.conv_fuse.weight)
        nn.init.zeros_(self.conv_fuse.bias)

    def _local_contrast(self, x):
        return torch.abs(x - self.smooth(x))

    def forward(self, sa, fb_sa):
        fb_sa = F.interpolate(fb_sa, size=sa.size()[2:], mode='bilinear', align_corners=False)
        fb_sa = self.smooth(fb_sa)

        sa_prob = torch.sigmoid(sa)
        fb_prob = torch.sigmoid(fb_sa)
        prob_diff = torch.abs(sa_prob - fb_prob)
        contrast_diff = torch.abs(
            self._local_contrast(sa_prob) - self._local_contrast(fb_prob)
        )
        correction = self.conv_fuse(torch.cat((sa, fb_sa, prob_diff, contrast_diff), dim=1))

        return correction + sa


class SAFR(nn.Module):
    def __init__(self, channel):
        super(SAFR, self).__init__()
        self.bconv = DWConv3(channel, channel)

        self.ca = ChannelAttention(channel)
        # self.sa = SpatialAttention()
        self.sa_no_sig = SpatialAttention_no_sig()

        self.lcaf = LCAF()

        self.FG_conv = BasicConv2d(channel, channel, 3, padding=1)
        self.BG_conv = BasicConv2d(channel, channel, 3, padding=1)
        self.FBG_conv = BasicConv2d(channel * 2, channel, 3, padding=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, fb_sa=None, return_attention=False):
        x_conv = self.bconv(x)
        x_ca = self.ca(x_conv) * x_conv

        A_sa_st = self.sa_no_sig(x_ca)

        if fb_sa is not None:
            A_sa_st = self.lcaf(A_sa_st, fb_sa)

        A_sa = self.sigmoid(A_sa_st)

        x_fg = self.FG_conv(A_sa * x_ca)
        x_bg = self.BG_conv((1.0 - A_sa) * x_ca)
        x_fraf = self.FBG_conv(torch.cat((x_fg, x_bg), 1))
        x_fraf = x_fraf + x

        if return_attention:
            return x_fraf, A_sa
        return x_fraf


class SAFR2(nn.Module):
    def __init__(self, channel):
        super(SAFR2, self).__init__()
        self.bconv = DWConv3(channel, channel)

        self.ca = ChannelAttention(channel)
        self.sa_no_sig = SpatialAttention_no_sig()

        self.FG_conv = BasicConv2d(channel, channel, 3, padding=1)
        self.BG_conv = BasicConv2d(channel, channel, 3, padding=1)
        self.FBG_conv = BasicConv2d(channel * 2, channel, 3, padding=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_conv = self.bconv(x)
        x_ca = self.ca(x_conv) * x_conv

        A_fbsa = self.sa_no_sig(x_ca)
        A_sa = self.sigmoid(A_fbsa)

        x_fg = self.FG_conv(A_sa * x_ca)
        x_bg = self.BG_conv((1.0 - A_sa) * x_ca)
        x_fraf = self.FBG_conv(torch.cat((x_fg, x_bg), 1))
        x_fraf = x_fraf + x

        return x_fraf, A_fbsa


class AdaptiveIterController(nn.Module):
    """Decide whether one more spatial-attention feedback step is useful."""

    def __init__(self, num_high_levels=3, num_decisions=2, eps=1e-6):
        super(AdaptiveIterController, self).__init__()
        self.num_high_levels = int(num_high_levels)
        self.num_decisions = int(num_decisions)
        self.eps = float(eps)
        if self.num_decisions < 1:
            raise ValueError("num_decisions must be positive")
        state_dim = 3 + self.num_high_levels + 4
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True)
        )
        # Both rounds share the utility rule; iter_ratio identifies the round.
        self.continue_head = nn.Linear(16, 1)
        self.gain_head = nn.Linear(16, 1)

        # Training-set statistics, not learned parameters or batch-dependent BN.
        # Normalize image states only; keep the final iteration ratio unchanged.
        self.register_buffer('state_mean', torch.zeros(state_dim - 1))
        self.register_buffer('state_m2', torch.zeros(state_dim - 1))
        self.register_buffer('state_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('state_norm_ready', torch.zeros((), dtype=torch.bool))
        self.collect_state_stats = False

    def begin_state_calibration(self):
        self.state_mean.zero_()
        self.state_m2.zero_()
        self.state_count.zero_()
        self.state_norm_ready.zero_()
        self.collect_state_stats = True

    def finish_state_calibration(self):
        if self.state_count.item() < 2:
            raise RuntimeError('controller calibration needs at least two states')
        self.state_norm_ready.fill_(True)
        self.collect_state_stats = False

    def _normalize_dynamic_state(self, state):
        collecting = self.training and self.collect_state_stats
        if collecting:
            with torch.no_grad():
                # Merge moments during a separate, no-gradient calibration pass.
                batch_size = state.size(0)
                batch_mean = state.mean(dim=0)
                batch_m2 = (state - batch_mean).square().sum(dim=0)
                old_count = self.state_count.to(dtype=state.dtype)
                total_count = old_count + batch_size
                delta = batch_mean - self.state_mean
                self.state_mean.add_(delta * batch_size / total_count)
                self.state_m2.add_(
                    batch_m2 + delta.square() * old_count * batch_size / total_count
                )
                self.state_count.add_(batch_size)

        # Never train against changing input scales: use moments only after
        # the complete training-set calibration has finished.
        if self.state_norm_ready.item():
            variance = self.state_m2 / self.state_count.clamp_min(1)
            return (state - self.state_mean) / variance.clamp_min(self.eps).sqrt()
        # The saliency-stage checkpoint has no controller calibration yet.
        return state

    def forward(self, fb_attention, prev_fb_attention, high_attentions,
                prediction, prev_prediction, iteration, max_iterations,
                decision_index):
        if len(high_attentions) != self.num_high_levels:
            raise ValueError("unexpected number of high-level attention maps")
        if not 0 <= decision_index < self.num_decisions:
            raise ValueError(
                "decision_index is outside the configured range"
            )

        # Feedback is kept as logits in LCAF. Convert it to probability only
        # for controller statistics, without changing the feedback path.
        fb_prob = torch.sigmoid(fb_attention.detach())
        prev_fb_prob = torch.sigmoid(prev_fb_attention.detach())
        fb_delta = torch.abs(fb_prob - prev_fb_prob)
        fb_delta_flat = fb_delta.flatten(1)

        d_fb = fb_delta_flat.mean(dim=1, keepdim=True)

        cross_level_difference = []
        for attention in high_attentions:
            attention = attention.detach()
            resized_fb = F.interpolate(
                fb_prob, size=attention.shape[-2:], mode='bilinear',
                align_corners=False
            )
            difference = torch.abs(resized_fb - attention).flatten(1).mean(
                dim=1, keepdim=True
            )
            cross_level_difference.append(difference)
        cross_level_difference = torch.cat(cross_level_difference, dim=1)

        pred_prob = torch.sigmoid(prediction.detach())
        prev_pred_prob = torch.sigmoid(prev_prediction.detach())
        pred_delta_flat = torch.abs(
            pred_prob - prev_pred_prob
        ).flatten(1)
        d_pred = pred_delta_flat.mean(dim=1, keepdim=True)
        d_pred_std = pred_delta_flat.std(
            dim=1, keepdim=True, unbiased=False
        )

        stable_prob = pred_prob.clamp(self.eps, 1.0 - self.eps)
        prev_stable_prob = prev_pred_prob.clamp(
            self.eps, 1.0 - self.eps
        )
        entropy = -(
            stable_prob * torch.log(stable_prob)
            + (1.0 - stable_prob) * torch.log(1.0 - stable_prob)
        ).flatten(1).mean(dim=1, keepdim=True)
        prev_entropy = -(
            prev_stable_prob * torch.log(prev_stable_prob)
            + (1.0 - prev_stable_prob) * torch.log(
                1.0 - prev_stable_prob
            )
        ).flatten(1).mean(dim=1, keepdim=True)
        # Raw controller statistics are sample-wise and bounded. In particular,
        # avoid BatchNorm here: training uses mini-batches while testing uses
        # one image, so running statistics can shift the stopping threshold.
        entropy = (entropy / 0.6931471805599453).clamp(0.0, 1.0)
        prev_entropy = (
            prev_entropy / 0.6931471805599453
        ).clamp(0.0, 1.0)
        entropy_change = (prev_entropy - entropy).clamp(-1.0, 1.0)
        entropy_change_state = torch.sign(entropy_change) * torch.sqrt(
            entropy_change.abs()
        )
        area_ratio = pred_prob.flatten(1).mean(dim=1, keepdim=True)
        iter_ratio = pred_prob.new_full(
            (pred_prob.size(0), 1), float(iteration) / float(max_iterations)
        )

        # Include localized prediction variation and confidence evolution:
        # mean-only changes dilute small remote-sensing objects. The state
        # stays 10-dimensional and is detached from the saliency network.
        dynamic_state = torch.cat(
            (
                torch.sqrt(d_fb.clamp_min(0.0)),
                torch.sqrt(d_pred_std.clamp_min(0.0)),
                entropy_change_state,
                cross_level_difference,
                torch.sqrt(d_pred.clamp_min(0.0)),
                torch.sqrt(entropy),
                area_ratio
            ),
            dim=1
        )
        dynamic_state = self._normalize_dynamic_state(dynamic_state)
        state = torch.cat((dynamic_state, iter_ratio), dim=1)
        hidden = self.state_encoder(state)
        continue_logit = self.continue_head(hidden)
        gain_pred = self.gain_head(hidden)
        return {
            'continue_logit': continue_logit,
            'continue_prob': torch.sigmoid(continue_logit),
            'gain_pred': gain_pred,
            'd_fb': d_fb,
            'cross_level_diff': cross_level_difference,
            'd_pred': d_pred,
            'd_pred_std': d_pred_std,
            'entropy': entropy,
            'entropy_change': entropy_change,
            'area_ratio': area_ratio,
            'iter_ratio': iter_ratio
        }


class AFINet(nn.Module):
    def __init__(self, channel=32, min_feedback_cycles=2, max_feedback_cycles=4,
                 default_feedback_cycles=2):
        super(AFINet, self).__init__()
        if min_feedback_cycles < 1 or max_feedback_cycles <= min_feedback_cycles:
            raise ValueError(
                "feedback cycles must satisfy "
                "1 <= min_feedback_cycles < max_feedback_cycles"
            )
        if not min_feedback_cycles <= default_feedback_cycles <= max_feedback_cycles:
            raise ValueError(
                "default_feedback_cycles must lie within the configured range"
            )

        self.min_feedback_cycles = int(min_feedback_cycles)
        self.max_feedback_cycles = int(max_feedback_cycles)
        self.default_feedback_cycles = int(default_feedback_cycles)
        # Backbone model
        self.encoder = mobilenetv3_large()
        self.encoder.load_state_dict(torch.load('./model/mobilenetv3-large-1cd25616.pth'), strict=False)

        self.Translayer1 = Reduction(16, channel)
        self.Translayer2 = Reduction(24, channel)
        self.Translayer3 = Reduction(40, channel)
        self.Translayer4 = Reduction(112, channel)
        self.Translayer5 = Reduction(960, channel)

        self.msmf1 = MSMF(channel)
        self.msmf2 = MSMF(channel)
        self.msmf3 = MSMF(channel)
        self.msmf4 = MSMF(channel)
        self.msmf5 = MSMF(channel)

        self.safr1 = SAFR(channel)
        self.safr2 = SAFR2(channel)
        self.safr3 = SAFR(channel)
        self.safr4 = SAFR(channel)
        self.safr5 = SAFR(channel)

        self.upsample21 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.upsample22 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.upsample23 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.upsample24 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.compress1 = BasicConv2d(channel * 2, channel, 1)
        self.compress2 = BasicConv2d(channel * 2, channel, 1)
        self.compress3 = BasicConv2d(channel * 2, channel, 1)
        self.compress4 = BasicConv2d(channel * 2, channel, 1)

        self.s_conv1 = nn.Conv2d(channel, 1, 3, padding=1)
        self.s_conv2 = nn.Conv2d(channel, 1, 3, padding=1)
        self.s_conv3 = nn.Conv2d(channel, 1, 3, padding=1)
        self.s_conv4 = nn.Conv2d(channel, 1, 3, padding=1)
        self.s_conv5 = nn.Conv2d(channel, 1, 3, padding=1)

        self.iter_controller = AdaptiveIterController(
            num_high_levels=3,
            num_decisions=self.max_feedback_cycles - self.min_feedback_cycles
        )
        self.sigmoid = nn.Sigmoid()

    def _normalize_feedback_cycles(self, feedback_cycles, batch_size, device):
        if isinstance(feedback_cycles, int):
            feedback_cycles = torch.full((batch_size,), feedback_cycles, device=device, dtype=torch.long)
        elif not torch.is_tensor(feedback_cycles):
            feedback_cycles = torch.tensor(feedback_cycles, device=device, dtype=torch.long)
        else:
            feedback_cycles = feedback_cycles.to(device=device, dtype=torch.long)

        if feedback_cycles.dim() == 0:
            feedback_cycles = feedback_cycles.view(1).repeat(batch_size)

        feedback_cycles = feedback_cycles.view(-1)
        if feedback_cycles.size(0) == 1 and batch_size > 1:
            feedback_cycles = feedback_cycles.repeat(batch_size)
        if feedback_cycles.size(0) != batch_size:
            raise ValueError("feedback_cycles must have one value per image in the batch")

        return feedback_cycles.clamp(self.min_feedback_cycles, self.max_feedback_cycles)

    @staticmethod
    def _masked_update(old_feature, new_feature, active_mask):
        if old_feature is None:
            return new_feature
        # Smooth decoder feature states only; stopped samples remain unchanged.
        refined_feature = old_feature + 0.5 * (new_feature - old_feature)
        return refined_feature * active_mask + old_feature * (1.0 - active_mask)

    def _feedback_iteration(self, s2, s3, s4, x5_msmf, fb_sa):
        if fb_sa is not None:
            x5_safr, a5 = self.safr5(
                x5_msmf, fb_sa, return_attention=True
            )
        else:
            x5_safr, a5 = self.safr5(
                x5_msmf, return_attention=True
            )

        x4_1 = torch.cat((s4, self.upsample24(x5_safr)), 1)
        x4_1 = self.compress4(x4_1)
        x4_msmf = self.msmf4(x4_1)
        if fb_sa is not None:
            x4_safr, a4 = self.safr4(
                x4_msmf, fb_sa, return_attention=True
            )
        else:
            x4_safr, a4 = self.safr4(
                x4_msmf, return_attention=True
            )

        x3_1 = torch.cat((s3, self.upsample23(x4_safr)), 1)
        x3_1 = self.compress3(x3_1)
        x3_msmf = self.msmf3(x3_1)
        if fb_sa is not None:
            x3_safr, a3 = self.safr3(
                x3_msmf, fb_sa, return_attention=True
            )
        else:
            x3_safr, a3 = self.safr3(
                x3_msmf, return_attention=True
            )

        x2_1 = torch.cat((s2, self.upsample22(x3_safr)), 1)
        x2_1 = self.compress2(x2_1)
        x2_msmf = self.msmf2(x2_1)
        x2_safr, fb_sa = self.safr2(x2_msmf)

        high_attentions = (a5, a4, a3)
        return x2_safr, x3_safr, x4_safr, x5_safr, fb_sa, high_attentions

    def _decode_main(self, s1, x2_safr):
        x1_1 = torch.cat((s1, self.upsample21(x2_safr)), 1)
        x1_1 = self.compress1(x1_1)
        x1_msmf = self.msmf1(x1_1)
        x1_safr = self.safr1(x1_msmf)
        return self.s_conv1(x1_safr)

    def forward(self, x, feedback_cycles=None, use_adaptive_iter=False,
                stop_threshold=0.5, return_info=False):
        if not 0.0 <= stop_threshold <= 1.0:
            raise ValueError("stop_threshold must lie in [0, 1]")

        size = x.size()[2:]
        f1, f2, f3, f4, f5 = self.encoder(x)

        s1 = self.Translayer1(f1)
        s2 = self.Translayer2(f2)
        s3 = self.Translayer3(f3)
        s4 = self.Translayer4(f4)
        s5 = self.Translayer5(f5)

        # Round 1 is the stable baseline and is always executed.
        fb_sa = None
        x5_msmf = self.msmf5(s5)
        (
            x2_safr, x3_safr, x4_safr, x5_safr, fb_sa, _
        ) = self._feedback_iteration(s2, s3, s4, x5_msmf, fb_sa)

        first_main_logit = self._decode_main(s1, x2_safr)
        current_prediction = first_main_logit

        if use_adaptive_iter:
            fixed_iter_counts = None
        else:
            if feedback_cycles is None:
                feedback_cycles = self.default_feedback_cycles
            fixed_iter_counts = self._normalize_feedback_cycles(
                feedback_cycles, x.size(0), x.device
            )

        collect_round_logits = self.training and return_info
        round_logits = []
        if collect_round_logits:
            round_logits.append(F.interpolate(
                first_main_logit, size=size,
                mode='bilinear', align_corners=True
            ))

        controller_steps = []
        iter_counts = torch.ones(
            x.size(0), dtype=torch.long, device=x.device
        )
        active = torch.ones(x.size(0), dtype=torch.bool, device=x.device)

        for iteration in range(2, self.max_feedback_cycles + 1):
            if use_adaptive_iter:
                # Training always executes all rounds so that GT gains for the
                # next round are available. Only evaluation performs early exit.
                if self.training:
                    active = torch.ones_like(active)
            else:
                active = iteration <= fixed_iter_counts

            if not torch.any(active).item():
                break

            active_mask = active.to(dtype=s2.dtype, device=s2.device).view(-1, 1, 1, 1)
            prev_fb_attention = fb_sa
            prev_prediction = current_prediction
            (
                new_x2, new_x3, new_x4, new_x5, new_fb_sa,
                high_attentions
            ) = self._feedback_iteration(s2, s3, s4, x5_msmf, fb_sa)

            x2_safr = self._masked_update(x2_safr, new_x2, active_mask)
            x3_safr = self._masked_update(x3_safr, new_x3, active_mask)
            x4_safr = self._masked_update(x4_safr, new_x4, active_mask)
            x5_safr = self._masked_update(x5_safr, new_x5, active_mask)
            # Pass SAFR2 logits directly to the next round for active samples.
            fb_sa = torch.where(active.view(-1, 1, 1, 1), new_fb_sa, fb_sa)

            current_prediction = self._decode_main(s1, x2_safr)
            iter_counts = torch.where(
                active, torch.full_like(iter_counts, iteration), iter_counts
            )

            if collect_round_logits:
                round_logits.append(F.interpolate(
                    current_prediction, size=size,
                    mode='bilinear', align_corners=True
                ))

            should_decide = (
                use_adaptive_iter
                and iteration >= self.min_feedback_cycles
                and iteration < self.max_feedback_cycles
            )
            if should_decide:
                step_info = self.iter_controller(
                    fb_attention=fb_sa,
                    prev_fb_attention=prev_fb_attention,
                    high_attentions=high_attentions,
                    prediction=current_prediction,
                    prev_prediction=prev_prediction,
                    iteration=iteration,
                    max_iterations=self.max_feedback_cycles,
                    decision_index=iteration - self.min_feedback_cycles
                )
                step_info['active_mask'] = active.detach().clone()
                controller_steps.append(step_info)
                if not self.training:
                    continue_mask = (
                        step_info['continue_prob'].view(-1) >= stop_threshold
                    )
                    active = active & continue_mask

        if collect_round_logits:
            sal_out = round_logits[-1]
        else:
            sal_out = F.interpolate(
                current_prediction, size=size, mode='bilinear', align_corners=True
            )

        x2_out = self.s_conv2(x2_safr)
        x3_out = self.s_conv3(x3_safr)
        x4_out = self.s_conv4(x4_safr)
        x5_out = self.s_conv5(x5_safr)

        x2_out = F.interpolate(x2_out, size=size, mode='bilinear', align_corners=True)
        x3_out = F.interpolate(x3_out, size=size, mode='bilinear', align_corners=True)
        x4_out = F.interpolate(x4_out, size=size, mode='bilinear', align_corners=True)
        x5_out = F.interpolate(x5_out, size=size, mode='bilinear', align_corners=True)

        outputs = (
            sal_out, self.sigmoid(sal_out),
            x2_out, self.sigmoid(x2_out),
            x3_out, self.sigmoid(x3_out),
            x4_out, self.sigmoid(x4_out),
            x5_out, self.sigmoid(x5_out)
        )

        if return_info:
            def collect_step_value(key):
                return tuple(step[key] for step in controller_steps)

            iter_info = {
                'iter_counts': iter_counts,
                'iteration_count': iter_counts,
                'continue_logit': collect_step_value('continue_logit'),
                'continue_prob': collect_step_value('continue_prob'),
                'gain_pred': collect_step_value('gain_pred'),
                'd_fb': collect_step_value('d_fb'),
                'cross_level_diff': collect_step_value('cross_level_diff'),
                'd_pred': collect_step_value('d_pred'),
                'd_pred_std': collect_step_value('d_pred_std'),
                'entropy': collect_step_value('entropy'),
                'entropy_change': collect_step_value('entropy_change'),
                'area_ratio': collect_step_value('area_ratio'),
                'iter_ratio': collect_step_value('iter_ratio'),
                'controller_active_mask': collect_step_value('active_mask'),
                'round_logits': tuple(round_logits)
            }
            return outputs, iter_info

        return outputs
