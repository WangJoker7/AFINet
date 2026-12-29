import argparse
import os
from datetime import datetime

import torch
import torch.nn.functional as F

import pytorch_fm
import pytorch_iou
from model.AFINet import AFINet
from utils.data import get_loader


MAIN_EPOCHS = 40
CONTROLLER_EPOCHS = 20
total_epochs = MAIN_EPOCHS + CONTROLLER_EPOCHS
MIN_ITER, MAX_ITER = 2, 4
CONTINUE_TEMPERATURE = 0.005
size_rates = (0.75, 1.0, 1.25)

CE = torch.nn.BCEWithLogitsLoss()
IOU = pytorch_iou.IOU(size_average=True)
floss = pytorch_fm.FLoss()


def parse_args():
    parser = argparse.ArgumentParser(description='Train AFINet and its iteration Controller.')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=8, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training image size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='learning rate decay factor')
    parser.add_argument('--decay_epoch', type=int, default=30, help='decay interval in epochs')
    parser.add_argument('--trainset', type=str, default='ORSI-4199', help='training dataset')
    parser.add_argument('--gain_margin', type=float, default=0.002, help='minimum useful absolute loss reduction')
    opt = parser.parse_args()
    if opt.gain_margin <= 0.0:
        parser.error('gain_margin must be positive.')
    return opt


def ensure_new_training_run(directory, checkpoint_prefix):
    """Prevent checkpoints from different runs being silently mixed."""
    if not os.path.isdir(directory):
        return
    existing = [
        filename for filename in os.listdir(directory)
        if filename.startswith(checkpoint_prefix) and filename[len(checkpoint_prefix):].isdigit()
    ]
    if existing:
        raise RuntimeError(
            f'Found {len(existing)} existing checkpoint(s) matching '
            f'{checkpoint_prefix}<epoch> in {directory}. '
            'Move or rename those files before starting a new run.'
        )


def per_sample_controller_loss(logits, targets):
    """Per-sample BCE + IoU + F loss used for detached gain targets."""
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, reduction='none'
    ).flatten(1).mean(dim=1)

    probs_flat = probs.flatten(1)
    targets_flat = targets.flatten(1)
    intersection = (probs_flat * targets_flat).sum(dim=1)
    pred_sum = probs_flat.sum(dim=1)
    target_sum = targets_flat.sum(dim=1)

    union = pred_sum + target_sum - intersection
    iou_loss = 1.0 - intersection / union.clamp_min(1e-8)
    fmeasure = (
        1.3 * intersection
        / (0.3 * target_sum + pred_sum).clamp_min(1e-8)
    )
    return bce + iou_loss + (1.0 - fmeasure)


def balanced_soft_bce_with_logits(logits, targets):
    """Balance soft continue/stop mass for the round-2 selection."""
    positive_mass = targets.sum().detach().clamp_min(1e-6)
    negative_targets = 1.0 - targets
    negative_mass = negative_targets.sum().detach().clamp_min(1e-6)
    positive_loss = -(targets * F.logsigmoid(logits)).sum() / positive_mass
    negative_loss = -(negative_targets * F.logsigmoid(-logits)).sum() / negative_mass
    return 0.5 * (positive_loss + negative_loss)


def controller_losses(iter_info, gts, gain_margin):
    """Supervise round 2 on all samples and round 3 on reachable samples."""
    round_logits = iter_info['round_logits']
    continue_logits = iter_info['continue_logit']
    gain_predictions = iter_info['gain_pred']

    if len(round_logits) != MAX_ITER:
        raise RuntimeError('adaptive training must produce all max_iter predictions')
    expected_decisions = MAX_ITER - MIN_ITER
    if (len(continue_logits) != expected_decisions
            or len(gain_predictions) != expected_decisions):
        raise RuntimeError('unexpected number of adaptive controller decisions')
    if expected_decisions != 2:
        raise RuntimeError('sequential supervision expects two decisions')

    with torch.no_grad():
        round_losses = [
            per_sample_controller_loss(logits, gts)
            for logits in round_logits[MIN_ITER - 1:]
        ]
        # Round 2 may continue through round 3 to the best remaining result.
        best_future_loss = torch.minimum(round_losses[1], round_losses[2])
        gain2 = (round_losses[0] - best_future_loss).detach().unsqueeze(1)
        gain3 = (round_losses[1] - round_losses[2]).detach().unsqueeze(1)
        gain_targets = (gain2, gain3)
        continue_targets = tuple(
            torch.sigmoid((gain - gain_margin) / CONTINUE_TEMPERATURE)
            for gain in gain_targets
        )
        reachable_mask = gain2.view(-1) > gain_margin

    loss_ctrl2 = balanced_soft_bce_with_logits(
        continue_logits[0], continue_targets[0]
    )
    loss_gain2 = F.smooth_l1_loss(gain_predictions[0], gain_targets[0], beta=0.01)
    if torch.any(reachable_mask):
        loss_ctrl3 = F.binary_cross_entropy_with_logits(
            continue_logits[1].view(-1)[reachable_mask],
            continue_targets[1].view(-1)[reachable_mask]
        )
        loss_gain3 = F.smooth_l1_loss(
            gain_predictions[1].view(-1)[reachable_mask],
            gain_targets[1].view(-1)[reachable_mask], beta=0.01
        )
    else:
        # Keep a valid graph without reducing an empty tensor to NaN.
        loss_ctrl3 = continue_logits[1].sum() * 0.0
        loss_gain3 = gain_predictions[1].sum() * 0.0

    loss_ctrl = 0.5 * (loss_ctrl2 + loss_ctrl3)
    loss_gain = 0.5 * (loss_gain2 + loss_gain3)
    return loss_ctrl, loss_gain, continue_targets


def controller_iteration_histogram(continue_values):
    """Simulate sequential stopping; training itself still runs four rounds."""
    continue2, continue3 = (
        value.detach().view(-1) >= 0.5 for value in continue_values
    )
    return [
        int((~continue2).sum().item()),
        int((continue2 & ~continue3).sum().item()),
        int((continue2 & continue3).sum().item())
    ]


def configure_training_stage(model, controller_phase):
    """Train saliency first, then freeze it and train only the Controller."""
    for name, parameter in model.named_parameters():
        is_controller = name.startswith('iter_controller.')
        parameter.requires_grad_(is_controller if controller_phase else not is_controller)

    # AFINet itself must remain in training mode so adaptive training executes
    # all four rounds and exposes the round logits used by Future Gain.
    model.train()
    if controller_phase:
        for name, module in model.named_children():
            if name != 'iter_controller':
                module.eval()
        model.iter_controller.train()
    else:
        model.iter_controller.eval()
    model.iter_controller.collect_state_stats = False
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def calibrate_controller_states(train_loader, model):
    """Fix Controller input scales after freezing the saliency network."""
    if not model.training or any(
            module.training for module in model.modules()
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)):
        raise RuntimeError('controller calibration requires training mode with frozen BN')

    # Reuse training data at its original size; include every image exactly once.
    calibration_loader = torch.utils.data.DataLoader(
        train_loader.dataset, batch_size=train_loader.batch_size,
        shuffle=False, num_workers=0, pin_memory=train_loader.pin_memory,
        drop_last=False
    )
    device = next(model.parameters()).device
    model.iter_controller.begin_state_calibration()
    try:
        for images, _ in calibration_loader:
            model(images.to(device), use_adaptive_iter=True)
        model.iter_controller.finish_state_calibration()
    finally:
        model.iter_controller.collect_state_stats = False
    print('Controller state calibration complete; statistics are fixed.')


def train(train_loader, model, optimizer, epoch, opt):
    controller_phase = epoch > MAIN_EPOCHS
    device = next(model.parameters()).device
    total_step = len(train_loader)
    configure_training_stage(model, controller_phase)
    if controller_phase and epoch == MAIN_EPOCHS + 1:
        calibrate_controller_states(train_loader, model)
    elif controller_phase and not model.iter_controller.state_norm_ready.item():
        raise RuntimeError(
            'Controller state statistics are not ready. Calibration must '
            'run when the Controller stage starts at epoch {}.'.format(
                MAIN_EPOCHS + 1
            )
        )
    stage_name = 'controller' if controller_phase else 'saliency'
    loss_name = 'ControllerLoss' if controller_phase else 'SalLoss'
    epoch_rates = (1.0,) if controller_phase else size_rates

    predicted_iter_hist = [0, 0, 0]
    target_iter_hist = [0, 0, 0]

    for i, (base_images, base_gts) in enumerate(train_loader, start=1):
        base_images = base_images.to(device)
        base_gts = base_gts.to(device)
        for rate in epoch_rates:
            optimizer.zero_grad()
            images, gts = base_images, base_gts
            if rate != 1:
                trainsize = int(round(opt.trainsize * rate / 32) * 32)
                images = F.interpolate(
                    images, size=(trainsize, trainsize), mode='bilinear',
                    align_corners=True
                )
                gts = F.interpolate(
                    gts, size=(trainsize, trainsize), mode='bilinear',
                    align_corners=True
                )

            if controller_phase:
                _, iter_info = model(
                    images, use_adaptive_iter=True, return_info=True
                )
                loss_ctrl, loss_gain, continue_targets = controller_losses(
                    iter_info, gts, opt.gain_margin
                )
                loss = loss_ctrl + loss_gain
            else:
                outputs = model(images, feedback_cycles=MAX_ITER, use_adaptive_iter=False)
                # The final round returns five (logits, probability) pairs.
                loss = sum(
                    CE(logits, gts) + IOU(probs, gts) + floss(probs, gts)
                    for logits, probs in zip(outputs[::2], outputs[1::2])
                )

            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), opt.clip)
            optimizer.step()

            if controller_phase:
                batch_predicted_hist = controller_iteration_histogram(
                    iter_info['continue_prob']
                )
                batch_target_hist = controller_iteration_histogram(
                    continue_targets
                )
                for index in range(3):
                    predicted_iter_hist[index] += batch_predicted_hist[index]
                    target_iter_hist[index] += batch_target_hist[index]

        if i % 20 == 0 or i == total_step:
            print(
                f'{datetime.now()} Epoch [{epoch:03d}/{total_epochs:03d}], Stage: {stage_name}, '
                f'Step [{i:04d}/{total_step:04d}], {loss_name}: {loss.item():.4f}'
            )

    if controller_phase:
        print(
            'Controller simulated hist [2, 3, 4]: target={}, predicted={} '
            '(training still runs 4 rounds)'.format(
                target_iter_hist, predicted_iter_hist
            )
        )


def main():
    opt = parse_args()
    save_path = os.path.join('models', 'AFINet')
    checkpoint_prefix = f'AFINet_{opt.trainset}.pth.'
    ensure_new_training_run(save_path, checkpoint_prefix)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AFINet(min_feedback_cycles=MIN_ITER, max_feedback_cycles=MAX_ITER).to(device)
    saliency_params = [
        param for name, param in model.named_parameters()
        if not name.startswith('iter_controller.')
    ]
    optimizer = torch.optim.Adam(saliency_params, opt.lr)
    train_loader = get_loader(
        f'./dataset/{opt.trainset}/train-images/', f'./dataset/{opt.trainset}/train-labels/',
        batchsize=opt.batchsize, trainsize=opt.trainsize
    )
    print(
        f'Dataset: {opt.trainset}, main epochs: 1-{MAIN_EPOCHS}, '
        f'Controller epochs: {MAIN_EPOCHS + 1}-{total_epochs}'
    )

    for epoch in range(1, total_epochs + 1):
        if epoch <= MAIN_EPOCHS:
            lr = opt.lr * opt.decay_rate ** (epoch // opt.decay_epoch)
            for group in optimizer.param_groups:
                group['lr'] = lr
            print(f'Learning rate: {lr}')
        elif epoch == MAIN_EPOCHS + 1:
            optimizer = torch.optim.Adam(model.iter_controller.parameters(), opt.lr)
            print(f'Freezing the epoch-{MAIN_EPOCHS} main network, Controller learning rate: {opt.lr}')

        train(train_loader, model, optimizer, epoch, opt)

        # Save the main network baseline and all Controller checkpoints.
        if epoch >= MAIN_EPOCHS:
            os.makedirs(save_path, exist_ok=True)
            checkpoint_path = os.path.join(save_path, f'{checkpoint_prefix}{epoch}')
            torch.save(model.state_dict(), checkpoint_path)
            print(f'Saved checkpoint: {checkpoint_path}')


if __name__ == '__main__':
    main()
