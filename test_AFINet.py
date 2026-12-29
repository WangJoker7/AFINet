import argparse
import os
import time

import imageio
import numpy as np
import torch
import torch.nn.functional as F

from model.AFINet import AFINet
from utils.data import test_dataset


@torch.no_grad()
def predict(model, dataset, testsize, device):
    image_root = f'./dataset/{dataset}/test-images/'
    gt_root = f'./dataset/{dataset}/test-labels/'
    test_loader = test_dataset(image_root, gt_root, testsize)
    if not test_loader.size:
        raise ValueError(f'No test images found in {image_root}')

    save_path = f'./results/AFINet-{dataset}/'
    os.makedirs(save_path, exist_ok=True)
    print(f'Testing {dataset} with adaptive feedback')

    time_sum = 0.0
    iter_sum = 0
    iter_hist = [0, 0, 0]
    for _ in range(test_loader.size):
        image, gt, name = test_loader.load_data()
        image = image.to(device)

        # Time only the forward pass, including adaptive stopping.
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        outputs, iter_info = model(
            image, use_adaptive_iter=True, stop_threshold=0.5, return_info=True
        )
        if device.type == 'cuda':
            torch.cuda.synchronize()
        time_sum += time.perf_counter() - start

        iterations = iter_info['iteration_count'].item()
        iter_sum += iterations
        iter_hist[iterations - 2] += 1

        # Match test.py: resize logits to the label size before sigmoid.
        res = F.interpolate(outputs[0], size=(gt.height, gt.width),
                            mode='bilinear', align_corners=False)
        res = res.sigmoid()[0, 0].cpu().numpy()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        saliency = np.rint(res.astype(np.float64) * 255).astype(np.uint8)
        imageio.imsave(os.path.join(save_path, name), saliency)

    print(f'Average iterations: {iter_sum / test_loader.size:.4f}, hist [2, 3, 4]: {iter_hist}')
    print(f'Forward: {1000 * time_sum / test_loader.size:.2f} ms/image, '
          f'{test_loader.size / time_sum:.2f} FPS')
    print(f'Saliency maps saved to {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Generate saliency maps with AFINet.')
    parser.add_argument('--testsize', type=int, default=352, help='testing image size')
    opt = parser.parse_args()

    model_path = './models/AFINet_ORSI-4199.pth'
    test_datasets = ['ORSI-4199']  # ORSI-4199, ORSSD, EORSSD
    if not os.path.isfile(model_path):
        local_path = os.path.join('./models/AFINet', os.path.basename(model_path))
        if os.path.isfile(local_path):
            model_path = local_path

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AFINet(min_feedback_cycles=2, max_feedback_cycles=4)
    print(f'Loading {model_path}')
    model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=True)
    if not model.iter_controller.state_norm_ready.item():
        raise RuntimeError(f'{model_path} has no calibrated Controller. Use a Controller-stage checkpoint.')
    model.to(device)
    model.eval()

    for dataset in test_datasets:
        predict(model, dataset, opt.testsize, device)


if __name__ == '__main__':
    main()
