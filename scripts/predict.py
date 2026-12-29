"""Classifies one or more iris images as live or attack."""
import argparse

import torch

from irispad.circle_detector import IrisCropper
from irispad.dataset import read_gray, to_input
from irispad.model import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--circle-weights", required=True)
    p.add_argument("--threshold", type=float, default=0.5, help="attack if the probability is above this")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cropper = load_checkpoint(a.checkpoint, device), IrisCropper(a.circle_weights)
    for path in a.images:
        x = to_input(cropper.crop_batch([read_gray(path)])[0]).unsqueeze(0).to(device)
        with torch.inference_mode():
            prob = model(x).softmax(1)[0, 1].item()
        print(f"{path}\t{'ATTACK' if prob > a.threshold else 'LIVE'}\tattack probability {prob:.4f}")


if __name__ == "__main__":
    main()
