"""Fine-tune and compare models on time blocks from the supplied recording."""

import argparse
from pathlib import Path
from shutil import copy2

import torch
from ultralytics import YOLO

from train_model import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', default='yolo26n.pt')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=36)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)

    batch = 8
    model = YOLO(args.base)
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                batch=batch, nbs=batch, device=args.device, workers=0, seed=12, patience=12,
                optimizer='AdamW', lr0=0.0015, warmup_epochs=0.0, project=str(args.out),
                name='training', close_mosaic=8, mosaic=0.5, scale=0.35, translate=0.08,
                plots=False, verbose=False)
    best = Path(model.trainer.best)
    weights = args.out / 'best.pt'
    copy2(best, weights)
    copy2(best.parent.parent / 'results.csv', args.out / 'training.csv')
    compare(args.data, weights, args.base, args.out, 0.25, args.imgsz, args.device)


if __name__ == '__main__':
    main()
