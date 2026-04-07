#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from train import Trainer
import argparse

def main():
    parser = argparse.ArgumentParser(description='Train Pose World Model')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    trainer = Trainer()
    
    trainer.train(
        save_dir = args.save_dir,
        num_epochs = args.num_epochs,
        lr = args.lr,
        train_batch_size = args.batch_size,
        checkpoint_path = args.resume
    )

if __name__ == "__main__":
    main()