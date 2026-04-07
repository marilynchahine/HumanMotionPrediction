#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluate import main
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Pose World Model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--save_dir', type=str, required=True, help='Directory containing checkpoints for training curve')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory for results')
    
    args = parser.parse_args()
    main(args.checkpoint, args.save_dir, args.output_dir)