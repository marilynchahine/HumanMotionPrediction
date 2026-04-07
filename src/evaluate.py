import numpy as np
import torch
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json

from model import PoseWorld
from train import DatasetLoader

def load_model(checkpoint_path, input_dim=51, latent_dim=128, pred_len=10):
    """Load trained model from checkpoint"""
    model = PoseWorld(input_dim, latent_dim, pred_len)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint

def calculate_mpjpe(predictions, targets):
    """
    Calculate Mean Per Joint Position Error (MPJPE)
    predictions: (N, pred_len, 17*3)
    targets: (N, pred_len, 17*3)
    """
    # Reshape to (N, pred_len, 17, 3)
    pred_reshaped = predictions.reshape(predictions.shape[0], predictions.shape[1], 17, 3)
    target_reshaped = targets.reshape(targets.shape[0], targets.shape[1], 17, 3)
    
    # Calculate Euclidean distance for each joint
    joint_errors = torch.sqrt(torch.sum((pred_reshaped - target_reshaped)**2, dim=-1))  # (N, pred_len, 17)
    
    # Average over joints, then over frames, then over samples
    mpjpe = torch.mean(joint_errors)
    return mpjpe.item()

def evaluate_model(model, test_loader, device='cpu'):
    """Evaluate model on test set"""
    model.to(device)
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            
            all_predictions.append(pred.cpu())
            all_targets.append(y.cpu())
    
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    
    mpjpe = calculate_mpjpe(predictions, targets)
    
    return mpjpe, predictions, targets

def plot_training_curve(save_dir, output_dir):
    """Plot training curve from saved checkpoints"""
    checkpoints = [f for f in os.listdir(save_dir) if f.startswith('checkpoint_epoch_')]
    epochs = []
    train_losses = []
    
    for ckpt in sorted(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0])):
        checkpoint_path = os.path.join(save_dir, ckpt)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        epochs.append(checkpoint['epoch'])
        train_losses.append(checkpoint.get('train_loss', 0))
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss (MSE)')
    plt.title('Training Curve')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'training_curve.png'))
    plt.close()

def visualize_pose_comparison(predictions, targets, sample_idx=0, frame_idx=0, output_dir='results'):
    """Visualize predicted vs true pose for a specific sample and frame"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get one sample
    pred_pose = predictions[sample_idx, frame_idx].reshape(17, 3)  # (17, 3)
    true_pose = targets[sample_idx, frame_idx].reshape(17, 3)
    
    fig = plt.figure(figsize=(12, 5))
    
    # Predicted pose
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(pred_pose[:, 0], pred_pose[:, 1], pred_pose[:, 2], c='red', label='Predicted')
    ax1.set_title('Predicted Pose')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.legend()
    
    # True pose
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(true_pose[:, 0], true_pose[:, 1], true_pose[:, 2], c='blue', label='True')
    ax2.set_title('True Pose')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'pose_comparison_sample_{sample_idx}_frame_{frame_idx}.png'))
    plt.close()

def visualize_motion_sequence(predictions, targets, sample_idx=0, output_dir='results'):
    """Visualize predicted vs true motion sequence"""
    os.makedirs(output_dir, exist_ok=True)
    
    pred_seq = predictions[sample_idx].reshape(-1, 17, 3)  # (pred_len, 17, 3)
    true_seq = targets[sample_idx].reshape(-1, 17, 3)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Motion Sequence Comparison - Sample {sample_idx}')
    
    # Plot X, Y, Z coordinates for a few joints
    joints_to_plot = [0, 1, 2]  # pelvis, spine, thorax
    joint_names = ['Pelvis', 'Spine', 'Thorax']
    coords = ['X', 'Y', 'Z']
    
    for i, joint_idx in enumerate(joints_to_plot):
        for coord_idx, coord in enumerate(coords):
            ax = axes[i // 3, coord_idx] if len(joints_to_plot) > 3 else axes[i, coord_idx]
            ax.plot(pred_seq[:, joint_idx, coord_idx], 'r-', label='Predicted', linewidth=2)
            ax.plot(true_seq[:, joint_idx, coord_idx], 'b-', label='True', linewidth=2)
            ax.set_title(f'{joint_names[i]} - {coord}')
            ax.legend()
            ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'motion_sequence_sample_{sample_idx}.png'))
    plt.close()

def main(checkpoint_path, save_dir, output_dir='results'):
    """Main evaluation function"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model, checkpoint = load_model(checkpoint_path)
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    
    # Load test data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
    test_dataset = DatasetLoader(data_path, 'test')
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Evaluate
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mpjpe, predictions, targets = evaluate_model(model, test_loader, device)
    
    print(f"MPJPE: {mpjpe:.4f}")
    
    # Save metrics
    metrics = {
        'mpjpe': mpjpe,
        'epoch': checkpoint['epoch']
    }
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Plot training curve
    plot_training_curve(save_dir, output_dir)
    
    # Visualize some examples
    for sample_idx in [0, 10, 20]:
        visualize_pose_comparison(predictions, targets, sample_idx, 0, output_dir)
        visualize_motion_sequence(predictions, targets, sample_idx, output_dir)
    
    print(f"Evaluation results saved to {output_dir}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Pose World Model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--save_dir', type=str, required=True, help='Directory containing checkpoints for training curve')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory for results')
    
    args = parser.parse_args()
    main(args.checkpoint, args.save_dir, args.output_dir)