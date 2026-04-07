import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from model import PoseWorld


class DatasetLoader(Dataset):
    def __init__(self, data_path, split='train'):
        super().__init__()
        self.X = np.load(os.path.join(data_path, split, 'X.npy'))
        self.Y = np.load(os.path.join(data_path, split, 'Y.npy'))


class Trainer(nn.Module):
    def __init__(self, input_dim = 51, latent_dim = 128, pred_len = 10):
        super().__init__()

        self.pose_world = PoseWorld(input_dim, latent_dim, pred_len)

    def train(
            self, 
            save_dir,
            data_path,
            num_epochs = 10,
            optimizer = torch.optim.Adam,
            lr = 1e-3,
            train_batch_size = 64,
            test_batch_size = 64,
            test_every_n_epochs = 1,
            save_every_n_epochs = 1,
            checkpoint_path = None,
            ):
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('Using device:', device)
        print()
        
        # Load datasets
        train_dataset = DatasetLoader(data_path, 'train')
        val_dataset = DatasetLoader(data_path, 'val')
        test_dataset = DatasetLoader(data_path, 'test')
        
        train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=test_batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)
        
        self.pose_world.to(device)
        optimizer = optimizer(self.pose_world.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # resume from checkpoint if provided
        start_epoch = 0
        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path)
            self.pose_world.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            print(f"Resumed from checkpoint at epoch {start_epoch}")
        
        for epoch in range(start_epoch, num_epochs):
            self.pose_world.train()
            train_loss = 0.0
            
            for batch_idx, (x, y) in enumerate(train_loader):
                x, y = x.to(device), y.to(device)
                
                optimizer.zero_grad()
                pred = self.pose_world(x)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
            
            avg_train_loss = train_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{num_epochs}, Average Train Loss: {avg_train_loss:.4f}")
            
            # validation
            if (epoch + 1) % test_every_n_epochs == 0:
                self.pose_world.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for x, y in val_loader:
                        x, y = x.to(device), y.to(device)
                        pred = self.pose_world(x)
                        loss = criterion(pred, y)
                        val_loss += loss.item()
                
                avg_val_loss = val_loss / len(val_loader)
                print(f"Epoch {epoch+1}/{num_epochs}, Average Val Loss: {avg_val_loss:.4f}")
            
            # save checkpoint
            if (epoch + 1) % save_every_n_epochs == 0:
                os.makedirs(save_dir, exist_ok=True)
                checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.pose_world.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                }, checkpoint_path)
                print(f"Saved checkpoint to {checkpoint_path}")
        
        print("Training completed!")