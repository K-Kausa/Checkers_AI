import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
import glob
from model.model import FlexibleNN

# Configuration
TRAINING_DATA_DIR = "training_games"
CHECKPOINT_DIR = "model/checkpoints"
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 100
MODEL_TOPOLOGY = [32, 64, 32, 1]  # Must match what is expected in checkers_types.py

# Create checkpoint directory if it doesn't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class CheckersDataset(Dataset):
    def __init__(self, games_dir):
        self.inputs = []
        self.labels = []
        
        print(f"Loading games from {games_dir}...")
        file_pattern = os.path.join(games_dir, "*.pkl")
        files = glob.glob(file_pattern)
        
        if not files:
            print("No training data found! Run gamegenerator.py first.")
            return

        wins_p1 = 0
        wins_p2 = 0
        draws = 0

        for filepath in files:
            try:
                with open(filepath, 'rb') as f:
                    game_data = pickle.load(f)
                
                winner = game_data['winner'] # 1, -1, or 0
                
                # Statistics
                if winner == 1: wins_p1 += 1
                elif winner == -1: wins_p2 += 1
                else: draws += 1

                # We map the game result to the label. 
                # If Player 1 wins, the board state is "good" (+1).
                # If Player 2 wins, the board state is "bad" (-1).
                # Only strictly decisive games are usually used for training simple value networks,
                # but we can include draws as 0.0 or exclude them.
                # Here we include them as 0.
                
                label = float(winner)

                for move in game_data['move_history']:
                    # We extract the 4x8 squeezed board
                    board_4x8 = move['board_before_4x8']
                    
                    # Flatten the 4x8 board into a 1D array of size 32
                    # The FlexibleNN expects a flat vector
                    board_flat = np.array(board_4x8).flatten().astype(np.float32)
                    
                    self.inputs.append(board_flat)
                    self.labels.append(label)
                    
            except Exception as e:
                print(f"Error reading {filepath}: {e}")

        self.inputs = np.array(self.inputs)
        self.labels = np.array(self.labels).reshape(-1, 1) # Shape (N, 1)

        print(f"Data loaded successfully.")
        print(f"Total positions: {len(self.inputs)}")
        print(f"Games stats - P1 Wins: {wins_p1}, P2 Wins: {wins_p2}, Draws: {draws}")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.tensor(self.inputs[idx]), torch.tensor(self.labels[idx], dtype=torch.float32)

def train():
    # 1. Prepare Data
    dataset = CheckersDataset(TRAINING_DATA_DIR)
    
    if len(dataset) == 0:
        return

    # Split into train/val (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Initialize Model
    model = FlexibleNN(MODEL_TOPOLOGY)
    
    # Check if a CPU is available (or MPS for Mac, CUDA for Nvidia)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    
    print(f"Training on device: {device}")
    model.to(device)

    # 3. Loss and Optimizer
    criterion = nn.MSELoss() # Mean Squared Error for regression (value estimation)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print("\nStarting training...")
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")

        # Save checkpoint if it's the best model so far
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
            torch.save(model.state_dict(), save_path)
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
             save_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch+1}.pth")
             torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
             }, save_path)

    print("\nTraining complete.")
    print(f"Best model saved to {os.path.join(CHECKPOINT_DIR, 'best_model.pth')}")

if __name__ == "__main__":
    train()