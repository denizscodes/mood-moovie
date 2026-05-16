import torch
import torch.nn as nn
import torch.optim as optim
from models import EmotionCNN
from datasets import get_emotion_dataloaders
import os

def train_model(train_dir, val_dir, num_epochs=50, batch_size=64, lr=0.001):
    # Step 1.3: Data Loaders
    train_loader, val_loader = get_emotion_dataloaders(train_dir, val_dir, batch_size=batch_size)
    
    # Check for available devices (CUDA, MPS, or CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"Using device: {device}")
    
    model = EmotionCNN().to(device)
    
    # Step 2.2: Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    
    # Step 2.3: Training Loop
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        train_acc = 100. * correct / total
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        scheduler.step(val_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs}: Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%')
        
        # Step 2.4: Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'emotion_cnn.pth')
            print(f'--> Model saved (Best Acc: {val_acc:.2f}%)')

if __name__ == "__main__":
    TRAIN_PATH = 'data/train'
    VAL_PATH = 'data/test'
    
    if os.path.exists(TRAIN_PATH):
        train_model(TRAIN_PATH, VAL_PATH)
    else:
        print(f"Data not found at {TRAIN_PATH}. Please check folder structure.")
