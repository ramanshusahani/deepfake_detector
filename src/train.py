import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Picks the best available hardware device: cuda, then mps, then cpu
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Checks that the data folder has valid train/ and val/ real/fake subfolders
def validate_data_folders(data_dir):
    for split in ["train", "val"]:
        for label in ["real", "fake"]:
            folder = data_dir / split / label
            if not folder.is_dir():
                print(f"Error: Missing expected folder '{folder}'.")
                return False
    return True


# Builds image transforms (simple augmentation for train, clean resize for val)
def get_transforms(is_train):
    if is_train:
        return transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# Limits a dataset to at most max_per_class images from each class
def limit_images_per_class(dataset, max_per_class, seed=42):
    rng = random.Random(seed)
    selected_indices = []

    for class_idx in set(dataset.targets):
        # Collect all indices belonging to this class
        class_indices = [i for i, y in enumerate(dataset.targets) if y == class_idx]
        rng.shuffle(class_indices)
        selected_indices.extend(class_indices[:max_per_class])

    return Subset(dataset, selected_indices)


# Creates train and val DataLoaders from an ImageFolder directory
def create_dataloaders(data_dir, batch_size, max_images, device):
    try:
        train_ds = datasets.ImageFolder(data_dir / "train", transform=get_transforms(True))
        val_ds = datasets.ImageFolder(data_dir / "val", transform=get_transforms(False))
    except Exception as error:
        print(f"Error loading images from '{data_dir}': {error}")
        return None, None, None

    class_to_idx = train_ds.class_to_idx
    if max_images is not None and max_images > 0:
        train_ds = limit_images_per_class(train_ds, max_images)

    # Only pin memory when training on an Nvidia CUDA GPU
    use_pin_memory = device == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=use_pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_pin_memory
    )
    return train_loader, val_loader, class_to_idx


# Loads pretrained EfficientNet-B0 and freezes the backbone for warm-up
def build_model(device):
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)

    # Freeze all backbone feature layers for epochs 1-2
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace final classifier layer for 2 classes (fake vs real)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model.to(device)


# Unfreezes the last feature block so it can adapt during later epochs
def unfreeze_last_block(model):
    # Unfreeze the last MBConv stage and top conv layer (features[-2:])
    for param in model.features[-2:].parameters():
        param.requires_grad = True


# Computes ROC-AUC score from binary labels (0/1) and predicted probabilities
def compute_auc(labels, probs):
    labels_arr = np.array(labels)
    probs_arr = np.array(probs)
    pos_scores = probs_arr[labels_arr == 1]
    neg_scores = probs_arr[labels_arr == 0]

    # Return 0.5 if only one class is present in validation data
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5

    total = 0.0
    for pos in pos_scores:
        total += np.sum(neg_scores < pos) + 0.5 * np.sum(neg_scores == pos)
    return float(total / (len(pos_scores) * len(neg_scores)))


# Trains the model for one epoch and returns average training loss
def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        # Use mixed precision ONLY on CUDA
        if device == "cuda":
            with torch.autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


# Evaluates the model on validation data and returns accuracy and ROC-AUC
def evaluate(model, loader, device, fake_idx):
    model.eval()
    correct = 0
    all_labels = []
    all_fake_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1).cpu()

            correct += int((preds == labels).sum().item())
            # Convert labels to 1 for fake, 0 for real so AUC measures fake detection
            binary_labels = [1 if int(y) == fake_idx else 0 for y in labels]
            all_labels.extend(binary_labels)
            all_fake_probs.extend(probs[:, fake_idx].cpu().tolist())

    val_acc = correct / len(loader.dataset)
    val_auc = compute_auc(all_labels, all_fake_probs)
    return val_acc, val_auc


# Saves model weights and training metadata to a checkpoint file
def save_checkpoint(model, class_to_idx, epoch, val_acc, val_auc, save_path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_to_idx": class_to_idx,
        "epoch": epoch,
        "val_acc": val_acc,
        "val_auc": val_auc,
    }
    torch.save(checkpoint, save_path)


# Runs the full training loop with warm-up, unfreezing, and early stopping
def train_model(data_dir, output_dir, epochs, batch_size, max_images):
    device = get_device()
    print(f"Using device: {device}")

    train_loader, val_loader, class_to_idx = create_dataloaders(
        data_dir, batch_size, max_images, device
    )
    if train_loader is None:
        return

    print(f"Class mapping: {class_to_idx}")
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    # Start by training only the classifier head
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    fake_idx = class_to_idx.get("fake", 0)
    best_auc = -1.0
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        start_time = time.time()

        # At epoch 3, unfreeze the last block and switch to a smaller learning rate
        if epoch == 3:
            print("Unfreezing last feature block with smaller learning rate (1e-4)...")
            unfreeze_last_block(model)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.Adam(trainable_params, lr=1e-4)

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_acc, val_auc = evaluate(model, val_loader, device, fake_idx)
        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch}/{epochs} | Time: {elapsed:.1f}s | "
            f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}"
        )

        # Always save latest checkpoint
        save_checkpoint(model, class_to_idx, epoch, val_acc, val_auc, output_dir / "last.pth")

        # Save best checkpoint and check early stopping patience (2 epochs)
        if val_auc > best_auc:
            best_auc = val_auc
            no_improve_epochs = 0
            save_checkpoint(model, class_to_idx, epoch, val_acc, val_auc, output_dir / "best.pth")
            print(f"  -> New best model saved (Val AUC: {best_auc:.4f})")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= 2:
                print(f"Early stopping: Val AUC did not improve for {no_improve_epochs} epochs.")
                break


# Parses command-line arguments and validates input folders
def main():
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNet-B0 for deepfake detection.")
    parser.add_argument("--data_dir", type=str, required=True, help="Folder with train/ and val/ subfolders")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs (default 5)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (default 64)")
    parser.add_argument("--output_dir", type=str, default="models", help="Folder to save checkpoints (default models)")
    parser.add_argument("--max_images", type=int, default=None, help="Max train images per class for quick tests")

    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if not data_dir.is_dir():
        print(f"Error: Data directory '{data_dir}' does not exist.")
        return
    if not validate_data_folders(data_dir):
        return
    if args.epochs < 1 or args.batch_size < 1:
        print("Error: --epochs and --batch_size must be at least 1.")
        return

    train_model(data_dir, output_dir, args.epochs, args.batch_size, args.max_images)


if __name__ == "__main__":
    main()
