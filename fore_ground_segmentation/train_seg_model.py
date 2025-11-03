import os
import re
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import json
from typing import List, Tuple, Dict
from sklearn.model_selection import train_test_split

# Import your model (assuming the model code is in swin_umamba.py)
from swin_umamba import SwinUMamba


class VideoSegmentationDataset(Dataset):
    """Dataset for video frame segmentation"""

    def __init__(self, video_frame_pairs: List[Tuple[str, str, int]], transform=None, num_classes: int = 2):
        self.data = video_frame_pairs
        self.transform = transform
        self.num_classes = int(num_classes)

    def __len__(self):
        return len(self.data)

    def _remap_mask(self, mask_np: np.ndarray) -> np.ndarray:
        # Ensure uint8
        mask_np = mask_np.astype(np.uint8)

        if self.num_classes == 2:
            # Binary: anything >0 becomes 1
            mask_np = (mask_np > 0).astype(np.uint8)
            return mask_np

        # Multi-class: compress unique values to 0..K-1
        uniq = np.unique(mask_np)
        # Remove a common "ignore" value (255) if present. We'll handle ignore separately if needed.
        # Comment the next line if you do NOT want to drop 255:
        uniq = uniq[uniq != 255]

        K = len(uniq)
        if K == 0:
            raise ValueError("Mask appears empty after removing ignore labels.")
        if K > self.num_classes:
            raise ValueError(f"Found {K} distinct mask labels {uniq.tolist()} > num_classes={self.num_classes}")

        lut = {int(v): i for i, v in enumerate(sorted(uniq.tolist()))}
        remapped = np.zeros_like(mask_np, dtype=np.uint8)
        for v in uniq:
            remapped[mask_np == v] = lut[int(v)]
        # Any leftover values (e.g., 255) set to 0 (or choose an ignore index strategy below)
        remapped[~np.isin(mask_np, uniq)] = 0
        return remapped

    def __getitem__(self, idx):
        video_path, mask_dir, frame_idx = self.data[idx]

        # Load frame
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"Could not read frame {frame_idx} from {video_path}")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Load mask
        mask_path = os.path.join(mask_dir, f"{frame_idx:07d}.png")
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read mask at {mask_path}")

        # Remap BEFORE transforms to keep labels consistent under flips/resize (Albumentations keeps nearest for masks)
        mask = self._remap_mask(mask)

        # Apply transforms (jointly)
        if self.transform:
            augmented = self.transform(image=frame, mask=mask)
            frame = augmented['image']
            mask = augmented['mask']

        # Final dtypes/shapes for CE
        mask = torch.as_tensor(mask, dtype=torch.long)
        return frame, mask

def collect_dataset(
    seg_masks_root: str = "/home/zmao16/dataset/seg_masks",
    videos_root: str = "/home/zmao16/dataset/videos",
    stride: int = 10
) -> Dict[str, List[Tuple[str, str, int]]]:
    """
    Collect all video–mask pairs and organize by video serial (e.g., E01_f01),
    optionally sampling frames with a given stride to reduce dataset size.

    Args:
        seg_masks_root: Root directory containing segmentation mask folders.
        videos_root: Root directory containing corresponding videos.
        stride: Sampling stride (1 = use every frame, 5 = every 5th frame, etc.)

    Returns:
        Dictionary mapping video_serial -> list of (video_path, mask_dir, frame_idx)
    """
    data_by_serial = {}

    for mask_dir_name in os.listdir(seg_masks_root):
        mask_dir_path = os.path.join(seg_masks_root, mask_dir_name)
        if not os.path.isdir(mask_dir_path):
            continue

        # Expected folder format: E01_f01_right
        parts = mask_dir_name.rsplit('_', 1)
        if len(parts) != 2:
            print(f"Warning: Skipping {mask_dir_name} (unexpected format)")
            continue

        video_serial, view = parts
        video_path = os.path.join(videos_root, video_serial, f"{view}.mp4")

        if not os.path.exists(video_path):
            print(f"Warning: Video not found at {video_path}")
            continue

        # List all mask PNGs
        mask_files = sorted([f for f in os.listdir(mask_dir_path) if f.endswith(".png")])
        frame_indices = [int(f.replace(".png", "")) for f in mask_files]

        # Apply stride sampling
        if stride > 1:
            frame_indices = frame_indices[::stride]

        # Add to dataset dictionary
        if video_serial not in data_by_serial:
            data_by_serial[video_serial] = []

        for frame_idx in frame_indices:
            data_by_serial[video_serial].append((video_path, mask_dir_path, frame_idx))

    total_frames = sum(len(v) for v in data_by_serial.values())
    print(f"Collected {len(data_by_serial)} videos, total {total_frames} frames (stride={stride})")

    return data_by_serial


def _save_val_overlays_from_batch(images, masks, logits, save_dir, saved_so_far, save_limit, epoch):
    """images: [B,3,H,W] normalized; masks: [B,H,W]; logits: [B,C,h,w]"""
    if saved_so_far >= save_limit:
        return saved_so_far

    # logits -> mask size
    if logits.shape[-2:] != masks.shape[-2:]:
        logits = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)

    preds = torch.argmax(logits, dim=1)  # [B,H,W]
    B = images.size(0)
    to_save = min(B, save_limit - saved_so_far)

    os.makedirs(save_dir, exist_ok=True)
    for b in range(to_save):
        img_np   = images[b].detach().cpu().numpy()          # CHW, normalized
        pred_np  = preds[b].detach().cpu().numpy().astype(np.uint8)
        mask_np  = masks[b].detach().cpu().numpy().astype(np.uint8)

        overlay = create_overlay(img_np, pred_np, mask_np)   # your function
        fn = f"val_ep{epoch:03d}_idx{saved_so_far + b:05d}.png"
        cv2.imwrite(os.path.join(save_dir, fn), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return saved_so_far + to_save


def split_dataset(
    data_by_serial: Dict[str, List[Tuple[str, str, int]]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[List, List, List]:
    """
    Split dataset by video serial into train/val/test sets
    
    Returns:
        train_data, val_data, test_data (lists of video-mask-frame tuples)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    # Get all video serials
    serials = sorted(list(data_by_serial.keys()))
    
    # Split serials
    train_serials, temp_serials = train_test_split(
        serials, train_size=train_ratio, random_state=random_seed
    )
    
    val_size = val_ratio / (val_ratio + test_ratio)
    val_serials, test_serials = train_test_split(
        temp_serials, train_size=val_size, random_state=random_seed
    )
    
    # Collect data for each split
    train_data = []
    for serial in train_serials:
        train_data.extend(data_by_serial[serial])
    
    val_data = []
    for serial in val_serials:
        val_data.extend(data_by_serial[serial])
    
    test_data = []
    for serial in test_serials:
        test_data.extend(data_by_serial[serial])
    
    print(f"Dataset split:")
    print(f"  Train: {len(train_serials)} videos, {len(train_data)} frames")
    print(f"  Val:   {len(val_serials)} videos, {len(val_data)} frames")
    print(f"  Test:  {len(test_serials)} videos, {len(test_data)} frames")
    
    return train_data, val_data, test_data


def get_transforms(img_size: Tuple[int, int] = (256, 256), is_train: bool = True):
    """Get augmentation transforms"""
    if is_train:
        return A.Compose([
            A.Resize(img_size[0], img_size[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size[0], img_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""
    def __init__(self, smooth=1.0, ignore_index: int | None = None):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        # Ensure spatial match: upsample logits to target size
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)

        pred = F.softmax(pred, dim=1)  # [B,C,H,W]
        if self.ignore_index is not None:
            valid = (target != self.ignore_index)
            target = target.clone()
            target[~valid] = 0  # temp class for ignored pixels

        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()

        if self.ignore_index is not None:
            valid = valid.unsqueeze(1).float()
            pred = pred * valid
            target_one_hot = target_one_hot * valid

        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Combination of Cross Entropy and Dice Loss"""
    def __init__(self, ce_weight=0.5, dice_weight=0.5, ignore_index: int | None = None):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index if ignore_index is not None else -100)
        self.dice_loss = DiceLoss(ignore_index=ignore_index)

    def forward(self, pred, target):
        # Ensure spatial match: upsample logits to target size
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode="bilinear", align_corners=False)

        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return self.ce_weight * ce + self.dice_weight * dice


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        
        if scaler:  # Mixed precision training
            with torch.cuda.amp.autocast():
                outputs = model(images)
                if isinstance(outputs, list):  # Deep supervision
                    loss = sum([criterion(out, masks) for out in outputs]) / len(outputs)
                else:
                    loss = criterion(outputs, masks)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if isinstance(outputs, list):
                loss = sum([criterion(out, masks) for out in outputs]) / len(outputs)
            else:
                loss = criterion(outputs, masks)
            
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device, epoch: int | None = None,
             save_overlays: bool = False, overlay_dir: str | None = None,
             overlay_limit_per_epoch: int = 24):
    """Validate the model + (optional) save overlays."""
    model.eval()
    total_loss = 0
    saved = 0
    if save_overlays and overlay_dir and epoch is not None:
        ep_dir = os.path.join(overlay_dir, f"epoch_{epoch:03d}")
    else:
        ep_dir = None

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for images, masks in pbar:
            images = images.to(device)
            masks  = masks.to(device)

            outputs = model(images)
            logits  = outputs[0] if isinstance(outputs, list) else outputs
            loss    = criterion(logits, masks)  # your CombinedLoss upsamples internally (we also upsample above for overlays)
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            # save overlays
            if ep_dir is not None and saved < overlay_limit_per_epoch:
                saved = _save_val_overlays_from_batch(
                    images, masks, logits, ep_dir, saved, overlay_limit_per_epoch, epoch
                )

    return total_loss / len(dataloader)


def create_overlay(image, pred_mask, true_mask=None, alpha=0.5):
    """Create visualization overlay"""
    # Denormalize image
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image * std[:, None, None] + mean[:, None, None]
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8).transpose(1, 2, 0)
    
    # Create colored masks
    pred_colored = np.zeros_like(image)
    pred_colored[pred_mask > 0] = [255, 0, 0]  # Red for prediction
    
    overlay = cv2.addWeighted(image, 1 - alpha, pred_colored, alpha, 0)
    
    if true_mask is not None:
        true_colored = np.zeros_like(image)
        true_colored[true_mask > 0] = [0, 255, 0]  # Green for ground truth
        overlay = cv2.addWeighted(overlay, 0.7, true_colored, 0.3, 0)
    
    return overlay


def generate_test_overlays(model, test_data, output_dir, device, img_size=(256, 256), num_samples=50):
    """Generate overlay visualizations for test set"""
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    transform = get_transforms(img_size, is_train=False)
    
    # Sample random test images
    sample_indices = np.random.choice(len(test_data), min(num_samples, len(test_data)), replace=False)
    
    with torch.no_grad():
        for i, idx in enumerate(tqdm(sample_indices, desc="Generating overlays")):
            video_path, mask_dir, frame_idx = test_data[idx]
            
            # Load frame and mask
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            cap.release()
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask_path = os.path.join(mask_dir, f"{frame_idx:07d}.png")
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Transform
            augmented   = transform(image=frame, mask=mask)
            frame_tensor = augmented['image'].unsqueeze(0).to(device)
            mask_resized = augmented['mask']                     # <- use this

            # Predict
            output = model(frame_tensor)
            if isinstance(output, list):
                output = output[0]
            pred_mask = torch.argmax(output, dim=1).cpu().numpy()[0]  # [H,W] (likely 256x256)

            # Create overlay (pass the resized mask)
            frame_np = frame_tensor.cpu().numpy()[0]  # CHW, normalized
            overlay = create_overlay(frame_np, pred_mask, mask_resized)

            # Save
            video_name = os.path.basename(os.path.dirname(video_path))
            view_name = os.path.basename(video_path).replace('.mp4', '')
            save_path = os.path.join(output_dir, f"{video_name}_{view_name}_frame{frame_idx}.png")
            cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    print(f"Saved {len(sample_indices)} overlay images to {output_dir}")


def main():
    # Configuration
    config = {
        'seg_masks_root': '/home/zmao16/dataset/seg_masks',
        'videos_root': '/home/zmao16/dataset/videos',
        'output_dir': './outputs',
        'img_size': (256, 256),
        'batch_size': 8,
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'num_classes': 2,  # Adjust based on your dataset
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'use_pretrain': True,
        'deep_supervision': True,
        'mixed_precision': True,
        'save_val_overlays': True,
        'val_overlay_dir': os.path.join('./outputs', 'val_overlays'),
        'val_overlay_limit': 24,   # images per epoch
    }
    
    # Create output directory
    os.makedirs(config['output_dir'], exist_ok=True)
    
    # Save config
    with open(os.path.join(config['output_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    # Collect and split dataset
    print("Collecting dataset...")
    data_by_serial = collect_dataset(config['seg_masks_root'], config['videos_root'])
    train_data, val_data, test_data = split_dataset(data_by_serial)
    
    # Create datasets and dataloaders
    train_dataset = VideoSegmentationDataset(train_data, get_transforms(config['img_size'], is_train=True))
    val_dataset = VideoSegmentationDataset(val_data, get_transforms(config['img_size'], is_train=False))
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)
    
    # Create model
    print("Creating model...")
    model = SwinUMamba(
        in_chans=3,
        out_chans=config['num_classes'],
        feat_size=[64, 128, 256, 512, 1024],  # <-- 5 entries (indices 0..4)
        deep_supervision=config['deep_supervision'],
        hidden_size=1024,                      # <-- matches VSSM bottleneck
    )
    
    # Load pretrained weights if available
    if config['use_pretrain']:
        try:
            from swin_umamba import load_pretrained_ckpt
            model = load_pretrained_ckpt(model)
            print("Loaded pretrained weights")
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")
    
    model = model.to(config['device'])
    
    # Loss and optimizer
    criterion = CombinedLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['num_epochs'])
    
    scaler = torch.cuda.amp.GradScaler() if config['mixed_precision'] else None
    
    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    '''
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, config['device'], scaler)
        val_loss = validate(
            model, val_loader, criterion, config['device'],
            epoch=epoch+1,
            save_overlays=config.get('save_val_overlays', False),
            overlay_dir=config.get('val_overlay_dir'),
            overlay_limit_per_epoch=config.get('val_overlay_limit', 24),
        )
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(config['output_dir'], 'best_model.pth'))
            print(f"Saved best model (val_loss: {val_loss:.4f})")
        
        scheduler.step()
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(config['output_dir'], f'checkpoint_epoch{epoch+1}.pth'))
    
    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(config['output_dir'], 'training_curves.png'))
    '''
    # Load best model and generate test overlays
    print("\nGenerating test set overlays...")
    checkpoint = torch.load(os.path.join(config['output_dir'], 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    overlay_dir = os.path.join(config['output_dir'], 'test_overlays')
    generate_test_overlays(model, test_data, overlay_dir, config['device'], config['img_size'])
    
    print("Training completed!")


if __name__ == '__main__':
    main()