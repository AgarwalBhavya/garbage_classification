from src.dataset import get_dataloaders

train_loader, val_loader, class_names = get_dataloaders(
    data_dir="../data_split",
    batch_size=32,
    image_size=224
)

print("Classes:", class_names)

# To verify that the loaders are working, you can iterate through a batch:
for images, labels in train_loader:
    print("Batch of images shape:", images.shape)
    print("Batch of labels shape:", labels.shape)
    break
