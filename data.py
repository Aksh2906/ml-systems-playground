import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_mnist_loader(batch_size=64, train=True):
    """
    Downloads MNIST, applies basic tensor transformation, 
    and returns a DataLoader.
    """
    # Define transformation to convert images to tensors
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Optional: Normalize with MNIST mean/std (0.1307, 0.3081)
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load the MNIST dataset
    dataset = datasets.MNIST(
        root='./data', 
        train=train, 
        download=True, 
        transform=transform
    )

    # Return the DataLoader
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True
    )
    
    return loader

if __name__ == "__main__":
    # Small test to verify the loader works
    test_loader = get_mnist_loader(batch_size=64)
    images, labels = next(iter(test_loader))
    
    print(f"Batch images shape: {images.shape}")  # Expected: [64, 1, 28, 28]
    print(f"Batch labels shape: {labels.shape}")  # Expected: [64]
    print("Data successfully loaded!")
