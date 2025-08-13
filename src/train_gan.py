import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image

# Create output folders
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/samples", exist_ok=True)

# Generator
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(100, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.ReLU(True),
            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

# Discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def train_gan():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    dataset = datasets.MNIST("data", train=True, download=True, transform=transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = Generator().to(device)
    D = Discriminator().to(device)
    
    criterion = nn.BCELoss()
    optimizer_G = optim.Adam(G.parameters(), lr=0.0002)
    optimizer_D = optim.Adam(D.parameters(), lr=0.0002)
    
    for epoch in range(1, 6):
        for i, (imgs, _) in enumerate(dataloader):
            batch_size = imgs.size(0)
            
            real_imgs = imgs.view(batch_size, -1).to(device)
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)
            
            # Train Discriminator
            optimizer_D.zero_grad()
            outputs = D(real_imgs)
            d_loss_real = criterion(outputs, real_labels)
            z = torch.randn(batch_size, 100).to(device)
            fake_imgs = G(z)
            outputs = D(fake_imgs.detach())
            d_loss_fake = criterion(outputs, fake_labels)
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # Train Generator
            optimizer_G.zero_grad()
            outputs = D(fake_imgs)
            g_loss = criterion(outputs, real_labels)
            g_loss.backward()
            optimizer_G.step()
        
        print(f"Epoch {epoch} - D loss: {d_loss.item():.4f}, G loss: {g_loss.item():.4f}")
        
        # Save generated samples
        save_image(fake_imgs.view(batch_size, 1, 28, 28),
                   f"outputs/samples/epoch_{epoch}.png", normalize=True)
        
        # Save models
        torch.save(G.state_dict(), f"outputs/models/generator_epoch{epoch}.pth")
        torch.save(D.state_dict(), f"outputs/models/discriminator_epoch{epoch}.pth")

if __name__ == "__main__":
    train_gan()
