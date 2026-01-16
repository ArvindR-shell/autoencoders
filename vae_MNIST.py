import torch
import numpy as np
from torchvision import datasets
import torchvision.transforms as transforms

import matplotlib.pyplot as plt

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from sklearn.preprocessing import MinMaxScaler
from modelfuncs import vae_model, weights_init_normal

import torchvision.utils as utils

# convert data to torch.floattensor
transform = transforms.ToTensor()

# load the training and test datasets
mnist_train = datasets.MNIST(root='data', train=True, download=True, transform=transform)
mnist_test = datasets.MNIST(root='data', train=False, download=True, transform=transform)

# create training and test dataloaders
# number of subprocesses to use for data loading
num_workers = 0
# number of samples per batch to load
batch_size = 32

# prepare data loaders
train_loader = torch.utils.data.DataLoader(mnist_train, batch_size=batch_size, num_workers=num_workers)
test_loader = torch.utils.data.DataLoader(mnist_test, batch_size=batch_size, num_workers=num_workers)

'''
DATA VISUALIZATION
'''
# obtain one batch of training images
dataiter = iter(train_loader)
images, labels = next(dataiter)
images = images.numpy()

# get one image from the batch
img = np.squeeze(images[0])

fig = plt.figure(figsize = (5,5)) 
ax = fig.add_subplot(111)
ax.imshow(img, cmap='gray')

# Stack first 32 images into a tensor [32, 1, 28, 28]
imgs = torch.stack([mnist_train[i][0] for i in range(32)], dim=0)

grid = utils.make_grid(imgs, nrow=8, padding=2) # 8 columns, 4 rows
plt.figure(figsize=(10, 5))
plt.imshow(grid.permute(1, 2, 0), cmap="gray") # convert CHW to HWC
plt.axis("off")
plt.show()

# Defining loss function
def vae_loss_fun(recon_x, x, mu, logvar):
    beta=1
    BCE = F.binary_cross_entropy(recon_x, x, reduction = 'sum')
    KLD = -0.5*torch.sum(1 + logvar - torch.square(mu) - torch.exp(logvar))
    return BCE + beta*KLD

# hyperparameters and optimizer
lr = 0.001
n_epochs = 50
latentvar_dim = 32

n_input = 28*28

model = vae_model(input_dim=n_input, hidden_dim=[512], latentvar_dim=latentvar_dim, num_layers=1)
model.apply(weights_init_normal)
optimizer = optim.Adam(model.parameters(), lr=lr)

'''
TRAINING
'''

for epoch in range(1, n_epochs+1):
    # monitor training loss
    train_loss = 0
    for data in train_loader:
        # _ stands for labels
        images, _ = data
        # flatten images
        images = images.view(images.size(0), -1)
        # clear gradients of all optimized variables
        optimizer.zero_grad()
        # forward pass: compute predicted outputs by passing input data
        recon_x, mu, logvar, eps = model.forward_pass(images)
        # loss calculation
        loss = vae_loss_fun(recon_x, images, mu, logvar)
        # backward pass: compute gradient of loss function wrt model parameters
        loss.backward()
        # perform single optimization step
        optimizer.step()
        # update running training loss
        train_loss += loss.item()
        
    train_loss = train_loss/len(train_loader)
    print('Epoch: {} \tTraining Loss: {:.6f}'.format(epoch, train_loss))

# supervised VAE predictions
model.eval()
noise_x = torch.randn(32, 1, 1, latentvar_dim)
reconstructed_x_list = []

with torch.no_grad():
    # forward pass: compute predicted outputs by passing input data
    recon_x = model.generation(noise_x)

gen_imgs = torch.zeros(recon_x.shape[0], 1, 28, 28)
for ii in range(0, recon_x.shape[0]):
    gen_imgs[ii][0] = recon_x[ii][0].reshape(28, 28)

'''
OUTPUT VISUALIZATION
'''
grid = utils.make_grid(gen_imgs, nrow=8, padding=2) # 8 columns, 4 rows
plt.figure(figsize=(10, 5))
plt.imshow(grid.permute(1, 2, 0), cmap="gray") # convert CHW to HWC
plt.axis("off")
plt.show()