import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class vae_model(nn.Module):
    def __init__(self, input_dim, hidden_dim, latentvar_dim):
        super(vae_model, self).__init__()

        # encoder
        self.encode1 = nn.Linear(input_dim, hidden_dim*2)
        self.encode2 = nn.Linear(hidden_dim*2, hidden_dim*2)
        self.encode3 = nn.Linear(hidden_dim*2, hidden_dim)

        # mean_hidden
        self.m_hidden = nn.Linear(hidden_dim, latentvar_dim)

        # variance hidden
        self.var_hidden = nn.Linear(hidden_dim, latentvar_dim)

        # latent
        self.latent = nn.Linear(latentvar_dim, hidden_dim)

        # decoder
        self.decode1 = nn.Linear(hidden_dim, hidden_dim*2)
        self.decode2 = nn.Linear(hidden_dim*2, hidden_dim*2)
        self.decode3 = nn.Linear(hidden_dim*2, input_dim)

    def reparametrization(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)

        return mu + eps * std, eps
    
    def forward_pass(self, x):
        x = self.encode1(x)
        x = self.encode2(x)
        x = F.leaky_relu(self.encode3(x))

        # Compute mean and log variance
        mu = self.m_hidden(x)
        logvar = self.var_hidden(x)

        # Reparametrization trick
        x, eps = self.reparametrization(mu, logvar)
        x = F.leaky_relu(self.latent(x))
        x = self.decode1(x)
        x = self.decode2(x)
        x = F.sigmoid(self.decode3(x))

        # Return the reconstructed output, mean, log variance, and epsilon
        return x, mu, logvar, eps

    def forward_pass_for_mseloss(self, x):
        x = self.encode1(x)
        x = self.encode2(x)
        x = F.leaky_relu(self.encode3(x))

        # Compute mean and log variance
        mu = self.m_hidden(x)
        logvar = self.var_hidden(x)

        # Reparametrization trick
        x, eps = self.reparametrization(mu, logvar)
        x = F.leaky_relu(self.latent(x))
        x = self.decode1(x)
        x = self.decode2(x)
        x = F.sigmoid(self.decode3(x))

        # Return the reconstructed output, mean, log variance, and epsilon
        return x, mu, logvar, eps
    

    def generation(self, x):
        x = F.leaky_relu(self.latent(x))
        x = self.decode1(x)
        x = self.decode2(x)
        x = F.sigmoid(self.decode3(x))

        return x
    
    def generation_for_mseloss(self, x):
        x = F.leaky_relu(self.latent(x))
        x = self.decode1(x)
        x = self.decode2(x)
        x = F.sigmoid(self.decode3(x))

        return x
    
def weights_init_normal(m):

    '''Takes in a module and initializes all linear layers with weights sampled from a normal distribution'''

    classname = m.__class__.__name__
    # for every Linear layer in a model
    if classname.find('Linear') != -1:
        n = m.in_features
        y = 1.0/np.sqrt(n)
    # m.weight.data sampled from a normal distribution
        m.weight.data.normal_(0.0, y)
    # m.bias.data sampled from a normal distribution
        m.bias.data.normal_(0.0, y)


class vae_model_ss(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, latentvar_dim):
        super(vae_model_ss, self).__init__()

        # encoder
        self.encode1 = nn.Linear(input_dim, hidden_dim*2)
        self.encode2 = nn.Linear(hidden_dim*2, hidden_dim*2)
        self.encode3 = nn.Linear(hidden_dim*2, hidden_dim)

        # mean_hidden
        self.m_hidden = nn.Linear(hidden_dim, latentvar_dim)

        # variance hidden
        self.var_hidden = nn.Linear(hidden_dim, latentvar_dim)

        # latent
        self.latent = nn.Linear(latentvar_dim, hidden_dim)

        # decoder
        self.decode1 = nn.Linear(hidden_dim, hidden_dim*2)
        self.decode2 = nn.Linear(hidden_dim*2, hidden_dim*2)
        self.decode3 = nn.Linear(hidden_dim*2, input_dim)

    def reparametrization(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std, eps
    
    def forward_pass(self, x):
        x = self.encode1(x)
        x = self.encode2(x)
        x = F.leaky_relu(self.encode3(x))

        # Compute mean and log variance
        mu = self.m_hidden(x)
        logvar = self.var_hidden(x)

        # Reparametrization trick
        x, eps = self.reparametrization(mu, logvar)
        x = F.leaky_relu(self.latent(x))
        x = self.decode1(x)
        x = self.decode2(x)
        x = F.sigmoid(self.decode3(x))

        # Return the reconstructed output, mean, log variance, and epsilon
        return x, mu, logvar, eps

    def generation(self, x):
        x = F.leaky_relu(self.latent(x))
        x = self.decode1(x)
        x = self.decode2(x)
        x = F.sigmoid(self.decode3(x))

        return x      