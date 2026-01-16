import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# define the NN architecture for Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, encoding_dim):
        super(Autoencoder, self).__init__()
        ## encoder ##
        # linear layer (784 -> encoding_dim)
        self.fc1 = nn.Linear(28 * 28, encoding_dim)
        
        ## decoder ##
        # linear layer (encoding_dim -> input size)
        self.fc2 = nn.Linear(encoding_dim, 28 * 28)
        

    def forward(self, x):
        # add layer, with relu activation function
        x = F.relu(self.fc1(x))
        # output layer (sigmoid for scaling from 0 to 1)
        x = F.sigmoid(self.fc2(x))
        return x

class vae_model(nn.Module):
    def __init__(self, input_dim, hidden_dim, latentvar_dim, num_layers):
        super(vae_model, self).__init__()

        enc_layers = [nn.Linear(input_dim, hidden_dim[0]), nn.ReLU()]
        # encoder
        for ii in range(1, num_layers):
            if ii == num_layers-1:
                enc_layers += [nn.Linear(hidden_dim[ii-1], hidden_dim[ii])]
            else:
                enc_layers += [nn.Linear(hidden_dim[ii-1], hidden_dim[ii]), nn.ReLU()]

        self.encoder_net = nn.Sequential(*enc_layers)

        # mean hidden
        self.m_hidden = nn.Linear(hidden_dim[num_layers-1], latentvar_dim)

        # variance hidden
        self.var_hidden = nn.Linear(hidden_dim[num_layers-1], latentvar_dim)

        # latent
        self.latent = nn.Linear(latentvar_dim, hidden_dim[num_layers-1])

        # decoder
        dec_layers = []
        for jj in reversed (range(1, num_layers)):
            if jj == num_layers-1:
                dec_layers += [nn.Linear(hidden_dim[jj], hidden_dim[jj-1]), nn.ReLU()]
            else:
                dec_layers += [nn.Linear(hidden_dim[jj], hidden_dim[jj-1]), nn.ReLU()]
        
        dec_layers += [nn.Linear(hidden_dim[0], input_dim), nn.Sigmoid()]

        self.decoder_net = nn.Sequential(*dec_layers)        

    def reparametrization(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)

        return mu + eps * std, eps
    
    def forward_pass(self, x):
        x = self.encoder_net(x)

        # Compute mean and log variance
        mu = self.m_hidden(x)
        logvar = self.var_hidden(x)

        # Reparametrization trick
        x, eps = self.reparametrization(mu, logvar)
        x = self.latent(x)
        x = self.decoder_net(x)

        # Return the reconstructed output, mean, log variance, and epsilon
        return x, mu, logvar, eps

    def generation(self, x):
        x = self.latent(x)
        x = self.decoder_net(x)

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