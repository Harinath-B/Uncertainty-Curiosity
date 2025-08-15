import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np
from constants import *
import logging

logger = logging.getLogger('model')
logger.setLevel(logging.DEBUG)


_BNN_DEVICE = None

def set_bnn_device(device):
    global _BNN_DEVICE
    _BNN_DEVICE = device

def forward_bnn_model(phi_s1, a, phi_s2=None):
    device = _BNN_DEVICE if _BNN_DEVICE is not None else phi_s1.device
    
    
    phi_s1 = phi_s1.to(device)
    a = a.to(device)
    if phi_s2 is not None:
        phi_s2 = phi_s2.to(device)

    fc1_weight = pyro.sample(
        "fc1_weight",
        dist.Normal(
            torch.zeros(256, 292, device=device), 
            torch.ones(256, 292, device=device) * 0.1
        ).to_event(2)
    )

    fc1_bias = pyro.sample(
        "fc1_bias",
        dist.Normal(
            torch.zeros(256, device=device), 
            torch.ones(256, device=device) * 0.1
        ).to_event(1)
    )

    fc2_mu_weight = pyro.sample(
        "fc2_mu_weight",
        dist.Normal(
            torch.zeros(288, 256, device=device), 
            torch.ones(288, 256, device=device) * 0.1
        ).to_event(2)
    )

    fc2_mu_bias = pyro.sample(
        "fc2_mu_bias",
        dist.Normal(
            torch.zeros(288, device=device), 
            torch.ones(288, device=device) * 0.1
        ).to_event(1)
    )

    fc2_logvar_weight = pyro.sample(
        "fc2_logvar_weight",
        dist.Normal(
            torch.zeros(288, 256, device=device), 
            torch.ones(288, 256, device=device) * 0.1
        ).to_event(2)
    )

    fc2_logvar_bias = pyro.sample(
        "fc2_logvar_bias",
        dist.Normal(
            torch.zeros(288, device=device), 
            torch.ones(288, device=device) * 0.1
        ).to_event(1)
    )

    x = torch.matmul(torch.cat([phi_s1, a], dim=1), fc1_weight.transpose(-1, -2)) + fc1_bias
    x = F.elu(x)
    mu = torch.matmul(x, fc2_mu_weight.transpose(-1, -2)) + fc2_mu_bias
    logvar = torch.matmul(x, fc2_logvar_weight.transpose(-1, -2)) + fc2_logvar_bias
    logvar = torch.clamp(logvar, min=-10, max=10)

    
    mu = pyro.deterministic("mu", mu)
    logvar = pyro.deterministic("logvar", logvar)

    
    if phi_s2 is not None:
        sigma = torch.exp(0.5 * logvar)
        with pyro.plate("data", phi_s1.shape[0]):
            pyro.sample("obs", dist.Normal(mu, sigma).to_event(1), obs=phi_s2)

    return mu, logvar


def forward_bnn_guide(phi_s1, a, phi_s2=None):
    device = _BNN_DEVICE if _BNN_DEVICE is not None else phi_s1.device
    
    
    fc1_weight_mu = pyro.param("fc1_weight_mu", torch.randn(256, 292, device=device) * 0.01)
    fc1_weight_sigma = pyro.param("fc1_weight_sigma", torch.ones(256, 292, device=device) * 0.1, 
                                constraint=dist.constraints.positive)
    
    fc1_bias_mu = pyro.param("fc1_bias_mu", torch.randn(256, device=device) * 0.01)
    fc1_bias_sigma = pyro.param("fc1_bias_sigma", torch.ones(256, device=device) * 0.1,
                              constraint=dist.constraints.positive)
    
    fc2_mu_weight_mu = pyro.param("fc2_mu_weight_mu", torch.randn(288, 256, device=device) * 0.01)
    fc2_mu_weight_sigma = pyro.param("fc2_mu_weight_sigma", torch.ones(288, 256, device=device) * 0.1,
                                   constraint=dist.constraints.positive)
    
    fc2_mu_bias_mu = pyro.param("fc2_mu_bias_mu", torch.randn(288, device=device) * 0.01)
    fc2_mu_bias_sigma = pyro.param("fc2_mu_bias_sigma", torch.ones(288, device=device) * 0.1,
                                 constraint=dist.constraints.positive)
    
    fc2_logvar_weight_mu = pyro.param("fc2_logvar_weight_mu", torch.randn(288, 256, device=device) * 0.01)
    fc2_logvar_weight_sigma = pyro.param("fc2_logvar_weight_sigma", torch.ones(288, 256, device=device) * 0.1,
                                       constraint=dist.constraints.positive)
    
    fc2_logvar_bias_mu = pyro.param("fc2_logvar_bias_mu", torch.randn(288, device=device) * 0.01)
    fc2_logvar_bias_sigma = pyro.param("fc2_logvar_bias_sigma", torch.ones(288, device=device) * 0.1,
                                     constraint=dist.constraints.positive)

    
    pyro.sample("fc1_weight", dist.Normal(fc1_weight_mu, fc1_weight_sigma).to_event(2))
    pyro.sample("fc1_bias", dist.Normal(fc1_bias_mu, fc1_bias_sigma).to_event(1))
    pyro.sample("fc2_mu_weight", dist.Normal(fc2_mu_weight_mu, fc2_mu_weight_sigma).to_event(2))
    pyro.sample("fc2_mu_bias", dist.Normal(fc2_mu_bias_mu, fc2_mu_bias_sigma).to_event(1))
    pyro.sample("fc2_logvar_weight", dist.Normal(fc2_logvar_weight_mu, fc2_logvar_weight_sigma).to_event(2))
    pyro.sample("fc2_logvar_bias", dist.Normal(fc2_logvar_bias_mu, fc2_logvar_bias_sigma).to_event(1))


class StateEncoder(nn.Module):
    def __init__(self, obs_dim=9):
        super(StateEncoder, self).__init__()
        self.fc1 = nn.Linear(obs_dim, 128)
        self.fc2 = nn.Linear(128, 288)

    def forward(self, x):
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        return x


class InverseModel(nn.Module):
    def __init__(self, discrete_actions=3, param_dims=3):
        super(InverseModel, self).__init__()
        self.fc1 = nn.Linear(288 * 2, 256)
        self.fc_discrete = nn.Linear(256, discrete_actions)
        self.fc_params = nn.Linear(256, param_dims)

    def forward(self, phi_s1, phi_s2):
        x = torch.cat([phi_s1, phi_s2], dim=1)
        x = F.elu(self.fc1(x))
        discrete_logits = self.fc_discrete(x)
        params = self.fc_params(x)
        return discrete_logits, params


class ForwardModel(nn.Module):
    def __init__(self, action_dim=4):
        super(ForwardModel, self).__init__()
        self.fc1 = nn.Linear(288 + action_dim, 256)
        self.fc2 = nn.Linear(256, 288)

    def forward(self, phi_s1, a):
        x = torch.cat([phi_s1, a], dim=1)
        x = F.elu(self.fc1(x))
        return self.fc2(x)


class ForwardBNN(nn.Module):
    def __init__(self, action_dim=4):
        super(ForwardBNN, self).__init__()
        self.fc1 = nn.Linear(288 + action_dim, 256)
        self.fc2_mu = nn.Linear(256, 288)
        self.fc2_logvar = nn.Linear(256, 288)

    def forward(self, phi_s1, a):
        x = torch.cat([phi_s1, a], dim=1)
        x = F.elu(self.fc1(x))
        mu = self.fc2_mu(x)
        logvar = self.fc2_logvar(x)
        return mu, logvar


class StateActionPredictor(nn.Module):
    def __init__(self, logger, device=None):
        super(StateActionPredictor, self).__init__()
        self.logger = logger or logging.getLogger("global")
        self.encoder = StateEncoder()
        self.inverse = InverseModel()
        self.forward_model = ForwardModel()
        self.forward_bnn = ForwardBNN()
        self.method = 'bnn-icm'
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device if isinstance(device, torch.device) else torch.device(device)
        
        self.to(self.device)
        self._setup_bnn()

    def _setup_bnn(self):
        set_bnn_device(self.device)
    
        pyro.clear_param_store()
        self.svi = SVI(
            forward_bnn_model, 
            forward_bnn_guide, 
            Adam({"lr": LEARNING_RATE}), 
            loss=Trace_ELBO()
        )

        dummy_phi_s1 = torch.randn(1, 288, device=self.device)
        dummy_a = torch.randn(1, 4, device=self.device)
        dummy_phi_s2 = torch.randn(1, 288, device=self.device)
        forward_bnn_guide(dummy_phi_s1, dummy_a, dummy_phi_s2)

    def set_method(self, method):
        self.method = method

    def forward(self, s1, s2, asample):
        
        s1 = s1.to(self.device)
        s2 = s2.to(self.device)
        asample = asample.to(self.device)
        
        phi_s1 = self.encoder(s1)
        phi_s2 = self.encoder(s2)
    
        discrete_logits, params_pred = self.inverse(phi_s1, phi_s2)
        discrete_target = asample[:, 0].long()
        params_target = asample[:, 1:]
        inv_loss = F.cross_entropy(discrete_logits, discrete_target) + F.mse_loss(params_pred, params_target)
    
        if self.method == 'bnn-icm':
            return inv_loss, phi_s1.detach(), asample.detach(), phi_s2.detach()
        else:
            pred_phi_s2 = self.forward_model(phi_s1, asample)
            forward_loss = F.mse_loss(pred_phi_s2, phi_s2)
            return inv_loss, phi_s1.detach(), asample.detach(), phi_s2.detach(), forward_loss

    def pred_bonus(self, s1, s2, asample):
        s1 = s1.to(self.device)
        s2 = s2.to(self.device)
        asample = asample.to(self.device)
        
        with torch.no_grad():
            phi_s1 = self.encoder(s1)
            phi_s2 = self.encoder(s2)

            if self.method == 'icm':
                pred_phi_s2 = self.forward_model(phi_s1, asample)
                return 0.5 * F.mse_loss(pred_phi_s2, phi_s2, reduction='mean').item() * ETA
            else:
                try:
                    set_bnn_device(self.device)
                    
                    predictive = pyro.infer.Predictive(   
                        forward_bnn_model, 
                        guide=forward_bnn_guide, 
                        num_samples=10
                    )
                    predictions = predictive(phi_s1, asample)
                    logvar_samples = predictions['logvar']  
                    epistemic_uncertainty = torch.var(logvar_samples, dim=0).mean().item()
                    
                    return epistemic_uncertainty * ETA
                    
                except Exception as e:
                    self.logger.warning(f"BNN prediction bonus failed: {e}, using fallback")
                    
                    pred_phi_s2 = self.forward_model(phi_s1, asample)
                    return 0.1 * F.mse_loss(pred_phi_s2, phi_s2, reduction='mean').item() * ETA