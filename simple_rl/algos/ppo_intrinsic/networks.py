# NoahRGB 11/2026
#
#
#


import torch
import gymnasium as gym

from simple_rl.nn.nets import build_net, detect_head



class DoraEValueNetwork(torch.nn.Module):
    def __init__(self, architecture, state_dim: tuple, action_space):
        super(DoraEValueNetwork, self).__init__()

        self.value_enc, self.value_enc_output = build_net(architecture["dora_evalue_enc"], input_shape=state_dim)
        self.value_head = torch.nn.Linear(self.value_enc_output[0], action_space.n)
        torch.nn.init.zeros_(self.value_head.weight)
        torch.nn.init.zeros_(self.value_head.bias)

    def get_value(self, inp):
        enc_out = self.value_enc(inp)
        return self.value_head(enc_out)


class RNDTargetNetwork(torch.nn.Module):
    def __init__(self, architecture: dict, state_dim: tuple):
        super(RNDTargetNetwork, self).__init__()

        self.target_enc, self.target_enc_output = build_net(architecture["rnd_target_enc"], input_shape=state_dim)
        self.target_head = torch.nn.Linear(self.target_enc_output[0], 128)

    def forward(self, inp):
        target_enc_out = self.target_enc(inp)
        return self.target_head(target_enc_out)

class RNDPredictorNetwork(torch.nn.Module):
    def __init__(self, architecture: dict, state_dim: tuple):
        super(RNDPredictorNetwork, self).__init__()

        self.predictor_enc, self.predictor_enc_output = build_net(architecture["rnd_predictor_enc"], input_shape=state_dim)
        self.predictor_head = torch.nn.Linear(self.predictor_enc_output[0], 128)

    def forward(self, inp):
        predictor_enc_out = self.predictor_enc(inp)
        return self.predictor_head(predictor_enc_out)

class ICMNetwork(torch.nn.Module):
    def __init__(self, architecture, state_dim: tuple, action_space):
        super(ICMNetwork, self).__init__()
        self.action_space = action_space
        self.icm_enc, self.icm_enc_output = build_net(architecture["icm_enc"], input_shape=state_dim)

        # normalise the features phi so their scale can't drift as the inverse loss trains the encoder,
        # which otherwise makes the forward error track feature drift instead of novelty
        # (no learnable gain/bias, otherwise the inverse loss could rescale them again)
        self.icm_enc = torch.nn.Sequential(self.icm_enc, torch.nn.LayerNorm(self.icm_enc_output[0], elementwise_affine=False))

        self.inv_enc, self.inv_enc_output = build_net(architecture["icm_inv_enc"], input_shape=(self.icm_enc_output[0]*2,)) 
        self.inv_head = detect_head(action_space=action_space, input_size=self.inv_enc_output[0])

        icm_forward_input_size = self.icm_enc_output[0] + (action_space.n if isinstance(action_space, gym.spaces.Discrete) else action_space.shape[0])
        self.forward_enc, self.forward_enc_output = build_net(architecture["icm_forward_enc"], input_shape=(icm_forward_input_size,)) 
        self.forward_head = torch.nn.Linear(self.forward_enc_output[0], self.icm_enc_output[0])
    
    def forward(self, s, sprime, a):
        phi_s = self.icm_enc(s)
        phi_sprime = self.icm_enc(sprime)

        # inverse model
        inv_enc_out = self.inv_enc(torch.concat([phi_s, phi_sprime], dim=-1))
        a_pred = self.inv_head(inv_enc_out)

        # forward model
        if isinstance(self.action_space, gym.spaces.Discrete):
            one_hot_a = torch.nn.functional.one_hot(a.long(), num_classes=self.action_space.n).float()
            forward_inp = torch.concat([phi_s.detach(), one_hot_a], dim=-1)
        else:
            forward_inp = torch.concat([phi_s.detach(), a.float()], dim=-1) 

        forward_enc_out = self.forward_enc(forward_inp)
        phi_sprime_pred = self.forward_head(forward_enc_out)

        return a_pred, phi_sprime.detach(), phi_sprime_pred


class ActorCriticNetwork(torch.nn.Module):
    def __init__(self, architecture: dict, state_dim: tuple, action_space: gym.Space):
        super(ActorCriticNetwork, self).__init__()

        if "shared_enc" in architecture:
            self.using_shared_enc = True
            self.shared_enc, self.actor_enc_output = build_net(architecture["shared_enc"], input_shape=state_dim)
            self.value_enc_output = self.actor_enc_output
        else:
            self.using_shared_enc = False
            self.actor_enc, self.actor_enc_output = build_net(architecture["actor_enc"], input_shape=state_dim)
            self.value_enc, self.value_enc_output = build_net(architecture["value_enc"], input_shape=state_dim)
            
        self.actor_head = detect_head(action_space=action_space, input_size=self.actor_enc_output[0])
        self.value_head = torch.nn.Linear(self.value_enc_output[0], 1)

    def get_actor(self, inp):
        if self.using_shared_enc:
            enc_out = self.shared_enc(inp)
        else:
            enc_out = self.actor_enc(inp)
        return self.actor_head(enc_out)
    
    def get_value(self, inp):
        if self.using_shared_enc:
            enc_out = self.shared_enc(inp)
        else:
            enc_out = self.value_enc(inp)
        return self.value_head(enc_out)
