# NoahRGB 11/2026
#
#
#


import torch
import gymnasium as gym

from simple_rl.nn.nets import build_net, detect_head

class ICMNetwork(torch.nn.Module):
    def __init__(self, architecture, state_dim: tuple, action_space):
        super(ICMNetwork, self).__init__()
        self.action_space = action_space
        self.icm_enc, self.icm_enc_output = build_net(architecture["icm_enc"], input_shape=state_dim)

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
            forward_inp = torch.concat([phi_s, torch.nn.functional.one_hot(a.long(), num_classes=self.action_space.n).float()], dim=-1)
        else:
            forward_inp = 0 

        forward_enc_out = self.forward_enc(forward_inp)
        phi_sprime_pred = self.forward_head(forward_enc_out)

        return a_pred, phi_sprime, phi_sprime_pred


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
