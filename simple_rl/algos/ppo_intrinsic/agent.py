# NoahRGB 11/2026
#
#
#

import numpy as np
import torch

from simple_rl.algos.ppo_intrinsic.networks import ActorCriticNetwork, ICMNetwork


class PPOIntrinsicAgent:

    def __init__(self, cfg, obs_space, action_space, device):
        self.device = device
        self.cfg = cfg # configs/algo/ppo_intrinsic.yaml
        self.network = ActorCriticNetwork(cfg.architecture, obs_space.shape, action_space).to(device)
        self.optim = torch.optim.Adam(self.network.parameters(), lr=cfg.lr)

        if self.cfg.intrinsic_type == "icm":
            self.icm_net = ICMNetwork(cfg.architecture, obs_space.shape, action_space)
            self.icm_optim = torch.optim.Adam(self.icm_net.parameters(), lr=cfg.intrinsic_lr)

    def policy(self, states, is_first=None):
        # return action/log probs given a batch of states (num_envs, *state_dim)
        with torch.no_grad():
            action_dist = self.network.get_actor(torch.as_tensor(states).to(self.device).float())
            actions = action_dist.sample()
            log_probs = action_dist.log_prob(actions)

        return {"action": actions.cpu().numpy(), "log_prob": log_probs.cpu().numpy()}

    def update(self, buffer):
        cfg = self.cfg
        T, N = buffer.rollout_len, buffer.num_envs

        states = buffer.states_buffer.float().to(self.device)
        next_states = buffer.next_states_buffer.float().to(self.device)
        actions, rewards, log_probs = buffer.actions_buffer.to(self.device), buffer.rewards_buffer.to(self.device), buffer.logprobs_buffer.to(self.device)
        is_terms, dones = buffer.is_terms_buffer.to(self.device), buffer.dones_buffer.to(self.device)

        with torch.no_grad():
            # get state values across the rollout
            values = self.network.get_value(states.reshape(T*N, *buffer.state_dim)).reshape(T, N)
            next_values = self.network.get_value(next_states.reshape(T*N, *buffer.state_dim)).reshape(T, N)

        with torch.no_grad():

            if self.cfg.intrinsic_type == "icm":
                a_pred, phi_sprime, phi_sprime_pred = self.icm_net(states, next_states, actions)
                intrinsic_reward = ((phi_sprime_pred - phi_sprime)**2).sum(dim=-1)
    
            elif self.cfg.intrinsic_type == "rnd":
                ...
    
            elif self.cfg.intrinsic_type == "dora":
                ...
    
            elif self.cfg.intrinsic_type == "ngu":
                ...
    
        rewards = intrinsic_reward 


        # calculate advantages+returns (using GAE)
        gae = 0.0
        advantages = torch.zeros_like(rewards)
        for t in reversed(range(T)):
            delta = rewards[t] + cfg.gamma * next_values[t] * (1 - is_terms[t]) - values[t]
            gae = delta + cfg.gamma * cfg.lam * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values

        # once advantages have been calculated, the time dimension is no longer
        # needed and everything can be flattened
        states = states.reshape(T*N, *buffer.state_dim)
        actions = actions.reshape(T*N, *buffer.action_dim)
        log_probs = log_probs.reshape(T*N)
        advantages = advantages.reshape(T*N)
        returns = returns.reshape(T*N)

        metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}

        for epoch in range(cfg.epochs):
            batch_size = T*N
            all_indices = np.arange(batch_size)
            np.random.shuffle(all_indices)
            for mb_start in range(0, batch_size, cfg.minibatch_size):
                mb_indices = all_indices[mb_start:mb_start+cfg.minibatch_size]
                mb_advantages = advantages[mb_indices]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                new_values = self.network.get_value(states[mb_indices]).squeeze(-1)
                new_dist = self.network.get_actor(states[mb_indices])
                new_log_prob = new_dist.log_prob(actions[mb_indices])

                log_ratios = new_log_prob - log_probs[mb_indices]
                ratios = torch.exp(log_ratios)
                clipped_ratios = torch.clamp(ratios, 1 - cfg.epsilon, 1 + cfg.epsilon)
                surrogate_obj = ratios * mb_advantages
                clipped_surrogate_obj = clipped_ratios * mb_advantages

                policy_loss = -torch.min(surrogate_obj, clipped_surrogate_obj).mean()
                entropy = new_dist.entropy().mean()
                value_loss = torch.nn.functional.mse_loss(new_values, returns[mb_indices])
                combined_loss = policy_loss - cfg.entropy_weight * entropy + cfg.value_weight * value_loss

                self.optim.zero_grad()
                combined_loss.backward()
                if cfg.cgn is not None:
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), cfg.cgn)
                self.optim.step()

                with torch.no_grad():
                    # how far the policy has moved from the one that collected the rollout
                    approx_kl = ((ratios - 1) - log_ratios).mean()

                metrics["policy_loss"].append(policy_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["entropy"].append(entropy.item())
                metrics["approx_kl"].append(approx_kl.item())

        return {key: float(np.mean(values)) for key, values in metrics.items()}
