# NoahRGB 12/2026
#
#
#

import numpy as np
import torch

from simple_rl.algos.ppo_intrinsic.networks import ActorCriticNetwork, ICMNetwork, RNDTargetNetwork, RNDPredictorNetwork, DoraEValueNetwork
from simple_rl.core.normaliser import Normaliser

class PPOIntrinsicAgent:

    def __init__(self, cfg, obs_space, action_space, device):
        self.device = device
        self.cfg = cfg # configs/algo/ppo_intrinsic.yaml
        self.network = ActorCriticNetwork(cfg.architecture, obs_space.shape, action_space).to(device)
        self.optim = torch.optim.Adam(self.network.parameters(), lr=cfg.lr)

        self.obs_normaliser = Normaliser(obs_space.shape)
        self.intrinsic_normaliser = Normaliser((1,), use_mean=False)
        self.running_intrinsic_returns = np.zeros(cfg.num_envs)

        if self.cfg.intrinsic_type == "icm":
            self.icm_net = ICMNetwork(cfg.architecture, obs_space.shape, action_space).to(self.device)
            self.icm_optim = torch.optim.Adam(self.icm_net.parameters(), lr=cfg.intrinsic_lr)

        elif self.cfg.intrinsic_type == "rnd":
            self.rnd_target_network = RNDTargetNetwork(cfg.architecture, obs_space.shape).to(self.device)
            self.rnd_predictor_network = RNDPredictorNetwork(cfg.architecture, obs_space.shape).to(self.device)
            self.rnd_predictor_optim = torch.optim.Adam(self.rnd_predictor_network.parameters(), lr=cfg.intrinsic_lr)
            self.rnd_target_network.requires_grad_(False)

            # this makes the prediction problem actually hard by initialising
            # the target/predictor networks with some values
            for m in self.rnd_target_network.modules():
                if isinstance(m, torch.nn.Linear) or isinstance(m, torch.nn.Conv2d):
                    torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    torch.nn.init.zeros_(m.bias)
            for m in self.rnd_predictor_network.modules():
                if isinstance(m, torch.nn.Linear) or isinstance(m, torch.nn.Conv2d):
                    torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    torch.nn.init.zeros_(m.bias)

        elif self.cfg.intrinsic_type == "dora":
            self.dora_eval_network = DoraEValueNetwork(cfg.architecture, obs_space.shape, action_space).to(self.device)
            self.dora_eval_optim = torch.optim.Adam(self.dora_eval_network.parameters(), lr=cfg.intrinsic_lr)


    def _norm_obs(self, x):
        return torch.as_tensor(self.obs_normaliser.normalise(x.cpu().numpy(), clip_range=[-5, 5]),
                               dtype=torch.float32, device=self.device)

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

        self.obs_normaliser.add_batch(next_states.reshape(T*N, *buffer.state_dim).cpu().numpy())

        with torch.no_grad():
            # get state values across the rollout
            values = self.network.get_value(states.reshape(T*N, *buffer.state_dim)).reshape(T, N)
            next_values = self.network.get_value(next_states.reshape(T*N, *buffer.state_dim)).reshape(T, N)

        with torch.no_grad():

            if self.cfg.intrinsic_type == "icm":
                a_pred, phi_sprime, phi_sprime_pred = self.icm_net(
                    states.reshape(T*N, *buffer.state_dim),
                    next_states.reshape(T*N, *buffer.state_dim),
                    actions.reshape(T*N, *buffer.action_dim),
                )
                intrinsic_reward = ((phi_sprime_pred - phi_sprime)**2).sum(dim=-1).reshape(T, N)
    
            elif self.cfg.intrinsic_type == "rnd":
                target_out = self.rnd_target_network(self._norm_obs(next_states.reshape(T*N, *buffer.state_dim)))
                predictor_out = self.rnd_predictor_network(self._norm_obs(next_states.reshape(T*N, *buffer.state_dim)))
                # for each sub env in cfg.num_envs, what is the intrinsic reward 
                intrinsic_reward = ((predictor_out - target_out)**2).sum(-1).reshape(T, N)
    
            elif self.cfg.intrinsic_type == "dora":
                states_flat = states.reshape(T*N, *buffer.state_dim)
                next_states_flat = next_states.reshape(T*N, *buffer.state_dim)
                acts_flat = actions.reshape(T*N).long()

                # bonus from E(s, a) of the action actually taken
                logits_sa = self.dora_eval_network.get_value(states_flat).gather(1, acts_flat.unsqueeze(-1)).squeeze(-1)
                neg_log_e = torch.nn.functional.softplus(-logits_sa)
                intrinsic_reward = (cfg.dora_beta / torch.sqrt(neg_log_e.clamp_min(1e-6))).reshape(T, N)

                probs = self.network.get_actor(next_states_flat).probs
                e_next = torch.sigmoid(self.dora_eval_network.get_value(next_states_flat))
                e_targets = cfg.dora_gamma * (probs * e_next).sum(-1)
    
            elif self.cfg.intrinsic_type == "ngu":
                ...

        if cfg.intrinsic_type != "none":
            int_r = intrinsic_reward.cpu().numpy()
            disc_returns = np.empty_like(int_r)

            for t in range(T):
                self.running_intrinsic_returns = self.running_intrinsic_returns * cfg.gamma + int_r[t]
                disc_returns[t] = self.running_intrinsic_returns

            self.intrinsic_normaliser.add_batch(disc_returns.reshape(-1, 1))
            int_norm = torch.as_tensor(self.intrinsic_normaliser.normalise(int_r), dtype=torch.float32, device=self.device)
            rewards = cfg.extrinsic_coef * rewards + cfg.intrinsic_coef * int_norm

        # calculate advantages+returns (using GAE)
        gae = 0.0
        advantages = torch.zeros_like(rewards)
        for t in reversed(range(T)):
            delta = rewards[t] + cfg.gamma * next_values[t] - values[t]
            gae = delta + cfg.gamma * cfg.lam * gae
            advantages[t] = gae
        returns = advantages + values

        # once advantages have been calculated, the time dimension is no longer
        # needed and everything can be flattened
        states = states.reshape(T*N, *buffer.state_dim)
        next_states = next_states.reshape(T*N, *buffer.state_dim)
        actions = actions.reshape(T*N, *buffer.action_dim)
        log_probs = log_probs.reshape(T*N)
        advantages = advantages.reshape(T*N)
        returns = returns.reshape(T*N)

        metrics = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}

        # rollout-level intrinsic reward stats (one value per update)
        if cfg.intrinsic_type != "none":
            metrics["intrinsic_reward_raw_mean"] = [float(int_r.mean())]
            metrics["intrinsic_reward_raw_max"] = [float(int_r.max())]
            metrics["intrinsic_reward_norm_mean"] = [int_norm.mean().item()]
            metrics["intrinsic_return_std"] = [float(np.sqrt(self.intrinsic_normaliser.m2 / self.intrinsic_normaliser.count)[0])]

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

                if self.cfg.intrinsic_type == "icm":
                    a_dist_pred, phi_sprime, phi_sprime_pred = self.icm_net(states[mb_indices], next_states[mb_indices], actions[mb_indices])
                    inverse_loss = -a_dist_pred.log_prob(actions[mb_indices].long()).mean()
                    forward_loss = 0.5 * ((phi_sprime_pred - phi_sprime.detach())**2).sum(dim=-1).mean() 
                    icm_loss = self.cfg.icm_beta * forward_loss + (1 - self.cfg.icm_beta) * inverse_loss
                    self.icm_optim.zero_grad()
                    icm_loss.backward()
                    self.icm_optim.step()

                    metrics.setdefault("icm_forward_loss", []).append(forward_loss.item())
                    metrics.setdefault("icm_inverse_loss", []).append(inverse_loss.item())
                    metrics.setdefault("icm_loss", []).append(icm_loss.item())
                    if hasattr(a_dist_pred, "logits"):
                        # discrete only: how often the inverse model gets the action right
                        inv_acc = (a_dist_pred.logits.argmax(-1) == actions[mb_indices].long()).float().mean()
                        metrics.setdefault("icm_inverse_acc", []).append(inv_acc.item())
    
                elif self.cfg.intrinsic_type == "rnd":
                    mb_target_out = self.rnd_target_network(self._norm_obs(next_states[mb_indices]))
                    mb_predictor_out = self.rnd_predictor_network(self._norm_obs(next_states[mb_indices]))
                    rnd_loss = ((mb_predictor_out - mb_target_out)**2).sum(-1).mean()

                    self.rnd_predictor_optim.zero_grad()
                    rnd_loss.backward()
                    self.rnd_predictor_optim.step()

                    metrics.setdefault("rnd_loss", []).append(rnd_loss.item())
    
                elif self.cfg.intrinsic_type == "dora":
                    logits = self.dora_eval_network.get_value(states[mb_indices]).gather(1, actions[mb_indices].long().unsqueeze(-1)).squeeze(-1)
                    dora_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, e_targets[mb_indices])
                    
                    self.dora_eval_optim.zero_grad()
                    dora_loss.backward()
                    self.dora_eval_optim.step()

                    metrics.setdefault("dora_loss", []).append(dora_loss.item())
                    metrics.setdefault("dora_e_mean", []).append(torch.sigmoid(logits).mean().item())
    
                elif self.cfg.intrinsic_type == "ngu":
                    ...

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
