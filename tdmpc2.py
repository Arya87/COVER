import torch
import torch.nn.functional as F

from common import math
from common.scale import RunningScale
from common.world_model import WorldModel
from common.layers import api_model_conversion
from tensordict import TensorDict


class TDMPC2(torch.nn.Module):
	"""
	TD-MPC2 agent. Implements training + inference.
	Can be used for both single-task and multi-task experiments,
	and supports both state and pixel observations.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self._validate_vbc_config()
		self.device = torch.device('cuda:0')
		self.model = WorldModel(cfg).to(self.device)
		self.optim = torch.optim.Adam([
			{'params': self.model._encoder.parameters(), 'lr': self.cfg.lr*self.cfg.enc_lr_scale},
			{'params': self.model._dynamics.parameters()},
			{'params': self.model._reward.parameters()},
			{'params': self.model._termination.parameters() if self.cfg.episodic else []},
			{'params': self.model._Qs.parameters()},
			{'params': self.model._task_emb.parameters() if self.cfg.multitask else []
			 }
		], lr=self.cfg.lr, capturable=True)
		self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True)
		self.model.eval()
		self.scale = RunningScale(cfg)
		self.cfg.iterations += 2*int(cfg.action_dim >= 20) # Heuristic for large action spaces
		self.discount = torch.tensor(
			[self._get_discount(ep_len) for ep_len in cfg.episode_lengths], device='cuda:0'
		) if self.cfg.multitask else self._get_discount(cfg.episode_length)
		print('Episode length:', cfg.episode_length)
		print('Discount factor:', self.discount)
		self._prev_mean = torch.nn.Buffer(torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device))
		self._vbc_num_tasks = len(cfg.tasks) if cfg.multitask else 1
		self.register_buffer(
			'_vbc_scores',
			torch.zeros(self._vbc_num_tasks, cfg.vbc_buffer_size, device=self.device),
		)
		self.register_buffer(
			'_vbc_bad',
			torch.zeros(self._vbc_num_tasks, cfg.vbc_buffer_size, dtype=torch.bool, device=self.device),
		)
		self.register_buffer(
			'_vbc_ptr', torch.zeros(self._vbc_num_tasks, dtype=torch.long, device=self.device)
		)
		self.register_buffer(
			'_vbc_count', torch.zeros(self._vbc_num_tasks, dtype=torch.long, device=self.device)
		)
		self.register_buffer(
			'_vbc_threshold', torch.ones(self._vbc_num_tasks, device=self.device)
		)
		self.register_buffer(
			'_vbc_active', torch.zeros(self._vbc_num_tasks, dtype=torch.bool, device=self.device)
		)
		self.register_buffer('_vbc_update_calls', torch.zeros((), dtype=torch.long, device=self.device))
		if cfg.compile:
			print('Compiling update function with torch.compile...')
			self._update = torch.compile(self._update, mode="reduce-overhead")

	def _validate_vbc_config(self):
		if self.cfg.cross_eval_enabled:
			if self.cfg.num_q % 2 != 0 or self.cfg.num_q // 2 < 3:
				raise ValueError('cross_eval_enabled requires an even num_q with at least 3 heads per committee.')
		if self.cfg.vbc_enabled and self.cfg.num_q < 3:
			raise ValueError('vbc_enabled requires at least 3 Q heads.')
		if not self.cfg.num_elites <= self.cfg.vbc_pool_size <= self.cfg.num_samples:
			raise ValueError('Expected num_elites <= vbc_pool_size <= num_samples.')
		if not 1 <= self.cfg.vbc_calib_states <= self.cfg.batch_size:
			raise ValueError('vbc_calib_states must be in [1, batch_size].')
		if self.cfg.vbc_ref_samples < 2:
			raise ValueError('vbc_ref_samples must be at least 2.')
		if self.cfg.vbc_update_interval < 1 or self.cfg.vbc_buffer_size < 1 or self.cfg.vbc_min_count < 1:
			raise ValueError('VBC interval, buffer size, and minimum count must be positive.')
		if self.cfg.vbc_min_count > self.cfg.vbc_buffer_size:
			raise ValueError('vbc_min_count cannot exceed vbc_buffer_size.')
		if self.cfg.vbc_warmup_updates < 0 or self.cfg.vbc_residual_tolerance < 0:
			raise ValueError('VBC warmup and residual tolerance must be non-negative.')
		if not 0 <= self.cfg.vbc_max_bad_rate <= 1:
			raise ValueError('vbc_max_bad_rate must be in [0, 1].')
		if not 0 < self.cfg.vbc_confidence < 1:
			raise ValueError('vbc_confidence must be in (0, 1).')
		if self.cfg.vbc_threshold_grid_size < 2:
			raise ValueError('vbc_threshold_grid_size must be at least 2.')
		if self.cfg.vbc_penalty_coef < 0:
			raise ValueError('vbc_penalty_coef must be non-negative.')

	@property
	def plan(self):
		_plan_val = getattr(self, "_plan_val", None)
		if _plan_val is not None:
			return _plan_val
		if self.cfg.compile:
			plan = torch.compile(self._plan, mode="reduce-overhead")
		else:
			plan = self._plan
		self._plan_val = plan
		return self._plan_val

	def _get_discount(self, episode_length):
		"""
		Returns discount factor for a given episode length.
		Simple heuristic that scales discount linearly with episode length.
		Default values should work well for most tasks, but can be changed as needed.

		Args:
			episode_length (int): Length of the episode. Assumes episodes are of fixed length.

		Returns:
			float: Discount factor for the task.
		"""
		frac = episode_length/self.cfg.discount_denom
		return min(max((frac-1)/(frac), self.cfg.discount_min), self.cfg.discount_max)

	def _policy_mean_action(self, z, task):
		"""Return the deterministic mean action of the shared policy."""
		_, info = self.model.pi(z, task)
		return info['mean']

	def _committee_split(self):
		"""Randomly split Q heads once for a planning/calibration call."""
		permutation = torch.randperm(self.cfg.num_q, device=self.device)
		split = self.cfg.num_q // 2
		return permutation[:split], permutation[split:]

	def _vbc_committees(self):
		"""Return committees used to validate value-boundary risk."""
		if self.cfg.cross_eval_enabled:
			return self._committee_split()
		return (torch.arange(self.cfg.num_q, device=self.device),)

	def _percentile_ranks(self, values):
		"""Return descending percentile ranks along the final sample dimension."""
		order = torch.argsort(values, dim=-1, descending=True)
		ranks = torch.empty_like(order)
		positions = torch.arange(values.shape[-1], device=values.device).expand_as(order)
		ranks.scatter_(-1, order, positions)
		return ranks.float() / max(values.shape[-1] - 1, 1)

	def _elite_vote_risk(self, head_values, topk):
		"""Boundary risk from per-head elite selection consistency."""
		num_candidates = head_values.shape[-1]
		topk = min(max(int(topk), 1), num_candidates)
		finite = torch.isfinite(head_values).all(dim=0)
		rank_values = torch.nan_to_num(head_values, nan=-1e9, posinf=-1e9, neginf=-1e9)
		topk_indices = torch.topk(rank_values, topk, dim=-1).indices
		votes = torch.zeros_like(rank_values, dtype=torch.float32)
		votes.scatter_(-1, topk_indices, 1.)
		consistency = votes.mean(dim=0)
		risk = 1. - consistency
		return torch.where(finite, risk, torch.ones_like(risk))

	def _vbc_reference_elites(self):
		"""Reference Top-K count matched to the planning elite ratio."""
		return max(1, (self.cfg.vbc_ref_samples * self.cfg.num_elites + self.cfg.num_samples - 1) // self.cfg.num_samples)

	def _vbc_task_ids(self, task, size):
		if task is None:
			return torch.zeros(size, dtype=torch.long, device=self.device)
		if isinstance(task, int):
			return torch.full((size,), task, dtype=torch.long, device=self.device)
		flat = task.reshape(-1).long()
		return flat.expand(size) if flat.numel() == 1 else flat

	def _vbc_update_due(self):
		return self.cfg.vbc_enabled and int(self._vbc_update_calls.item()) % self.cfg.vbc_update_interval == 0

	@torch.no_grad()
	def _append_vbc_observations(self, score, bad, task):
		"""Append scalar calibration observations to per-task circular buffers."""
		score, bad = score.reshape(-1), bad.reshape(-1).bool()
		task_ids = self._vbc_task_ids(task, score.numel())
		valid = torch.isfinite(score)
		score, bad, task_ids = score[valid], bad[valid], task_ids[valid]
		capacity = self.cfg.vbc_buffer_size
		for task_id in range(self._vbc_num_tasks):
			mask = task_ids == task_id
			if not mask.any():
				continue
			task_score, task_bad = score[mask], bad[mask]
			if task_score.numel() > capacity:
				task_score, task_bad = task_score[-capacity:], task_bad[-capacity:]
			start = self._vbc_ptr[task_id]
			indices = (start + torch.arange(task_score.numel(), device=self.device)) % capacity
			self._vbc_scores[task_id, indices] = task_score
			self._vbc_bad[task_id, indices] = task_bad
			self._vbc_ptr[task_id] = (start + task_score.numel()) % capacity
			self._vbc_count[task_id] = torch.clamp(
				self._vbc_count[task_id] + task_score.numel(), max=capacity
			)

	@staticmethod
	def _wilson_upper(bad_count, count, z):
		"""One-sided Wilson upper confidence bound for a Bernoulli rate."""
		count = count.float()
		phat = bad_count.float() / count
		z2 = z.square()
		center = phat + z2 / (2 * count)
		radius = z * torch.sqrt(phat * (1 - phat) / count + z2 / (4 * count.square()))
		return (center + radius) / (1 + z2 / count)

	@torch.no_grad()
	def _refresh_vbc_thresholds(self):
		"""Choose the largest vote-risk threshold satisfying residual-risk control."""
		grid = torch.linspace(0, 1, self.cfg.vbc_threshold_grid_size, device=self.device)
		bonferroni_tail = (1 - self.cfg.vbc_confidence) / self.cfg.vbc_threshold_grid_size
		normal = torch.distributions.Normal(
			torch.tensor(0., device=self.device), torch.tensor(1., device=self.device)
		)
		z = normal.icdf(torch.tensor(1 - bonferroni_tail, device=self.device))
		warmed_up = int(self._vbc_update_calls.item()) >= self.cfg.vbc_warmup_updates
		for task_id in range(self._vbc_num_tasks):
			count = int(self._vbc_count[task_id].item())
			if not warmed_up or count < self.cfg.vbc_min_count:
				self._vbc_active[task_id] = False
				continue
			scores = self._vbc_scores[task_id, :count]
			bad = self._vbc_bad[task_id, :count]
			feasible = False
			chosen = torch.tensor(1., device=self.device)
			for threshold in grid:
				accepted = scores <= threshold
				n = accepted.sum()
				if int(n.item()) < self.cfg.vbc_min_count:
					continue
				upper = self._wilson_upper(bad[accepted].sum(), n, z)
				if upper <= self.cfg.vbc_max_bad_rate:
					chosen = threshold
					feasible = True
			self._vbc_threshold[task_id] = chosen
			self._vbc_active[task_id] = feasible

	@torch.no_grad()
	def _reset_vbc_statistics(self):
		self._vbc_scores.zero_()
		self._vbc_bad.zero_()
		self._vbc_ptr.zero_()
		self._vbc_count.zero_()
		self._vbc_threshold.fill_(1.)
		self._vbc_active.zero_()
		self._vbc_update_calls.zero_()

	def save(self, fp):
		"""
		Save state dict of the agent to filepath.

		Args:
			fp (str): Filepath to save state dict to.
		"""
		torch.save({
			"model": self.model.state_dict(),
			"vbc": {
				"scheme": "vbc_soft_vote_v1",
				"scores": self._vbc_scores,
				"bad": self._vbc_bad,
				"ptr": self._vbc_ptr,
				"count": self._vbc_count,
				"threshold": self._vbc_threshold,
				"active": self._vbc_active,
				"update_calls": self._vbc_update_calls,
			},
		}, fp)

	def load(self, fp):
		"""
		Load a saved state dict from filepath (or dictionary) into current agent.

		Args:
			fp (str or dict): Filepath or state dict to load.
		"""
		if isinstance(fp, dict):
			checkpoint = fp
		else:
			checkpoint = torch.load(fp, map_location=torch.get_default_device(), weights_only=False)
		state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
		state_dict = api_model_conversion(self.model.state_dict(), state_dict)
		self.model.load_state_dict(state_dict)
		vbc = checkpoint.get('vbc') if isinstance(checkpoint, dict) else None
		states = {
			'scores': self._vbc_scores,
			'bad': self._vbc_bad,
			'ptr': self._vbc_ptr,
			'count': self._vbc_count,
			'threshold': self._vbc_threshold,
			'active': self._vbc_active,
			'update_calls': self._vbc_update_calls,
		}
		if vbc is not None and vbc.get('scheme') == 'vbc_soft_vote_v1' and all(
			name in vbc and vbc[name].shape == target.shape for name, target in states.items()
		):
			for name, target in states.items():
				target.copy_(vbc[name].to(target.device))
		else:
			self._reset_vbc_statistics()
		return

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False, task=None):
		"""
		Select an action by planning in the latent space of the world model.

		Args:
			obs (torch.Tensor): Observation from the environment.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (int): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: Action to take in the environment.
		"""
		obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
		if task is not None:
			task = torch.tensor([task], device=self.device)
		if self.cfg.mpc:
			return self.plan(obs, t0=t0, eval_mode=eval_mode, task=task).cpu()
		z = self.model.encode(obs, task)
		action, info = self.model.pi(z, task)
		if eval_mode:
			action = info["mean"]
		return action[0].cpu()

	@torch.no_grad()
	def _estimate_value(self, z, actions, task):
		"""Estimate value of a trajectory starting at latent state z and executing given actions."""
		G, discount = 0, 1
		termination = torch.zeros(self.cfg.num_samples, 1, dtype=torch.float32, device=z.device)
		for t in range(self.cfg.horizon):
			reward = math.two_hot_inv(self.model.reward(z, actions[t], task), self.cfg)
			z = self.model.next(z, actions[t], task)
			G = G + discount * (1-termination) * reward
			discount_update = self.discount[torch.tensor(task)] if self.cfg.multitask else self.discount
			discount = discount * discount_update
			if self.cfg.episodic:
				termination = torch.clip(termination + (self.model.termination(z, task) > 0.5).float(), max=1.)
		action, _ = self.model.pi(z, task)
		return G + discount * (1-termination) * self.model.Q(z, action, task, return_type='avg')

	@torch.no_grad()
	def _estimate_value_heads(self, z, actions, task, target=False):
		"""Estimate each trajectory with every Q head and its own terminal latent/action."""
		G, discount = 0, 1
		termination = torch.zeros(actions.shape[1], 1, dtype=torch.float32, device=z.device)
		for t in range(self.cfg.horizon):
			reward = math.two_hot_inv(self.model.reward(z, actions[t], task), self.cfg)
			G = G + discount * (1-termination) * reward
			z = self.model.next(z, actions[t], task)
			discount_update = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
			discount = discount * discount_update
			if self.cfg.episodic:
				termination = torch.clip(
					termination + (self.model.termination(z, task) > 0.5).float(), max=1.
				)
		terminal_action = self._policy_mean_action(z, task)
		q_logits = self.model.Q(z, terminal_action, task, return_type='all', target=target)
		q_values = math.two_hot_inv(q_logits, self.cfg)
		return G.unsqueeze(0) + (discount * (1-termination)).unsqueeze(0) * q_values

	def _directional_moments(self, actions, head_values, selector_heads, evaluator_heads, task):
		"""Selector-side soft boundary attenuation followed by evaluator-only MPPI weighting."""
		selector_head_values = head_values[selector_heads].squeeze(-1)
		selector_finite = torch.isfinite(selector_head_values).all(dim=0)
		rank_values = torch.nan_to_num(selector_head_values, nan=-1e9, posinf=-1e9, neginf=-1e9)
		selector_values = rank_values.mean(dim=0)
		evaluator_head_values = torch.nan_to_num(
			head_values[evaluator_heads].squeeze(-1), nan=-1e9, posinf=-1e9, neginf=-1e9
		)
		evaluator_values = evaluator_head_values.mean(dim=0)
		if self.cfg.vbc_enabled:
			task_id = (
				torch.zeros((), dtype=torch.long, device=self.device)
				if task is None else task.reshape(-1)[0].long()
			)
			risk = self._elite_vote_risk(rank_values, self.cfg.num_elites)
			threshold = self._vbc_threshold[task_id].clamp(0., 1.)
			active = self._vbc_active[task_id].to(selector_values.dtype)
			excess = (risk - threshold).clamp_min(0.) / (1. - threshold).clamp_min(1e-6)
			finite_mask = selector_finite.to(selector_values.dtype)
			finite_count = finite_mask.sum().clamp_min(1.)
			finite_mean = (selector_values * finite_mask).sum() / finite_count
			finite_var = ((selector_values - finite_mean).square() * finite_mask).sum() / finite_count
			selector_scale = torch.where(
				selector_finite.any(),
				finite_var.sqrt().clamp_min(1e-6),
				selector_values.std(unbiased=False).clamp_min(1e-6),
			)
			selector_scores = selector_values - (
				self.cfg.vbc_penalty_coef * active * excess * selector_scale
			)
			selector_scores = torch.where(selector_finite, selector_scores, torch.full_like(selector_scores, -1e9))
			pool_indices = torch.topk(selector_values, self.cfg.vbc_pool_size).indices
			pool_elite_indices = torch.topk(selector_scores[pool_indices], self.cfg.num_elites).indices
			elite_indices = pool_indices[pool_elite_indices]
		else:
			elite_indices = torch.topk(selector_values, self.cfg.num_elites).indices
		elite_actions = actions[:, elite_indices]
		elite_values = evaluator_values[elite_indices].unsqueeze(-1)
		max_value = elite_values.max(0).values
		weights = torch.exp(self.cfg.temperature * (elite_values - max_value))
		weights = weights / (weights.sum(0) + 1e-9)
		mean = (weights.unsqueeze(0) * elite_actions).sum(dim=1)
		second = (weights.unsqueeze(0) * elite_actions.square()).sum(dim=1)
		return mean, second, elite_actions, weights

	@torch.no_grad()
	def _plan(self, obs, t0=False, eval_mode=False, task=None):
		"""
		Plan a sequence of actions using the learned world model.

		Args:
			z (torch.Tensor): Latent state from which to plan.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (Torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: Action to take in the environment.
		"""
		# Sample policy trajectories
		z = self.model.encode(obs, task)
		if self.cfg.num_pi_trajs > 0:
			pi_actions = torch.empty(self.cfg.horizon, self.cfg.num_pi_trajs, self.cfg.action_dim, device=self.device)
			_z = z.repeat(self.cfg.num_pi_trajs, 1)
			for t in range(self.cfg.horizon-1):
				pi_actions[t], _ = self.model.pi(_z, task)
				_z = self.model.next(_z, pi_actions[t], task)
			pi_actions[-1], _ = self.model.pi(_z, task)

		# Initialize state and parameters
		z = z.repeat(self.cfg.num_samples, 1)
		mean = torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)
		std = torch.full((self.cfg.horizon, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float, device=self.device)
		if not t0:
			mean[:-1] = self._prev_mean[1:]
		actions = torch.empty(self.cfg.horizon, self.cfg.num_samples, self.cfg.action_dim, device=self.device)
		if self.cfg.num_pi_trajs > 0:
			actions[:, :self.cfg.num_pi_trajs] = pi_actions

		if self.cfg.cross_eval_enabled:
			committee_a, committee_b = self._committee_split()
		elif self.cfg.vbc_enabled:
			all_heads = torch.arange(self.cfg.num_q, device=self.device)

		# Iterate MPPI
		for _ in range(self.cfg.iterations):

			# Sample actions
			r = torch.randn(self.cfg.horizon, self.cfg.num_samples-self.cfg.num_pi_trajs, self.cfg.action_dim, device=std.device)
			actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
			actions_sample = actions_sample.clamp(-1, 1)
			actions[:, self.cfg.num_pi_trajs:] = actions_sample
			if self.cfg.multitask:
				actions = actions * self.model._action_masks[task]

			# Compute elite actions and update the proposal.
			if not self.cfg.cross_eval_enabled:
				if self.cfg.vbc_enabled:
					head_values = self._estimate_value_heads(z, actions, task)
					mean, second, elite_actions, score = self._directional_moments(
						actions, head_values, all_heads, all_heads, task
					)
					std = (second - mean.square()).clamp_min(0).sqrt()
				else:
					value = self._estimate_value(z, actions, task).nan_to_num(0)
					elite_idxs = torch.topk(value.squeeze(1), self.cfg.num_elites, dim=0).indices
					elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]
					max_value = elite_value.max(0).values
					score = torch.exp(self.cfg.temperature*(elite_value - max_value))
					score = score / score.sum(0)
					mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(0) + 1e-9)
					std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1) /
						(score.sum(0) + 1e-9)).sqrt()
			else:
				head_values = self._estimate_value_heads(z, actions, task)
				mean_ab, second_ab, elite_actions_ab, weights_ab = self._directional_moments(
					actions, head_values, committee_a, committee_b, task
				)
				mean_ba, second_ba, elite_actions_ba, weights_ba = self._directional_moments(
					actions, head_values, committee_b, committee_a, task
				)
				mean = 0.5 * (mean_ab + mean_ba)
				second = 0.5 * (second_ab + second_ba)
				std = (second - mean.square()).clamp_min(0).sqrt()
			std = std.clamp(self.cfg.min_std, self.cfg.max_std)
			if self.cfg.multitask:
				mean = mean * self.model._action_masks[task]
				std = std * self.model._action_masks[task]

		# Select action
		if self.cfg.cross_eval_enabled:
			elite_actions = torch.cat([elite_actions_ab, elite_actions_ba], dim=1)
			score = 0.5 * torch.cat([weights_ab, weights_ba], dim=0)
		rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
		actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
		a, std = actions[0], std[0]
		if not eval_mode:
			a = a + std * torch.randn(self.cfg.action_dim, device=std.device)
		self._prev_mean.copy_(mean)
		return a.clamp(-1, 1)

	def update_pi(self, zs, task):
		"""
		Update policy using a sequence of latent states.

		Args:
			zs (torch.Tensor): Sequence of latent states.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			float: Loss of the policy update.
		"""
		action, info = self.model.pi(zs, task)
		qs = self.model.Q(zs, action, task, return_type='avg', detach=True)
		self.scale.update(qs[0])
		qs = self.scale(qs)

		# Loss is a weighted sum of Q-values
		rho = torch.pow(self.cfg.rho, torch.arange(len(qs), device=self.device))
		pi_loss = (-(self.cfg.entropy_coef * info["scaled_entropy"] + qs).mean(dim=(1,2)) * rho).mean()
		pi_loss.backward()
		pi_grad_norm = torch.nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.grad_clip_norm)
		self.pi_optim.step()
		self.pi_optim.zero_grad(set_to_none=True)

		info = TensorDict({
			"pi_loss": pi_loss,
			"pi_grad_norm": pi_grad_norm,
			"pi_entropy": info["entropy"],
			"pi_scaled_entropy": info["scaled_entropy"],
			"pi_scale": self.scale.value,
		})
		return info

	@torch.no_grad()
	def _vbc_reference_actions(self, z0, logged_actions, task):
		"""Build same-state proposals with the logged sequence fixed at index zero."""
		states = logged_actions.shape[1]
		mean_actions = torch.empty_like(logged_actions)
		z = z0
		for t in range(self.cfg.horizon):
			mean_actions[t] = self._policy_mean_action(z, task)
			z = self.model.next(z, mean_actions[t], task)
		noise = torch.randn(
			self.cfg.horizon, states, self.cfg.vbc_ref_samples - 1, self.cfg.action_dim,
			device=self.device,
		)
		references = (mean_actions.unsqueeze(2) + self.cfg.max_std * noise).clamp(-1, 1)
		candidates = torch.cat([logged_actions.unsqueeze(2), references], dim=2)
		if self.cfg.multitask:
			candidates = candidates * self.model._action_masks[task].unsqueeze(0).unsqueeze(2)
		return candidates

	@torch.no_grad()
	def _vbc_candidate_returns(self, z0, candidates, task):
		states, samples = candidates.shape[1:3]
		flat_actions = candidates.reshape(self.cfg.horizon, states * samples, self.cfg.action_dim)
		flat_z = z0.unsqueeze(1).expand(states, samples, z0.shape[-1]).reshape(states * samples, -1)
		flat_task = None if task is None else task.unsqueeze(1).expand(states, samples).reshape(-1)
		returns = self._estimate_value_heads(flat_z, flat_actions, flat_task)
		return returns.reshape(self.cfg.num_q, states, samples, 1)

	@torch.no_grad()
	def _vbc_real_target_heads(self, reward, terminated, terminal_obs, task):
		G, discount = 0, 1
		termination = torch.zeros_like(reward[0])
		for t in range(self.cfg.horizon):
			G = G + discount * (1-termination) * reward[t]
			termination = torch.clip(termination + terminated[t], max=1.)
			discount_update = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
			discount = discount * discount_update
		terminal_z = self.model.encode(terminal_obs, task)
		terminal_action = self._policy_mean_action(terminal_z, task)
		q_logits = self.model.Q(terminal_z, terminal_action, task, return_type='all', target=True)
		q_values = math.two_hot_inv(q_logits, self.cfg)
		return G.unsqueeze(0) + (discount * (1-termination)).unsqueeze(0) * q_values

	@torch.no_grad()
	def _update_vbc(self, obs, action, reward, terminated, task):
		states = self.cfg.vbc_calib_states
		indices = torch.randperm(action.shape[1], device=self.device)[:states]
		selected_task = None if task is None else task[indices]
		z0 = self.model.encode(obs[0, indices], selected_task)
		candidates = self._vbc_reference_actions(z0, action[:, indices], selected_task)
		head_returns = self._vbc_candidate_returns(z0, candidates, selected_task).squeeze(-1)
		target_heads = self._vbc_real_target_heads(
			reward[:, indices], terminated[:, indices], obs[-1, indices], selected_task
		).squeeze(-1)
		ref_elites = self._vbc_reference_elites()
		for committee in self._vbc_committees():
			committee_head_values = head_returns[committee]
			finite_state = torch.isfinite(committee_head_values).all(dim=(0, 2))
			rank_values = torch.nan_to_num(
				committee_head_values, nan=-1e9, posinf=-1e9, neginf=-1e9
			)
			boundary_score = self._elite_vote_risk(rank_values, ref_elites)[:, 0]
			boundary_score = torch.where(finite_state, boundary_score, torch.ones_like(boundary_score))
			committee_values = rank_values.mean(dim=0)
			prediction = committee_values[:, 0]
			target = target_heads[committee].mean(dim=0)
			scale = committee_values.std(dim=1, unbiased=False).clamp_min(1e-6)
			normalized_overestimate = (prediction - target).clamp_min(0) / scale
			valid_residual = finite_state & torch.isfinite(target) & torch.isfinite(normalized_overestimate)
			bad = (~valid_residual) | (normalized_overestimate > self.cfg.vbc_residual_tolerance)
			self._append_vbc_observations(boundary_score, bad, selected_task)
		self._refresh_vbc_thresholds()

	@torch.no_grad()
	def _td_target(self, next_z, reward, terminated, task):
		"""
		Compute the TD-target from a reward and the observation at the following time step.

		Args:
			next_z (torch.Tensor): Latent state at the following time step.
			reward (torch.Tensor): Reward at the current time step.
			terminated (torch.Tensor): Termination signal at the current time step.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: TD-target.
		"""
		action, _ = self.model.pi(next_z, task)
		discount = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
		if self.cfg.independent_q_targets:
			q_logits = self.model.Q(next_z, action, task, return_type='all', target=True)
			q_values = math.two_hot_inv(q_logits, self.cfg)
			return reward.unsqueeze(0) + (
				discount * (1-terminated)
			).unsqueeze(0) * q_values
		return reward + discount * (1-terminated) * self.model.Q(next_z, action, task, return_type='min', target=True)

	def _update(self, obs, action, reward, terminated, task=None):
		# Compute targets
		with torch.no_grad():
			next_z = self.model.encode(obs[1:], task)
			td_targets = self._td_target(next_z, reward, terminated, task)

		# Prepare for update
		self.model.train()

		# Latent rollout
		zs = torch.empty(self.cfg.horizon+1, self.cfg.batch_size, self.cfg.latent_dim, device=self.device)
		z = self.model.encode(obs[0], task)
		zs[0] = z
		consistency_loss = 0
		for t, (_action, _next_z) in enumerate(zip(action.unbind(0), next_z.unbind(0))):
			z = self.model.next(z, _action, task)
			consistency_loss = consistency_loss + F.mse_loss(z, _next_z) * self.cfg.rho**t
			zs[t+1] = z

		# Predictions
		_zs = zs[:-1]
		qs = self.model.Q(_zs, action, task, return_type='all')
		reward_preds = self.model.reward(_zs, action, task)
		if self.cfg.episodic:
			termination_pred = self.model.termination(zs[1:], task, unnormalized=True)

		# Compute losses
		reward_loss, value_loss = 0, 0
		for t, (rew_pred_t, reward_t) in enumerate(zip(reward_preds.unbind(0), reward.unbind(0))):
			reward_loss = reward_loss + math.soft_ce(rew_pred_t, reward_t, self.cfg).mean() * self.cfg.rho**t
			q_t = qs[:, t]
			for head, q_head_t in enumerate(q_t.unbind(0)):
				target_t = td_targets[head, t] if self.cfg.independent_q_targets else td_targets[t]
				value_loss = value_loss + math.soft_ce(q_head_t, target_t, self.cfg).mean() * self.cfg.rho**t

		consistency_loss = consistency_loss / self.cfg.horizon
		reward_loss = reward_loss / self.cfg.horizon
		if self.cfg.episodic:
			termination_loss = F.binary_cross_entropy_with_logits(termination_pred, terminated)
		else:
			termination_loss = 0.
		value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
		total_loss = (
			self.cfg.consistency_coef * consistency_loss +
			self.cfg.reward_coef * reward_loss +
			self.cfg.termination_coef * termination_loss +
			self.cfg.value_coef * value_loss
		)

		# Update model
		total_loss.backward()
		grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
		self.optim.step()
		self.optim.zero_grad(set_to_none=True)

		# Update policy
		pi_info = self.update_pi(zs.detach(), task)

		# Update target Q-functions
		self.model.soft_update_target_Q()

		# Return training statistics
		self.model.eval()
		info = TensorDict({
			"consistency_loss": consistency_loss,
			"reward_loss": reward_loss,
			"value_loss": value_loss,
			"termination_loss": termination_loss,
			"total_loss": total_loss,
			"grad_norm": grad_norm,
		})
		if self.cfg.episodic:
			info.update(math.termination_statistics(torch.sigmoid(termination_pred[-1]), terminated[-1]))
		info.update(pi_info)
		return info.detach().mean()

	def update(self, buffer):
		"""
		Main update function. Corresponds to one iteration of model learning.

		Args:
			buffer (common.buffer.Buffer): Replay buffer.

		Returns:
			dict: Dictionary of training statistics.
		"""
		obs, action, reward, terminated, task = buffer.sample()
		kwargs = {}
		if task is not None:
			kwargs["task"] = task
		self.model.eval()
		if self._vbc_update_due():
			self._update_vbc(obs, action, reward, terminated, task)
		self._vbc_update_calls.add_(1)
		torch.compiler.cudagraph_mark_step_begin()
		return self._update(obs, action, reward, terminated, **kwargs)
