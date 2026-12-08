import copy
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np


class RIPO:
    def __init__(
        self,
        network,
        lr=2.5e-4,
        clip_coef=0.2,
        beta=0.0,
        ent_coef=0.01,
        max_grad_norm=0.5,
        delta=0.05,
        ratio_min=0.5,
        ratio_max=10.0,
    ):
        self.network = network
        self.lr = lr
        self.clip_coef = clip_coef
        self.beta = beta
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.optimizer = optim.Adam(network.parameters(), lr=lr, eps=1e-5)

        # 加入self.ref_network，若self.beta>0,则需要KL,复制当前network作为ref_network
        self.ref_network = None
        if self.beta > 0:
            self.ref_network = copy.deepcopy(network)
            self.ref_network.eval()
            for param in self.ref_network.parameters():
                param.requires_grad_(False)
        self.delta = delta
        self.ratio_min = ratio_min
        self.ratio_max = ratio_max

    def update(
        self,
        b_state,
        b_actions,
        b_logprobs,
        b_advantages,
        b_weights,
        batch_size,
        minibatch_size,
        update_epochs,
    ):
        # 在开始计算ref_network的logprob
        if self.beta > 0:
            with torch.no_grad():
                _, ref_log_prob, _ = self.ref_network.get_action_logprob_and_entropy(
                    b_state, b_actions
                )
        b_inds = np.arange(batch_size)
        for epoch in range(update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start : start + minibatch_size]
                mb_weights = b_weights[mb_inds]
                _, newlogprob, entropy = self.network.get_action_logprob_and_entropy(
                    b_state[mb_inds], b_actions.long()[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                # RIPO截断
                # 计算epsilon
                pi_old = b_logprobs[mb_inds].exp().clamp(min=1e-8)
                epsilon_i_t = torch.sqrt(self.delta / pi_old)

                # 计算截断上下界
                lower_clip = torch.clamp(1 - epsilon_i_t, min=self.ratio_min)
                higher_clip = torch.clamp(1 + epsilon_i_t, max=self.ratio_max)

                mb_adv = b_advantages[mb_inds]
                actor_loss1 = -ratio * mb_adv
                actor_loss2 = -mb_adv * torch.clamp(ratio, lower_clip, higher_clip)

                # 改为全局平均
                total_weight = mb_weights.sum().clamp(min=1.0)
                actor_loss = (
                    torch.max(actor_loss1, actor_loss2) * mb_weights
                ).sum() / total_weight

                entropy_loss = (entropy * mb_weights).sum() / total_weight

                kl_loss = 0.0
                if self.beta > 0:
                    u_t = ref_log_prob[mb_inds] - newlogprob
                    kl = u_t.exp() - u_t - 1
                    kl_loss = (mb_weights * kl).sum() / total_weight

                loss = actor_loss + kl_loss * self.beta - entropy_loss * self.ent_coef

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
