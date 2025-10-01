from typing import Callable, Iterable, Tuple

import torch
from torch.optim import Optimizer


class AdamW(Optimizer):
    def __init__(
            self,
            params: Iterable[torch.nn.parameter.Parameter],
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            weight_decay: float = 0.0,
            correct_bias: bool = True,
            max_grad_norm: float = None,
    ):
        if lr < 0.0:
            raise ValueError("Invalid learning rate: {} - should be >= 0.0".format(lr))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter: {} - should be in [0.0, 1.0[".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter: {} - should be in [0.0, 1.0[".format(betas[1]))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {} - should be >= 0.0".format(eps))
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, correct_bias=correct_bias, max_grad_norm=max_grad_norm)
        super().__init__(params, defaults)

    def step(self, closure: Callable = None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            params_with_grad = [p for p in group["params"] if p.grad is not None]
            if not params_with_grad:
                continue

            max_grad_norm = group['max_grad_norm']
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(params_with_grad, max_grad_norm)

            alpha = group["lr"]
            beta_1, beta_2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            correct_bias = group["correct_bias"]

            for p in group['params']:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:  
                    raise RuntimeError("Adam does not support sparse gradients, please consider SparseAdam instead")

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['v'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                m = state['m']
                v = state['v']

                with torch.no_grad():
                    state['step'] += 1
                    step = state['step']

                    m = beta_1 * m + (1 - beta_1) * grad
                    v = beta_2 * v + (1 - beta_2) * grad * grad

                    if correct_bias:
                        bias_correction1 = 1 - beta_1 ** step
                        bias_correction2 = 1 - beta_2 ** step
                        m_hat = m / bias_correction1
                        v_hat = v / bias_correction2
                    else:
                        m_hat = m
                        v_hat = v

                    denom = v_hat.sqrt() + eps
                    p.data = p.data - alpha * (m_hat / denom)
                    if weight_decay != 0:
                        p.data = p.data - alpha * weight_decay * p.data

                state['m'] = m
                state['v'] = v

        return loss
