import torch
import torch.nn as nn


def build_debias_model(model_class):
    # wraps any backbone with the Hawkes popularity model used for negative sampling and inference calibration
    class HawkesDebias(model_class):
        def __init__(self, *args, learn_rho=False, **kwargs):
            super().__init__(*args, **kwargs)
            self.learn_rho = learn_rho
            if learn_rho:
                # log rho_u per user, rho_u = 1 (the factual exposure of the base model) at init;
                # trained with the utility objective, so it is part of utility_parameters()
                self.user_log_rho = nn.Embedding(self.num_users, 1)
                nn.init.zeros_(self.user_log_rho.weight)
            self.softplus = nn.Softplus()
            # base_net -> mu(z), excitation_net -> alpha(z), both mapped from item embedding z
            self.base_net = self._build_mlp(self.embedding_k, self.embedding_k//2, self.depth)
            self.excitation_net = self._build_mlp(self.embedding_k, self.embedding_k//2, self.depth)
            self.log_beta = nn.Parameter(torch.zeros(()))
            # separate item embedding for the popularity model, decoupled from the recommender's item_embedding
            self.p_item_embedding = nn.Embedding(self.num_items, self.embedding_k)
            self.reset_parameters()

        @staticmethod
        def _build_mlp(input_dim, hidden_dim, depth):
            # small MLP with softplus output so mu/alpha stay positive
            layers = []
            in_dim = input_dim
            for _ in range(max(depth, 1)):
                layers.append(nn.Linear(in_dim, hidden_dim))
                layers.append(nn.Softplus())
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, 1, bias=False))
            return nn.Sequential(*layers)

        def reset_parameters(self):
            nn.init.normal_(self.p_item_embedding.weight, std=0.02)
            for module in list(self.base_net) + list(self.excitation_net):
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        def hawkes_parameters(self):
            # parameters of the popularity model, trained only by ell_pop
            return [
                *self.p_item_embedding.parameters(),
                *self.base_net.parameters(),
                *self.excitation_net.parameters(),
                self.log_beta,
            ]

        def utility_parameters(self):
            # everything else, i.e. the backbone recommender, trained only by the density-ratio loss
            hawkes_ids = {id(p) for p in self.hawkes_parameters()}
            return [p for p in self.parameters() if id(p) not in hawkes_ids]

        def user_rho(self, user_idx):
            # popularity exponent rho_u (shape of user_idx + [1]); 1 for every user when not learned
            if not self.learn_rho:
                return torch.ones(*user_idx.shape, 1, device=user_idx.device)
            return torch.exp(self.user_log_rho(user_idx))

        def current_beta(self):
            # decay rate beta, kept positive via softplus
            return self.softplus(self.log_beta) + 1e-6

        def prior_parameters_from_embeddings(self):
            # mu, alpha, beta for every item, used to build the negative-sampling snapshot
            z = self.p_item_embedding.weight
            mu = self.softplus(self.base_net(z)).squeeze(-1) + 1e-8
            alpha = self.softplus(self.excitation_net(z)).squeeze(-1) + 1e-8
            beta = self.current_beta()
            return mu, alpha, beta

        def prior(self, batch_items, time_delta, time_mask):
            # Hawkes intensity lambda_v(t) = mu_v + alpha_v * sum_j exp(-beta * (t - t_j)) over past events t_j < t
            # (time_delta, time_mask come from ItemEventHistory.elapsed)
            item_vec = self.p_item_embedding(batch_items)
            beta = self.current_beta()
            h = (torch.exp(-beta * time_delta) * time_mask).sum(dim=-1)
            mB, C = h.shape
            mu = self.softplus(self.base_net(item_vec)).reshape(mB, C) + 1e-8
            alpha = self.softplus(self.excitation_net(item_vec)).reshape(mB, C) + 1e-8
            return mu + alpha * h

    return HawkesDebias
