from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class KEDGNValueEncoder(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, int(output_dim)),
            nn.ReLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.encoder(values.unsqueeze(-1))


class KEDGNTimeEncoder(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        embed_dim = int(embed_dim)
        if embed_dim < 2:
            raise ValueError("KEDGN time embedding dimension must be >= 2.")
        self.periodic = nn.Linear(1, embed_dim - 1)
        self.linear = nn.Linear(1, 1)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        if times.dim() == 2:
            times = times.unsqueeze(-1).unsqueeze(-1)
        elif times.dim() == 3:
            times = times.unsqueeze(-1)
        else:
            raise ValueError(f"Expected times with shape [B,T] or [B,T,V], got {tuple(times.shape)}.")
        return torch.cat([self.linear(times), torch.sin(self.periodic(times))], dim=-1)


class KEDGNMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class KEDGNVariableParamLinear(nn.Module):
    """Variable-specific linear layer parameterized by semantic query vectors.

    This follows KEDGN's MLP_Param block: a query vector selects a per-variable
    linear map from a shared weight pool.
    """

    def __init__(self, input_dim: int, output_dim: int, query_dim: int):
        super().__init__()
        self.weight_pool = nn.Parameter(torch.empty(int(query_dim), int(input_dim), int(output_dim)))
        self.bias_pool = nn.Parameter(torch.empty(int(query_dim), int(output_dim)))
        nn.init.xavier_uniform_(self.weight_pool)
        nn.init.xavier_uniform_(self.bias_pool)

    def forward(self, x: torch.Tensor, query_vectors: torch.Tensor) -> torch.Tensor:
        weights = torch.einsum("nq,qio->nio", query_vectors, self.weight_pool)
        bias = torch.einsum("nq,qo->no", query_vectors, self.bias_pool)
        return torch.bmm(x.unsqueeze(1), weights).squeeze(1) + bias


class KEDGNGraphGRUCell(nn.Module):
    def __init__(self, hidden_dim: int, query_dim: int):
        super().__init__()
        hidden_dim = int(hidden_dim)
        gate_input = 2 * hidden_dim + 1
        self.update_gate = KEDGNVariableParamLinear(gate_input, hidden_dim, int(query_dim))
        self.reset_gate = KEDGNVariableParamLinear(gate_input, hidden_dim, int(query_dim))
        self.candidate_gate = KEDGNVariableParamLinear(gate_input, hidden_dim, int(query_dim))

    def forward(
        self,
        x_aug: torch.Tensor,
        h: torch.Tensor,
        query_vectors: torch.Tensor,
        adj: torch.Tensor,
        observed_idx: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        batch_idx, node_idx = observed_idx
        if batch_idx.numel() == 0:
            return h

        combined = torch.cat([x_aug, h], dim=-1)
        combined = torch.bmm(adj, combined)
        selected_combined = combined[batch_idx, node_idx]
        selected_query = query_vectors[batch_idx, node_idx]
        selected_h = h[batch_idx, node_idx]

        reset = torch.sigmoid(self.reset_gate(selected_combined, selected_query))
        update = torch.sigmoid(self.update_gate(selected_combined, selected_query))

        h_reset = h.clone()
        h_reset[batch_idx, node_idx] = reset * selected_h
        combined_new = torch.cat([x_aug, h_reset], dim=-1)
        candidate = torch.tanh(self.candidate_gate(combined_new[batch_idx, node_idx], selected_query))

        h_next = h.clone()
        h_next[batch_idx, node_idx] = (1.0 - update) * selected_h + update * candidate
        return h_next


class KEDGNDynamicGraphRNN(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_variables: int,
        rarity_alpha: float = 1.0,
        query_dim: int = 5,
        node_emb_dim: int = 16,
        plm_rep_dim: int = 768,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_variables = int(num_variables)
        self.rarity_alpha = float(rarity_alpha)
        self.gated_update = KEDGNGraphGRUCell(self.hidden_dim, int(query_dim))
        self.rarity_weight = nn.Parameter(torch.randn(self.num_variables, self.num_variables))
        self.query_projection = KEDGNMLP(int(plm_rep_dim), 2 * self.hidden_dim, int(query_dim))
        self.node_projection = KEDGNMLP(int(plm_rep_dim), 2 * self.hidden_dim, int(node_emb_dim))

    def forward(
        self,
        obs_emb: torch.Tensor,
        observed_mask: torch.Tensor,
        lengths: torch.Tensor,
        avg_interval: torch.Tensor,
        variable_reps: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, steps, num_variables, _ = obs_emb.shape
        if num_variables != self.num_variables:
            raise ValueError(f"KEDGN expected {self.num_variables} variables, got {num_variables}.")

        device = obs_emb.device
        dtype = obs_emb.dtype
        observed_mask = observed_mask.to(device=device, dtype=dtype)
        lengths = lengths.to(device=device).long().view(-1)

        h = obs_emb.new_zeros((batch_size, num_variables, self.hidden_dim))
        output = obs_emb.new_zeros((batch_size, num_variables, self.hidden_dim))
        eye = torch.eye(num_variables, device=device, dtype=dtype).unsqueeze(0)

        variable_reps = variable_reps.to(device=device, dtype=dtype)
        variable_reps = variable_reps.unsqueeze(0).expand(batch_size, -1, -1)
        query_vectors = self.query_projection(variable_reps)

        node_embeddings = F.normalize(self.node_projection(variable_reps), p=2, dim=-1)
        semantic_adj = torch.softmax(torch.bmm(node_embeddings, node_embeddings.transpose(1, 2)), dim=-1)

        total_observed = observed_mask.sum(dim=1)
        max_steps = int(lengths.max().item()) if lengths.numel() else 0
        for step in range(max_steps):
            valid_step = step < lengths
            cur_mask = (observed_mask[:, step] > 0.5) & valid_step.unsqueeze(-1)
            cur_obs = obs_emb[:, step]
            cur_avg_interval = avg_interval[:, step].to(device=device, dtype=dtype)

            rarity_score = self.rarity_alpha * torch.tanh(cur_avg_interval / (total_observed + 1.0))
            rarity_row = rarity_score.unsqueeze(2).expand(-1, -1, num_variables)
            rarity_col = rarity_score.unsqueeze(1).expand(-1, num_variables, -1)
            rarity_matrix = -self.rarity_weight.to(dtype=dtype).unsqueeze(0) * torch.abs(rarity_row - rarity_col)

            adj_mask = (cur_mask.unsqueeze(1) & cur_mask.unsqueeze(2)).to(dtype=dtype)
            cur_adj = semantic_adj * (1.0 + rarity_matrix) * adj_mask * (1.0 - eye) + eye

            observed_idx = torch.where(cur_mask)
            if observed_idx[0].numel() > 0:
                x_aug = torch.cat([cur_obs, rarity_score.unsqueeze(-1)], dim=-1)
                h = self.gated_update(x_aug, h, query_vectors, cur_adj, observed_idx)

            ended = torch.where(step == (lengths - 1))[0]
            if ended.numel() > 0:
                output[ended] = h[ended]

        return output


class KEDGNClassifier(nn.Module):
    """KEDGN adapted to masked multi-horizon stroke prediction.

    The architecture keeps the core KEDGN forward path: semantic variable
    embeddings generate both variable-specific recurrent parameters and a
    semantic graph, while observed variables are updated through a rarity-aware
    graph recurrent cell without imputing missing variables.
    """

    def __init__(
        self,
        num_variables: int,
        num_horizons: int,
        hidden_dim: int = 12,
        static_dim: int = 0,
        classifier_hidden: int = 200,
        rarity_alpha: float = 1.0,
        query_vector_dim: int = 5,
        node_emb_dim: int = 16,
        plm_rep_dim: int = 768,
        variable_reps: torch.Tensor | None = None,
        use_static: bool = True,
    ):
        super().__init__()
        self.num_variables = int(num_variables)
        self.num_horizons = int(num_horizons)
        self.hidden_dim = int(hidden_dim)
        self.static_dim = int(static_dim) if use_static else 0

        self.value_encoder = KEDGNValueEncoder(self.hidden_dim)
        self.time_encoder = KEDGNTimeEncoder(self.hidden_dim)
        self.type_embedding = nn.Embedding(self.num_variables, self.hidden_dim)
        self.dynamic_rnn = KEDGNDynamicGraphRNN(
            hidden_dim=self.hidden_dim,
            num_variables=self.num_variables,
            rarity_alpha=float(rarity_alpha),
            query_dim=int(query_vector_dim),
            node_emb_dim=int(node_emb_dim),
            plm_rep_dim=int(plm_rep_dim),
        )

        if variable_reps is None:
            self.register_buffer("variable_reps", torch.empty(0), persistent=True)
        else:
            reps = torch.as_tensor(variable_reps, dtype=torch.float32)
            if reps.shape != (self.num_variables, int(plm_rep_dim)):
                raise ValueError(
                    f"variable_reps must have shape {(self.num_variables, int(plm_rep_dim))}, got {tuple(reps.shape)}."
                )
            self.register_buffer("variable_reps", reps, persistent=True)

        classifier_input = self.num_variables
        if self.static_dim > 0:
            self.static_projection = nn.Linear(self.static_dim, self.num_variables)
            classifier_input += self.num_variables
        else:
            self.static_projection = None

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, int(classifier_hidden)),
            nn.ReLU(),
            nn.Linear(int(classifier_hidden), self.num_horizons),
        )

    def forward(
        self,
        values: torch.Tensor,
        observed_mask: torch.Tensor,
        lengths: torch.Tensor,
        avg_interval: torch.Tensor,
        times: torch.Tensor,
        static: torch.Tensor | None = None,
        variable_reps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if values.dim() != 3:
            raise ValueError(f"KEDGN values must have shape [B,T,V], got {tuple(values.shape)}.")
        if observed_mask.shape != values.shape:
            raise ValueError(
                f"KEDGN observed_mask shape {tuple(observed_mask.shape)} does not match values {tuple(values.shape)}."
            )

        mask = observed_mask.to(device=values.device, dtype=values.dtype)
        value_emb = self.value_encoder(values) * mask.unsqueeze(-1)
        time_emb = self.time_encoder(times.to(device=values.device, dtype=values.dtype)) * mask.unsqueeze(-1)
        type_emb = self.type_embedding.weight.unsqueeze(0).unsqueeze(0).expand(values.size(0), values.size(1), -1, -1)
        obs_emb = (value_emb + time_emb + type_emb) * mask.unsqueeze(-1)

        reps = variable_reps
        if reps is None:
            if self.variable_reps.numel() == 0:
                raise ValueError("KEDGN variable_reps were not initialized and were not provided to forward().")
            reps = self.variable_reps

        last_hidden = self.dynamic_rnn(
            obs_emb=obs_emb,
            observed_mask=mask,
            lengths=lengths,
            avg_interval=avg_interval,
            variable_reps=reps,
        )
        patient_features = last_hidden.sum(dim=-1)
        if self.static_projection is not None and static is not None:
            static_features = self.static_projection(static.to(device=values.device, dtype=values.dtype))
            patient_features = torch.cat([patient_features, static_features], dim=-1)
        return self.classifier(patient_features)
