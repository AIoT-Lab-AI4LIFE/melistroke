import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint


class ODEFunc(nn.Module):
    """
    f_theta(h(t), t) with 2-layer MLP (paper: two FC + ReLU).
    Scales dh/dt by per-sample delta_t to support irregular steps.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.delta_t = None

    def forward(self, t, h):
        dh = self.net(h)
        if self.delta_t is not None:
            dh = dh * self.delta_t
        return dh


class ContinuousTimeODE(nn.Module):
    """ODE-RNN update with gaps divided by time_scale inside the solver.

    max_delta_t is in the input time unit; step_size bounds a solver step
    after scaling. For hourly input, time_scale=24 expresses ODE time in days.
    """
    def __init__(self, input_dim, hidden_dim, solver="dopri5", atol=1e-3, rtol=1e-3,
                 max_delta_t=None, time_scale=1.0, step_size=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.solver = solver
        self.atol = atol
        self.rtol = rtol
        self.max_delta_t = max_delta_t
        self.time_scale = float(time_scale)
        self.step_size = None if step_size is None else float(step_size)
        if not math.isfinite(self.time_scale) or self.time_scale <= 0:
            raise ValueError("ODE time_scale must be finite and positive.")
        if self.step_size is not None and (not math.isfinite(self.step_size) or self.step_size <= 0):
            raise ValueError("ODE step_size must be finite and positive.")

        self.ode_func = ODEFunc(hidden_dim)
        self.rnn_cell = nn.GRUCell(input_size=input_dim, hidden_size=hidden_dim)

    def forward(self, features, times, mask):
        """
        features: (B, T, F)
        times: (B, T) in the dataset time unit, before time_scale
        mask: (B, T) 1 for valid, 0 for padding
        """
        batch_size, seq_len, _ = features.shape
        device = features.device
        dtype = features.dtype

        h_t = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        integration_time = torch.tensor([0.0, 1.0], device=device, dtype=dtype)

        h_trajectory = []
        for i in range(seq_len):
            if i == 0:
                h_t_minus = h_t
            else:
                delta_t = (times[:, i] - times[:, i - 1])
                valid = mask[:, i] * mask[:, i - 1]
                delta_t = delta_t * valid
                delta_t = torch.clamp(delta_t, min=0.0)
                if self.max_delta_t is not None:
                    delta_t = torch.clamp(delta_t, max=self.max_delta_t)
                # Clip in the dataset unit, then express time in the ODE unit.
                # For eICU, hours / 24 means an ordinary 4h gap is 1/6 of a day.
                delta_t = delta_t / self.time_scale

                if torch.all(delta_t == 0):
                    h_t_minus = h_t
                else:
                    self.ode_func.delta_t = delta_t.unsqueeze(1)
                    options = None
                    if self.step_size is not None:
                        # The vector field is scaled by delta_t over [0, 1].
                        # Bound the effective step for the largest gap in the
                        # batch, rather than taking one RK4 step for the gap.
                        bound = min(1.0, self.step_size / float(delta_t.max().detach()))
                        if self.solver in {
                            "euler", "midpoint", "rk4", "explicit_adams",
                            "implicit_adams", "fixed_adams", "heun2", "heun3",
                        }:
                            options = {"step_size": bound}
                        elif self.solver in {"dopri5", "dopri8", "bosh3", "fehlberg2", "adaptive_heun"}:
                            options = {"max_step": bound}
                        else:
                            raise ValueError(f"ODE step_size is unsupported for solver={self.solver!r}.")
                    h_t_minus = odeint(
                        self.ode_func,
                        h_t,
                        integration_time,
                        method=self.solver,
                        atol=self.atol,
                        rtol=self.rtol,
                        options=options,
                    )[1]

            h_t_plus = self.rnn_cell(features[:, i, :], h_t_minus)
            m = mask[:, i].unsqueeze(1)
            h_t = torch.where(m.bool(), h_t_plus, h_t_minus)
            h_trajectory.append(h_t.unsqueeze(1))

        return torch.cat(h_trajectory, dim=1)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha=0.2, concat=True):
        super().__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        """
        h: (B, N, Fin)
        adj: (N, N) or (B, N, N)
        """
        Wh = self.W(h)
        B, N, F_out = Wh.size()

        # Efficient GAT attention: e_ij = a_src^T Wh_i + a_dst^T Wh_j
        a_src = self.a[:F_out, :]
        a_dst = self.a[F_out:, :]
        f1 = torch.matmul(Wh, a_src)  # (B, N, 1)
        f2 = torch.matmul(Wh, a_dst)  # (B, N, 1)
        e = self.leakyrelu(f1 + f2.transpose(1, 2))  # (B, N, N)

        if adj.dim() == 2:
            adj_exp = adj.unsqueeze(0).expand(B, -1, -1)
        else:
            adj_exp = adj

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj_exp > 0, e, zero_vec)
        attention = F.softmax(attention, dim=-1)
        attention = F.dropout(attention, self.dropout, training=self.training)

        h_prime = torch.bmm(attention, Wh)
        if self.concat:
            return F.elu(h_prime), attention
        return h_prime, attention


class MultiHeadGAT(nn.Module):
    def __init__(self, n_features, hidden_dim, dropout, n_heads):
        super().__init__()
        self.dropout = dropout
        self.attentions = nn.ModuleList(
            [
                GraphAttentionLayer(n_features, hidden_dim, dropout=dropout, concat=True)
                for _ in range(n_heads)
            ]
        )
        self.out_att = GraphAttentionLayer(
            hidden_dim * n_heads, hidden_dim, dropout=dropout, concat=False
        )

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        x_concat = torch.cat([att(x, adj)[0] for att in self.attentions], dim=-1)
        x_concat = F.dropout(x_concat, self.dropout, training=self.training)
        h_gat, attention_weights = self.out_att(x_concat, adj)
        return h_gat, attention_weights


class ODEGATClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        static_dim: int,
        num_classes: int,
        ode_hidden: int,
        gat_hidden: int,
        gat_heads: int,
        gat_dropout: float,
        mlp_hidden,
        mlp_dropout: float,
        solver: str = "dopri5",
        atol: float = 1e-3,
        rtol: float = 1e-3,
        max_delta_t: float | None = None,
        time_scale: float = 1.0,
        step_size: float | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim

        self.ode = ContinuousTimeODE(
            input_dim=input_dim,
            hidden_dim=ode_hidden,
            solver=solver,
            atol=atol,
            rtol=rtol,
            max_delta_t=max_delta_t,
            time_scale=time_scale,
            step_size=step_size,
        )

        self.node_encoder = nn.Linear(1, gat_hidden)
        self.gat = MultiHeadGAT(
            n_features=gat_hidden,
            hidden_dim=gat_hidden,
            dropout=gat_dropout,
            n_heads=gat_heads,
        )

        fusion_in = ode_hidden + gat_hidden + static_dim
        if isinstance(mlp_hidden, (list, tuple)):
            hidden_dims = list(mlp_hidden)
        else:
            hidden_dims = [int(mlp_hidden)]

        layers = []
        in_dim = fusion_in
        for hdim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hdim),
                    nn.LayerNorm(hdim),
                    nn.ReLU(),
                    nn.Dropout(mlp_dropout),
                ]
            )
            in_dim = hdim
        layers.append(nn.Linear(in_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

        self.adj_matrix = None

    def set_adj_matrix(self, adj_matrix: torch.Tensor):
        self.adj_matrix = adj_matrix

    def forward(self, x_seq, lengths, x_static=None, times=None):
        """
        x_seq: (B, T, F)
        lengths: (B,)
        times: (B, T) or None
        """
        B, T, F = x_seq.shape
        device = x_seq.device
        if times is None:
            base = torch.arange(T, device=device, dtype=x_seq.dtype)
            times = base.unsqueeze(0).repeat(B, 1)

        mask = (torch.arange(T, device=device)[None, :] < lengths[:, None]).float()

        h_ode = self.ode(x_seq, times, mask)

        if self.adj_matrix is None:
            raise RuntimeError("adj_matrix is not set for ODE-GAT model")
        adj = self.adj_matrix.to(device)

        x_nodes = x_seq.view(B * T, F, 1)
        node_embeds = self.node_encoder(x_nodes)
        adj_batch = adj.unsqueeze(0).expand(B * T, -1, -1)
        h_gat_nodes, attention_weights = self.gat(node_embeds, adj_batch)
        h_gat = h_gat_nodes.mean(dim=1).view(B, T, -1)

        attention_weights = attention_weights.view(B, T, F, F)

        if x_static is not None:
            static_expand = x_static.unsqueeze(1).repeat(1, T, 1)
            z = torch.cat([h_ode, h_gat, static_expand], dim=-1)
        else:
            z = torch.cat([h_ode, h_gat], dim=-1)

        z_flat = z.view(B * T, -1)
        logits = self.classifier(z_flat).view(B, T, -1)

        return logits, h_ode, attention_weights
