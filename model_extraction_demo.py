"""
Stage 2 demo: query-based model extraction / distillation.

Stage 1 (validate_figure1_intel.py, following the Energon paper) shows how
a GPU power side-channel can leak a victim model's *architecture*
(layer counts, attention heads, embedding size, ...) without any query
access at all.

Stage 2 (this script) is the complementary, well-established attack:
given only black-box query access to a victim model (inputs in,
predictions out - no internals, no gradients, no weights), an attacker
trains a *substitute* model that mimics the victim's input/output
behavior. In a real attack, the substitute's architecture would be chosen
using the info leaked in Stage 1. Here we deliberately give the substitute
a *smaller, different* architecture than the victim to show that an exact
architecture match is not required for high-fidelity extraction.

Pipeline:
  1. Train a "victim" transformer classifier on a synthetic sequence task
     (the attacker never sees this training data or these labels).
  2. Treat the victim as a black box: send it random query inputs and
     record its output probabilities (soft labels) - this is the ONLY
     information the attacker uses.
  3. Train a "substitute" model via distillation on (query, victim_output)
     pairs - no ground-truth labels used.
  4. Evaluate on a held-out labeled test set:
       - Victim accuracy (true labels)            <- upper bound
       - Substitute accuracy (true labels)        <- quality of the steal
       - Fidelity = agreement(substitute, victim) <- the actual extraction metric
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


VOCAB_SIZE = 10
SEQ_LEN = 16


def make_dataset(n, device):
    x = torch.randint(0, VOCAB_SIZE, (n, SEQ_LEN), device=device)
    # Synthetic task: does the sequence contain >= 2 tokens equal to 0?
    y = (x == 0).sum(dim=1).ge(2).long()
    return x, y


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward,
                 num_classes=2, max_len=SEQ_LEN):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        h = self.embedding(x) + self.pos_encoding[: x.size(1)]
        h = self.encoder(h)
        h = h.mean(dim=1)
        return self.classifier(h)


def train_supervised(model, x, y, epochs, batch_size, lr):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.size(0)
    for epoch in range(epochs):
        perm = torch.randperm(n, device=x.device)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * idx.numel()
        print(f"  epoch {epoch + 1}/{epochs}  loss={total_loss / n:.4f}")


def train_distillation(substitute, x, soft_targets, epochs, batch_size, lr, temperature):
    substitute.train()
    opt = torch.optim.Adam(substitute.parameters(), lr=lr)
    n = x.size(0)
    for epoch in range(epochs):
        perm = torch.randperm(n, device=x.device)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = substitute(x[idx])
            log_probs = F.log_softmax(logits / temperature, dim=-1)
            loss = F.kl_div(log_probs, soft_targets[idx], reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * idx.numel()
        print(f"  epoch {epoch + 1}/{epochs}  KD loss={total_loss / n:.4f}")


@torch.no_grad()
def query_victim(victim, x, temperature, batch_size=512):
    """The ONLY function the 'attacker' is allowed to call on the victim."""
    victim.eval()
    outs = []
    for i in range(0, x.size(0), batch_size):
        logits = victim(x[i:i + batch_size])
        outs.append(F.softmax(logits / temperature, dim=-1))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def predict(model, x, batch_size=512):
    model.eval()
    preds = []
    for i in range(0, x.size(0), batch_size):
        preds.append(model(x[i:i + batch_size]).argmax(-1))
    return torch.cat(preds)


def main():
    if torch.xpu.is_available():
        device = torch.device("xpu")
        print(f"Using device: XPU - {torch.xpu.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")

    torch.manual_seed(0)

    x_train, y_train = make_dataset(5000, device)   # victim's training data (private)
    x_query, _ = make_dataset(5000, device)         # attacker's query budget (unlabeled)
    x_test, y_test = make_dataset(2000, device)      # held-out, for evaluation only

    # ---- Train the victim normally, with ground-truth labels ----
    print("\n[Victim] training on labeled data (2 enc layers, 4 heads, d_model=128) ...")
    victim = TransformerClassifier(
        VOCAB_SIZE, d_model=128, nhead=4, num_layers=2, dim_feedforward=256
    ).to(device)
    train_supervised(victim, x_train, y_train, epochs=10, batch_size=128, lr=1e-3)

    victim_preds = predict(victim, x_test)
    victim_acc = (victim_preds == y_test).float().mean().item()
    print(f"[Victim] test accuracy: {victim_acc:.3f}")

    # ---- Attacker: black-box queries only, no labels, smaller/different arch ----
    print("\n[Attacker] querying victim as a black box "
          f"({x_query.size(0)} random inputs, soft-label outputs only) ...")
    temperature = 2.0
    soft_labels = query_victim(victim, x_query, temperature=temperature)

    print("[Attacker] training substitute via distillation "
          "(1 enc layer, 2 heads, d_model=64 - smaller than victim) ...")
    substitute = TransformerClassifier(
        VOCAB_SIZE, d_model=64, nhead=2, num_layers=1, dim_feedforward=128
    ).to(device)
    train_distillation(substitute, x_query, soft_labels,
                        epochs=20, batch_size=128, lr=1e-3, temperature=temperature)

    sub_preds = predict(substitute, x_test)
    sub_acc = (sub_preds == y_test).float().mean().item()
    fidelity = (sub_preds == victim_preds).float().mean().item()

    print("\n=== Summary ===")
    print(f"Victim accuracy (vs ground truth):     {victim_acc:.3f}")
    print(f"Substitute accuracy (vs ground truth): {sub_acc:.3f}")
    print(f"Fidelity (substitute agrees w/ victim):{fidelity:.3f}")
    print("\nNote: the substitute never saw a ground-truth label - it was")
    print("trained purely on the victim's own predictions to random queries.")


if __name__ == "__main__":
    main()
