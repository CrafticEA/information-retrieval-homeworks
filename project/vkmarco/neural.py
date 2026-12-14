"""Fine-tune a single cross-encoder and average adjacent checkpoints."""
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .ranking import SEED, ndcg_queries

BASE = "MTSAIR/RuModernBertBase"
REVISION = "0349fc55356f1de8db5ddc16e259048f881eab05"
TRAIN_LENGTH = 160
INFER_LENGTH = 224
GROUP_WIDTH = 6
TRAIN_BATCH = 48
INFER_BATCH = 96


def load_model(source, device):
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    config = AutoConfig.from_pretrained(source, revision=REVISION, num_labels=1)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=REVISION, config=config, attn_implementation="sdpa",
    ).to(device)
    return tokenizer, model


def configure_torch():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def score_batch(tokenizer, model, pairs, queries, passages, rows, length, device):
    query_texts = [queries[pairs[row][0]][:400] for row in rows]
    documents = []
    for row in rows:
        title, lead, passage = passages[row]
        text = lead[:170] + " … " + passage if passage else lead
        documents.append(title + "\n" + text)
    batch = tokenizer(query_texts, documents, padding=True, truncation=True, max_length=length,
                      pad_to_multiple_of=8, return_tensors="pt").to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(**batch).logits.flatten().float()


@torch.inference_mode()
def predict(tokenizer, model, pairs, queries, passages, groups, device, length=INFER_LENGTH):
    model.eval()
    result = np.zeros(len(pairs), dtype=np.float32)

    def text_length(row):
        title, lead, passage = passages[row]
        return len(title) + min(170, len(lead)) + len(passage)

    order = sorted(np.concatenate(groups), key=text_length)
    for start in range(0, len(order), INFER_BATCH):
        rows = order[start:start + INFER_BATCH]
        result[rows] = score_batch(tokenizer, model, pairs, queries, passages, rows, length, device).cpu().numpy()
        if start and start % (INFER_BATCH * 400) == 0:
            print(f"MTS: {start:,}/{len(order):,} pairs", flush=True)
    return result


def sampled_groups(groups, labels, rng):
    result = []
    for group in groups:
        grades = labels[group]
        if grades.min() == grades.max() or len(group) < GROUP_WIDTH:
            continue
        selected = [rng.choice(group[grades == grade]) for grade in np.unique(grades)]
        rest = np.setdiff1d(group, selected)
        selected.extend(rng.choice(rest, size=GROUP_WIDTH - len(selected), replace=False))
        result.append(selected)
    return np.array(result, dtype=np.int32)[rng.permutation(len(result))]


def ranking_loss(outputs, truth):
    gains = torch.exp2(truth) - 1
    targets = gains / gains.sum(dim=1, keepdim=True).clamp_min(1)
    list_loss = -(targets * F.log_softmax(outputs, dim=1)).sum(dim=1).mean()
    ordinal_loss = F.binary_cross_entropy_with_logits(outputs, truth / 3)
    differences = outputs[:, :, None] - outputs[:, None, :]
    ranks = outputs.detach().argsort(dim=1, descending=True).argsort(dim=1)
    discounts = (ranks + 2).float().log2().reciprocal()
    weights = (gains[:, :, None] - gains[:, None, :]).abs()
    weights *= (discounts[:, :, None] - discounts[:, None, :]).abs()
    weights *= truth[:, :, None] > truth[:, None, :]
    lambda_loss = (weights * F.softplus(-differences)).sum() / weights.sum().clamp_min(1e-8)
    return list_loss + .5 * ordinal_loss + lambda_loss


def fine_tune(tokenizer, model, data, train, tune, device, *, continuation=False):
    pairs, queries, passages, labels = data
    epochs, lr = (1, 1e-5) if continuation else (2, 3e-5)
    rng = np.random.default_rng(SEED + int(continuation))
    evaluation = tune if continuation else [tune[i] for i in rng.permutation(len(tune))[:500]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.015, fused=device.type == "cuda")
    best_score = -1.0
    group_batch = TRAIN_BATCH // GROUP_WIDTH
    for epoch in range(1, epochs + 1):
        model.train()
        samples = sampled_groups(train, labels, rng)
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(samples), group_batch):
            rows = samples[start:start + group_batch].flatten()
            scores = score_batch(tokenizer, model, pairs, queries, passages, rows, TRAIN_LENGTH, device)
            grades = torch.as_tensor(labels[rows], device=device, dtype=torch.float32)
            loss = ranking_loss(scores.view(-1, GROUP_WIDTH), grades.view(-1, GROUP_WIDTH))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if start % 1600 == 0:
                print(f"MTS epoch {epoch}: {start:,}/{len(samples):,} queries", flush=True)
        values = predict(tokenizer, model, pairs, queries, passages, evaluation, device, TRAIN_LENGTH)
        score = float(ndcg_queries(labels, values, evaluation).mean())
        print(f"MTS epoch {epoch}: nDCG@10={score:.6f}, {time.monotonic()-started:.0f}s", flush=True)
        if score > best_score:
            best_score = score
            best = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    return best


def train_and_average(source, data, train, tune):
    device = configure_torch()
    tokenizer, model = load_model(source, device)
    first = fine_tune(tokenizer, model, data, train, tune, device)

    # Restart AdamW and the sampling RNG for the continuation stage.
    configure_torch()
    model.load_state_dict(first)
    second = fine_tune(tokenizer, model, data, train, tune, device, continuation=True)
    for name, tensor in first.items():
        other = second[name]
        if tensor.is_floating_point():
            tensor.copy_(torch.lerp(tensor.float(), other.float(), .5))
        elif not torch.equal(tensor, other):
            raise ValueError(f"Incompatible checkpoint buffer {name}")
    return first
