import argparse
import importlib
import os
from shutil import copyfile

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer

from vocab import Vocab
from dataset import PhoMTDataset, collate_fn

device = "cuda" if torch.cuda.is_available() else "cpu"


class WhitespaceTokenizer:
    """Tokenizer mặc định của rouge_score xóa mọi ký tự ngoài [a-z0-9],
    làm mất dấu tiếng Việt -> phải dùng tokenizer tách theo khoảng trắng."""
    def tokenize(self, text: str):
        return text.split()


rouge = RougeScorer(["rougeL"], tokenizer=WhitespaceTokenizer())


def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer):
    model.train()

    running_loss = .0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)

            loss = model(input_ids, output_ids)

            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            running_loss += loss.item()

            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()


def compute_scores(refer: str, hypo: str) -> dict:
    return {"rouge-L": rouge.score(refer, hypo)["rougeL"].fmeasure}


def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader):
    model.eval()
    results = []
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            with torch.no_grad():
                predicted_ids = model.predict(input_ids)

            refs = model.vocab.decode_sentence(output_ids, "vietnamese")
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")

            for ref, hypo in zip(refs, hypos):
                results.append({"ref": ref, "hypo": hypo, "scores": compute_scores(ref, hypo)})

            pbar.update()

    # điểm trung bình trên toàn tập
    mean_scores = {
        name: sum(r["scores"][name] for r in results) / len(results)
        for name in results[0]["scores"]
    }
    return mean_scores, results


def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))


def main(
        attn: str,
        d_model: int,
        dropout: float,
        data_path: str,
        train_path: str,
        dev_path: str,
        test_path: str,
        checkpoint_path: str = "checkpoints"):

    # Bài 2: bahdanau -> LSTM_Bahdanau_attn.py ; Bài 3: luong -> LSTM_Luong_attn.py
    module = {"bahdanau": "LSTM_Bahdanau_attn", "luong": "LSTM_Luong_attn"}[attn]
    Seq2seqLSTM = importlib.import_module(module).Seq2seqLSTM
    checkpoint_path = os.path.join(checkpoint_path, attn)

    vocab = Vocab(data_path, src_language="english", tgt_language="vietnamese")

    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True,
                                  num_workers=2, collate_fn=collate_fn)
    dev_dataloader = DataLoader(dev_dataset, batch_size=32, shuffle=False,
                                num_workers=0, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                                 num_workers=0, collate_fn=collate_fn)

    score_name = "rouge-L"

    epoch = 0
    learning_rate = 1e-3  # 0.01 quá lớn với LSTM, dễ diverge
    allowed_patience = 5
    best_score = 0
    patience = 0

    model = Seq2seqLSTM(
        d_model=d_model,
        n_encoder=3,
        n_decoder=3,
        dropout=dropout,
        vocab=vocab
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98))

    while True:
        train(epoch, model, train_dataloader, optim)

        scores, _ = evaluate_metrics(epoch, model, dev_dataloader)
        print(f"Dev scores: {scores}")
        score = scores[score_name]

        is_the_best_model = False
        if score > best_score:
            best_score = score
            patience = 0
            is_the_best_model = True
        else:
            patience += 1

        exit_train = patience == allowed_patience

        save_checkpoint({
            "epoch": epoch,
            "best_score": best_score,
            "patience": patience,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict()
        }, checkpoint_path)

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"),
                os.path.join(checkpoint_path, "best_model.pth")
            )

        if exit_train:
            break

        epoch += 1

    # đánh giá test bằng model tốt nhất trên dev
    best = torch.load(os.path.join(checkpoint_path, "best_model.pth"), map_location=device)
    model.load_state_dict(best["state_dict"])
    scores, _ = evaluate_metrics(epoch, model, test_dataloader)
    print(f"Test scores: {scores}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn", choices=["bahdanau", "luong"], required=True)
    args = parser.parse_args()

    main(
        attn=args.attn,
        d_model=256,
        dropout=0.1,
        data_path="datasets",
        train_path="datasets/small-train.json",
        dev_path="datasets/small-dev.json",
        test_path="datasets/small-test.json",
        checkpoint_path="checkpoints"
    )
