from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lol_draft_model import DraftTransformer


PROJECT_DIR = Path(__file__).parent
TRAIN_YEARS = range(2019, 2025)
TEST_YEARS = [2025, 2026]
LANES = ["top", "jng", "mid", "bot", "sup"]
CHAMPION_COLUMNS = [
    f"{side}_{lane}_champion"
    for side in ["blue", "red"]
    for lane in LANES
]

EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 0.002


def make_vocabulary(data: pd.DataFrame) -> dict[str, int]:
    champions = data[CHAMPION_COLUMNS].to_numpy().ravel()
    vocabulary = {"<UNKNOWN>": 0}
    for champion in sorted(set(champions)):
        vocabulary[champion] = len(vocabulary)
    return vocabulary


def make_loader(
    data: pd.DataFrame,
    vocabulary: dict[str, int],
    shuffle: bool,
) -> DataLoader:
    drafts = [
        [vocabulary.get(champion, 0) for champion in row]
        for row in data[CHAMPION_COLUMNS].itertuples(index=False, name=None)
    ]
    labels = data["blue_win"].to_numpy()

    dataset = TensorDataset(
        torch.tensor(drafts, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def accuracy(model: DraftTransformer, loader: DataLoader) -> float:
    model.eval()
    correct = 0

    with torch.no_grad():
        for drafts, labels in loader:
            predictions = torch.sigmoid(model(drafts)) >= 0.5
            correct += (predictions == labels.bool()).sum().item()

    return correct / len(loader.dataset)


def main() -> None:
    torch.manual_seed(42)
    data = pd.read_csv(PROJECT_DIR / "lol_draft_dataset.csv")
    training_data = data[data["year"].isin(TRAIN_YEARS)]
    testing_data = data[data["year"].isin(TEST_YEARS)]

    vocabulary = make_vocabulary(training_data)
    train_loader = make_loader(training_data, vocabulary, shuffle=True)
    test_loader = make_loader(testing_data, vocabulary, shuffle=False)

    model = DraftTransformer(len(vocabulary))
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for drafts, labels in train_loader:
            optimizer.zero_grad()
            logits = model(drafts)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        print(f"Epoch {epoch + 1}: loss={total_loss / len(train_loader.dataset):.4f}")

    print(f"Test accuracy: {accuracy(model, test_loader):.3f}")

    torch.save(
        {
            "model_state": model.state_dict(),
            "champion_vocabulary": vocabulary,
        },
        PROJECT_DIR / "draft_transformer.pt",
    )


if __name__ == "__main__":
    main()
