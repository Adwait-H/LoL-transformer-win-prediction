# League of Legends Draft Transformer

Can a professional League of Legends game be predicted from the draft alone?

This project uses a **Transformer neural network** to test whether the ten champions selected during a professional League of Legends draft contain meaningful predictive information about the eventual winner.

Rather than including team strength, player skill, gold, objectives, or other in-game statistics, the model intentionally receives **only the draft**. The goal was to isolate how much predictive power champion selection and team composition provide on their own.

## Key Result

The experiment found that **draft composition alone had little to no predictive power in professional League of Legends**, improving prediction accuracy by only roughly **1 percentage point over a simple baseline** on out-of-sample games.

This is particularly notable because champion selection and team composition have measurable effects on win probability in solo queue. Champion strength, lane matchups, counters, and composition can all contribute to differences in expected win rate.

A common assumption is that these effects should be at least as important in professional play, where teams dedicate significant preparation to drafting and deliberately construct compositions around champion synergies, counters, and strategic objectives.

The results of this experiment suggest otherwise: at the professional level, **knowing the ten champions selected provides almost no additional information about which team will ultimately win**.

This was the primary finding of the project.

## Why This Matters

Draft analysis is a major part of professional League of Legends. Analysts, players, and viewers frequently describe teams as having "won draft" or attribute substantial pre-game advantages to particular compositions.

This project tests that assumption directly.

While draft choices clearly influence **how a game must be played**, the results suggest that draft composition by itself is a poor predictor of **who will win** at the professional level.

This creates an interesting contrast with solo queue, where champion selection and composition are predictive of outcomes. One possible explanation is that professional teams are significantly better at drafting around their players, adapting their strategies to different compositions, and executing around a draft's strengths and weaknesses.

At that level of play, other variables may dominate the signal contained in champion selection, including:

* Team and player strength
* Individual champion proficiency
* Coordination and execution
* Current team form
* Macro decision-making
* Coaching and preparation
* Patch-specific strategy

The distinction is important: **a variable can have a meaningful effect on gameplay without containing enough independent information to reliably predict the winner.**

## Dataset

Professional match data was sourced from **Oracle's Elixir**, a public dataset containing detailed historical League of Legends esports match data.

The preprocessing pipeline extracts:

* Game ID
* Team side
* Player position
* Champion selected
* Match result

Player-level records are transformed into a single game-level draft:

```text
Blue:
Top | Jungle | Mid | Bot | Support

Red:
Top | Jungle | Mid | Bot | Support

Target:
Blue Win = 0 or 1
```

Only games with complete champion and result information are retained.

### Chronological Train/Test Split

Instead of randomly splitting games, the model is evaluated on games that occurred **after** its training data:

| Dataset  | Seasons   |
| -------- | --------- |
| Training | 2019–2024 |
| Testing  | 2025–2026 |

This provides a more realistic out-of-sample evaluation. The model must predict future professional matches rather than being tested on randomly selected games drawn from the same historical period as its training set.

It also introduces a difficult real-world problem: the League of Legends meta changes over time as patches modify champions, items, strategies, and competitive priorities.

## Model Architecture

The model is implemented in **PyTorch** using a Transformer encoder.

```text
10 Champion Picks
        │
        ▼
Champion Embeddings
        +
Position Embeddings
        │
        ▼
3-Layer Transformer Encoder
        │
        ▼
Mean Pooling
        │
        ▼
Linear Classifier
        │
        ▼
Probability of Blue-Side Win
```

### Input Representation

Each draft is represented as a sequence of ten champion IDs:

```text
[
    blue_top,
    blue_jungle,
    blue_mid,
    blue_bot,
    blue_support,
    red_top,
    red_jungle,
    red_mid,
    red_bot,
    red_support
]
```

Each champion receives a learned embedding.

A second learned positional embedding tells the model **where that champion appears in the draft**, allowing it to distinguish, for example, a champion played in blue-side top lane from the same champion played in red-side support.

Champions appearing in the test period but not in the training vocabulary are mapped to an `<UNKNOWN>` token.

## Why a Transformer?

The strength of a draft is not simply the sum of the individual champions selected.

Potential interactions include:

* Lane matchups
* Champion counters
* Jungle/mid synergy
* Bot/support synergy
* Engage and disengage tools
* Frontline availability
* Damage profiles
* Scaling differences
* Cross-team interactions

A Transformer is well suited to this problem because its self-attention mechanism allows every champion in the draft to interact with every other champion.

Instead of manually defining which champion combinations should matter, the model can learn these relationships directly from historical professional games.

## Architecture Details

| Parameter             |               Value |
| --------------------- | ------------------: |
| Embedding dimension   |                  64 |
| Transformer layers    |                   3 |
| Attention heads       |                   8 |
| Feedforward dimension |                 128 |
| Dropout               |                 0.1 |
| Sequence length       |                  10 |
| Output                | Blue-side win logit |

The encoded champion representations are mean-pooled and passed through a linear classification layer.

## Training

The model uses:

* **Binary cross-entropy with logits** as the loss function
* **Adam** optimization
* Batch size of **256**
* Learning rate of **0.002**
* **30 training epochs**
* A fixed PyTorch random seed for reproducibility

The trained model and champion vocabulary can then be saved for later inference.

## Data Pipeline

```mermaid
flowchart LR
    A["Oracle's Elixir<br/>Match Data"] --> B["Filter Player Rows"]
    B --> C["Extract Champion,<br/>Position, Side, Result"]
    C --> D["Group by Game ID"]
    D --> E["10-Champion Draft"]
    E --> F["Champion Vocabulary"]
    F --> G["Transformer"]
    G --> H["Blue Win Probability"]
```

## Repository Structure

```text
LoL-transformer-win-prediction/
├── preprocess_lol_draft_dataset.py
│   └── Converts Oracle's Elixir player-level data
│       into game-level draft samples
│
├── lol_draft_model.py
│   └── PyTorch Transformer architecture
│
├── train_lol_draft_model.py
│   ├── Creates champion vocabulary
│   ├── Splits training/testing data by year
│   ├── Trains the Transformer
│   └── Evaluates out-of-sample accuracy
│
├── lol_draft_dataset.csv
│   └── Processed draft dataset
│
└── README.md
```

## Running the Project

Install the required Python packages:

```bash
pip install pandas torch
```

Preprocess the raw Oracle's Elixir match data:

```bash
python preprocess_lol_draft_dataset.py
```

Train and evaluate the model:

```bash
python train_lol_draft_model.py
```

The training script reports training loss followed by accuracy on the held-out 2025–2026 dataset.

## Experimental Design

The purpose of this project was not simply to maximize prediction accuracy.

It was designed to test a specific hypothesis:

> **Does professional League of Legends draft composition contain enough information to meaningfully predict the winner before the game begins?**

To isolate that effect, the model deliberately excludes information that would make match prediction easier.

It does **not** receive:

* Team identities
* Player identities
* Historical win rates
* Rankings
* Gold or experience statistics
* Objective statistics
* Betting or prediction-market prices
* Any information generated after the game begins

The model must make its prediction entirely from the champions selected and their positions.

This makes lower accuracy more meaningful: the objective is to measure the information contained in the draft itself rather than create the strongest possible match-prediction system.

## Findings

The Transformer has enough capacity to model nonlinear interactions between all ten champions, including potential counters, synergies, and composition-level relationships.

Despite this, draft information produced only approximately a **1 percentage point improvement over baseline prediction** on future professional games.

That suggests that champion composition contains surprisingly little independent information about match outcomes once the game reaches the professional level.

The result also narrows the search for more useful pre-game predictive features.

A stronger model would likely need to account for **who is playing the champions**, rather than only which champions were selected.

Potential additions include:

* Team strength ratings
* Player-level ratings
* Historical matchup performance
* Champion proficiency by player
* Recent team form
* Patch information
* League and region
* Roster changes

These variables could then be combined with the draft representation to determine whether draft becomes useful **conditional on the teams and players involved**.

## Limitations

This experiment intentionally excludes many variables that influence professional match outcomes.

It also faces several challenges inherent to esports data.

### Meta Changes

League of Legends changes continuously through balance patches, item changes, champion reworks, and strategic innovation.

A champion interaction learned from a 2021 game may not have exactly the same meaning in 2026.

### Player and Team Context

The same champion can have very different value depending on who is playing it.

A model that only sees champion identity cannot distinguish between a player's signature champion and one they rarely play.

### Draft Intent

Two visually similar drafts may be designed around completely different strategic plans.

Champion identities alone cannot fully represent the intended execution of the composition.

### Professional Selection Bias

Professional drafts are not random.

Teams already attempt to avoid severely unfavorable compositions during champion select. This means the professional dataset may contain a much narrower range of draft quality than solo queue, potentially explaining why draft composition has less predictive power among professional teams.

This is itself an important implication of the result: **professional drafting may compress differences in draft quality enough that execution becomes substantially more important than composition in determining the winner.**

## Technologies

**Python · PyTorch · pandas · Transformers · Machine Learning · Data Preprocessing · Statistical Modeling**
