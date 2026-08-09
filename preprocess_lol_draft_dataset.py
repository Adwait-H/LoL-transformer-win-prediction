from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).parent
RAW_FILES = {
    2019: "2019_LoL_esports_match_data_from_OraclesElixir.csv",
    2020: "2020_LoL_esports_match_data_from_OraclesElixir.csv",
    2021: "2021_LoL_esports_match_data_from_OraclesElixir.csv",
    2022: "2022_LoL_esports_match_data_from_OraclesElixir.csv",
    2023: "2023_LoL_esports_match_data_from_OraclesElixir.csv",
    2024: "2024_LoL_esports_match_data_from_OraclesElixir.csv",
    2025: "LoL_2025_games.csv",
    2026: "LoL_2026_games.csv",
}

LANES = ["top", "jng", "mid", "bot", "sup"]
CHAMPION_COLUMNS = [
    f"{side}_{lane}_champion"
    for side in ["blue", "red"]
    for lane in LANES
]


def main() -> None:
    all_games = []

    for year, filename in RAW_FILES.items():
        players = pd.read_csv(
            PROJECT_DIR / filename,
            usecols=["gameid", "side", "position", "champion", "result"],
        )
        players = players[
            players["position"].isin(LANES)
            & players["side"].isin(["Blue", "Red"])
        ].copy()

        players["slot"] = (
            players["side"].str.lower()
            + "_"
            + players["position"]
            + "_champion"
        )

        drafts = players.pivot_table(
            index="gameid",
            columns="slot",
            values="champion",
            aggfunc="first",
        )
        blue_wins = (
            players[players["side"] == "Blue"]
            .groupby("gameid")["result"]
            .first()
            .rename("blue_win")
        )

        games = drafts.join(blue_wins).dropna()
        games = games[["blue_win", *CHAMPION_COLUMNS]].reset_index()
        games.insert(1, "year", year)
        all_games.append(games)

        print(year, len(games))

    dataset = pd.concat(all_games, ignore_index=True)
    dataset.to_csv(PROJECT_DIR / "lol_draft_dataset.csv", index=False)


if __name__ == "__main__":
    main()
