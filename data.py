import kagglehub
import pandas as pd

def giveData():
    path = kagglehub.dataset_download("meruvakodandasuraj/ipl-complete-dataset-2008-2025-enhanced-edition")
    df_deliveries=pd.read_csv(f"{path}/deliveries.csv")
    df_matches=pd.read_csv(f"{path}/matches.csv")
    df_players=pd.read_csv(f"{path}/players.csv")
    df_seasons=pd.read_csv(f"{path}/seasons.csv")
    return df_deliveries, df_matches, df_players, df_seasons