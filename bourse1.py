import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.ensemble import IsolationForest
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - ALERTE - %(message)s')

def chargement_des_donnees():
    df = yf.download("GC=F", period="5y")
    df.columns = df.columns.droplevel('Ticker')
    df.index = pd.to_datetime(df.index)
    return df.dropna()

def calcul_indicateurs_risques(df):
    df_temp = df.copy()
    df_temp['Return'] = df_temp['Close'].pct_change()
    df_temp['Volatility'] = df_temp['Return'].rolling(window=5).std()
    return df_temp.dropna()

def detection_anomalies(df):
    df_model = df.copy()
    features = df_model[['Return', 'Volatility']]
    model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
    df_model['Anomaly'] = model.fit_predict(features)
    return df_model

def configuration_alertes(df):
    # dans Dataiku on configure directement un Scénario
    # Le scénario s'exécute à heure fixe (18h par exemple) et si des anomalies sont détectées,
    # l'étape "Send Message" envoie automatiquement un email via une intégration native
    
    
    anomalies = df[df['Anomaly'] == -1]
    for index, row in anomalies.iterrows():
        logging.info(f"Anomalie le {index.date()} | prix: {row['Close']:.2f} $")

def plot_statistiques_moyennes(df):
    df_m = df.resample('ME').mean()
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")
    sns.set_palette("pastel")
    plt.plot(df_m.index, df_m['Open'], label='Ouverture')
    plt.plot(df_m.index, df_m['Close'], label='Fermeture')
    plt.plot(df_m.index, df_m['High'], label='Plus Haut')
    plt.plot(df_m.index, df_m['Low'], label='Plus Bas')
    plt.xlabel('annee')
    plt.ylabel('prix ($)')
    plt.legend()
    plt.show()

def plot_semaines_instables(df):
    instabilite = df['Close'].resample('W').std()
    top_instables = instabilite.sort_values(ascending=False).head(5)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('#fdf6e3')
    ax.set_facecolor('#fdf6e3')
    
    ax.plot(instabilite.index, instabilite, color='#b3cde3', linewidth=2)
    ax.fill_between(instabilite.index, instabilite, color='#b3cde3', alpha=0.4)
    ax.scatter(top_instables.index, top_instables, color='#fbb4ae', s=150, zorder=5)
    
    ax.set_xlabel('Année')
    ax.set_ylabel('Écart-type du prix ($)')
    plt.show()

def plot_rendement_cumule(df):
    rendement = (df['Close'] / df['Close'].iloc[0] - 1) * 100
    
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('#fdf6e3')
    ax.set_facecolor('#fdf6e3')
    
    ax.plot(rendement.index, rendement, color='#8dd3c7', linewidth=2.5)
    ax.fill_between(rendement.index, rendement, color='#8dd3c7', alpha=0.4)
    
    ax.set_xlabel('Année')
    ax.set_ylabel('Rendement cumule (%)')
    plt.show()

if __name__ == "__main__":
    df_or = chargement_des_donnees()
    
    df_features = calcul_indicateurs_risques(df_or)
    df_scored = detection_anomalies(df_features)
    configuration_alertes(df_scored)
    
    plot_statistiques_moyennes(df_or) 
    plot_semaines_instables(df_or)
    plot_rendement_cumule(df_or)