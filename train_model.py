import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# --- CONFIGURAÇÃO ---
# Definindo as features
FEATURES = ['idade', 'renda_mensal', 'estado_encoded', 'score_risco', 'tem_dependentes']

def treinar_modelo():
    print("1. Carregando dados...")
    try:
        df = pd.read_csv('sblock_segurados.csv', sep=';')
    except FileNotFoundError:
        print("ERRO: Arquivo 'sblock_segurados.csv' não encontrado.")
        return

    # --- TRATAMENTO DE DADOS ---
    print("2. Tratando dados...")
    # Corrigir números com vírgula para ponto
    cols_to_fix = ['renda_mensal', 'score_risco']
    for col in cols_to_fix:
        if df[col].dtype == 'object':
            df[col] = df[col].str.replace(',', '.').astype(float)

    # Encoders
    le_estado = LabelEncoder()
    df['estado_encoded'] = le_estado.fit_transform(df['estado'])

    le_target = LabelEncoder()
    df['tipo_seguro_encoded'] = le_target.fit_transform(df['tipo_seguro'])

    df['tem_dependentes'] = df['tem_dependentes'].astype(int)

    # Definir X e y
    X = df[FEATURES]
    y = df['tipo_seguro_encoded']

    # Divisão
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- TREINAMENTO ---
    print("3. Treinando modelo...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # --- AVALIAÇÃO ---
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Modelo treinado com sucesso!")
    print(f"Acurácia: {acc:.2%}")
    
    # Importância das Features
    importances = pd.DataFrame({
        'feature': FEATURES,
        'importance': model.feature_importances_
    }).sort_values(by='importance', ascending=False)
    
    print("\n🔍 Fatores decisivos para o seguro:")
    print(importances)

    # --- SALVAR ---
    print("\n4. Salvando arquivos do modelo...")
    joblib.dump(model, 'sblock_model.pkl')
    joblib.dump(le_estado, 'encoder_estado.pkl')
    joblib.dump(le_target, 'encoder_target.pkl')
    print("✅ Arquivos .pkl salvos! Agora você pode rodar o app.py.")

if __name__ == "__main__":
    treinar_modelo()