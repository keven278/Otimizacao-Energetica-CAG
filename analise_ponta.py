import pandas as pd

df = pd.read_csv("resultados/horario_ponta_4estrategias.csv")
df["Ponta"] = df["Posto_Tarifario"].eq("Ponta")

linhas = []
for chave in ["A", "B", "C", "D"]:
    P  = df[f"P_{chave}_kW"]
    ok = df[f"Atendida_{chave}"]
    E_ponta = P[df["Ponta"]].sum() / 1000.0
    E_fora  = P[~df["Ponta"]].sum() / 1000.0
    custo   = (P[df["Ponta"]] * 1.45).sum() / 1000.0 + (P[~df["Ponta"]] * 0.62).sum() / 1000.0
    linhas.append({
        "Estrategia": chave,
        "E_ponta_MWh": E_ponta,
        "E_fora_MWh": E_fora,
        "Participacao_ponta_pct": 100 * E_ponta / (E_ponta + E_fora),
        "P_media_ponta_kW": P[df["Ponta"]].mean(),
        "P_max_ponta_kW": P[df["Ponta"]].max(),
        "Custo_horario_R$": custo,
        "Horas_ponta_nao_atendidas": int((df["Ponta"] & ~ok).sum()),
    })

tab5 = pd.DataFrame(linhas)
print(tab5.round(2).to_string(index=False))
tab5.to_csv("resultados/tabela_05_ponta.csv", index=False)