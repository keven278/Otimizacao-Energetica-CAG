"""
analise.py — Indicadores técnicos/financeiros, linha de base (regressão OLS) e sensibilidade.
REGRA DE COMPARABILIDADE (importante para a interpretação dos resultados)

Uma estratégia só é diretamente comparável com a sequencial no ANO INTEIRO quando atende 100%
das horas. A Estratégia B (igualitária, definição literal) NÃO atende 821 h (9,4%). Por isso:
  1. A tabela anual mostra, para a B, o consumo e o custo SOMENTE das horas atendidas, com a
     economia frente à sequencial marcada como "não comparável" (NaN).
  2. O consumo e o custo da B nas horas viáveis são apresentados à parte (``tabela_b_horas_atendidas``).
  3. A comparação justa entre as quatro estratégias é feita nas HORAS COMUNS: horas em que as
     quatro estratégias atendem a demanda (``comparacao_horas_comuns``). Nelas todas entregam
     exatamente a mesma energia térmica, então diferenças de consumo refletem só a eficiência.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm

NOMES_ESTRATEGIAS = {
    "A": "A - Sequencial",
    "B": "B - Igualitária",
    "C": "C - Proporcional",
    "D": "D - Otimizada",
}
ORDEM = ["A", "B", "C", "D"]

# Funções auxiliares
def energia_mwh(df: pd.DataFrame, mascara=None) -> float:
    """Energia elétrica (MWh) das horas ATENDIDAS (opcionalmente restrita a uma máscara)."""
    selecao = df["Atendida"] if mascara is None else (df["Atendida"] & mascara)
    return float(df.loc[selecao, "Energia_kWh"].sum() / 1000.0)

def custo_reais(df: pd.DataFrame, mascara=None) -> float:
    """Custo (R$) das horas ATENDIDAS. A tarifa é a de cada linha horária (nunca uma média)."""
    selecao = df["Atendida"] if mascara is None else (df["Atendida"] & mascara)
    return float(df.loc[selecao, "Custo_R$"].sum())

def mascara_horas_comuns(resultados: dict) -> pd.Series:
    """True nas horas em que TODAS as estratégias atendem a demanda."""
    mascara = None
    for chave in ORDEM:
        atual = resultados[chave]["Atendida"].reset_index(drop=True)
        mascara = atual if mascara is None else (mascara & atual)
    return mascara

def _percentual(parte: float, base: float) -> float:
    return float(parte / base * 100.0) if base else float("nan")

# Tabelas principais
def tabela_anual(resultados: dict) -> pd.DataFrame:
    """Tabela comparativa ANUAL (todas as 8.760 h consideradas na contagem de atendimento).
    Economia:  E_economia = E_seq - E_estrategia;  Economia_% = E_economia / E_seq x 100
               C_economia = C_seq - C_estrategia;  idem em %.
    As economias só são calculadas para estratégias que atendem 100% da demanda (e quando a
    sequencial também atende). Para as demais ficam NaN e a coluna ``Observacao`` explica.
    """
    base = resultados["A"]
    e_base, c_base = energia_mwh(base), custo_reais(base)
    base_completa = bool(base["Atendida"].all())
    linhas = []
    for chave in ORDEM:
        df = resultados[chave]
        n_total = len(df)
        n_ok = int(df["Atendida"].sum())
        n_falha = n_total - n_ok
        e, c = energia_mwh(df), custo_reais(df)
        completa = n_falha == 0
        comparavel = completa and base_completa
        potencias = df.loc[df["Atendida"], "Pot_Total_kWe"]
        linha = {
            "Estrategia": NOMES_ESTRATEGIAS[chave],
            "Horas_atendidas": n_ok,
            "Pct_horas_atendidas": 100.0 * n_ok / n_total,
            "Horas_nao_atendidas": n_falha,
            "Pct_horas_nao_atendidas": 100.0 * n_falha / n_total,
            "Atende_100pct_da_demanda": "Sim" if completa else "NÃO",
            "Consumo_MWh": e,
            "Custo_R$": c,
            "Economia_energetica_MWh": (e_base - e) if comparavel else np.nan,
            "Economia_energetica_pct": _percentual(e_base - e, e_base) if comparavel else np.nan,
            "Economia_financeira_R$": (c_base - c) if comparavel else np.nan,
            "Economia_financeira_pct": _percentual(c_base - c, c_base) if comparavel else np.nan,
            "Potencia_media_kWe": float(potencias.mean()),
            "Potencia_maxima_kWe": float(potencias.max()),
            "Observacao": ("" if completa else
                           "Consumo e custo referem-se SOMENTE às horas atendidas; NÃO são "
                           "comparáveis ao anual das demais (ver tabela de horas comuns)."),
        }
        linhas.append(linha)
    return pd.DataFrame(linhas)


def tabela_b_horas_atendidas(res_b: pd.DataFrame, res_a: pd.DataFrame) -> pd.DataFrame:
    """Detalha o atendimento da Estratégia B: horas atendidas/não atendidas, energia térmica
    entregue/não entregue, e consumo e custo SOMENTE nas horas viáveis."""
    n = len(res_b)
    ok = res_b["Atendida"]
    q_total = res_b["Carga_Termica_kWt"].sum() / 1000.0          # MWh térmicos demandados
    q_nao = res_b.loc[~ok, "Carga_Termica_kWt"].sum() / 1000.0
    consumo_b = energia_mwh(res_b)
    custo_b = custo_reais(res_b)
    # Mesmas horas na Estratégia A, para dar contexto (não é a comparação principal):
    consumo_a_mesmas = energia_mwh(res_a, mascara=ok)
    custo_a_mesmas = custo_reais(res_a, mascara=ok)
    itens = [
        ("Horas atendidas (B)", int(ok.sum()), "h"),
        ("Percentual de horas atendidas", 100.0 * ok.sum() / n, "%"),
        ("Horas NÃO atendidas (sem divisão igual viável)", int((~ok).sum()), "h"),
        ("Percentual de horas não atendidas", 100.0 * (~ok).sum() / n, "%"),
        ("Carga térmica mínima nas horas não atendidas", float(res_b.loc[~ok, "Carga_Termica_kWt"].min()), "kWt"),
        ("Energia térmica demandada no ano", float(q_total), "MWh térmicos"),
        ("Energia térmica NÃO entregue pela B", float(q_nao), "MWh térmicos"),
        ("Percentual da energia térmica não entregue", float(100.0 * q_nao / q_total), "%"),
        ("Consumo elétrico da B nas horas atendidas", consumo_b, "MWh"),
        ("Custo da B nas horas atendidas", custo_b, "R$"),
        ("Consumo da A nessas MESMAS horas (referência)", consumo_a_mesmas, "MWh"),
        ("Custo da A nessas MESMAS horas (referência)", custo_a_mesmas, "R$"),
        ("Consumo da B nas horas atendidas - consumo da A nas mesmas horas",
         consumo_b - consumo_a_mesmas, "MWh"),
        ("Custo da B nas horas atendidas - custo da A nas mesmas horas",
         custo_b - custo_a_mesmas, "R$"),
    ]
    return pd.DataFrame(itens, columns=["Indicador", "Valor", "Unidade"])


def comparacao_horas_comuns(resultados: dict) -> pd.DataFrame:
    """Comparação ENTRE AS QUATRO estratégias usando apenas as horas atendidas por TODAS.

    Metodologia: seleciona-se o conjunto de horas H em que A, B, C e D atendem a demanda. Nelas
    as quatro entregam exatamente a mesma energia térmica (a demanda), logo as diferenças de
    consumo/custo medem só a eficiência do despacho. As economias são calculadas em relação à
    Estratégia A NO MESMO conjunto H.
    """
    comuns = mascara_horas_comuns(resultados)
    base = resultados["A"]
    e_base = energia_mwh(base, comuns.to_numpy())
    c_base = custo_reais(base, comuns.to_numpy())
    linhas = []
    for chave in ORDEM:
        df = resultados[chave]
        e = energia_mwh(df, comuns.to_numpy())
        c = custo_reais(df, comuns.to_numpy())
        linhas.append({
            "Estrategia": NOMES_ESTRATEGIAS[chave],
            "Horas_comuns": int(comuns.sum()),
            "Pct_do_ano": 100.0 * comuns.sum() / len(comuns),
            "Consumo_MWh": e,
            "Custo_R$": c,
            "Economia_energetica_MWh": e_base - e,
            "Economia_energetica_pct": _percentual(e_base - e, e_base),
            "Economia_financeira_R$": c_base - c,
            "Economia_financeira_pct": _percentual(c_base - c, c_base),
        })
    return pd.DataFrame(linhas)


def tabela_mensal(resultados: dict):
    """Indicadores mensais. Devolve (consumo_mensal, custo_mensal, consumo_mensal_horas_comuns).
    O consumo mensal da B considera só as horas atendidas; a coluna ``B_horas_nao_atendidas``
    mostra quantas horas ficaram de fora em cada mês.
    """
    comuns = mascara_horas_comuns(resultados).to_numpy()
    consumo = pd.DataFrame(index=range(1, 13))
    custo = pd.DataFrame(index=range(1, 13))
    comuns_df = pd.DataFrame(index=range(1, 13))
    for chave in ORDEM:
        df = resultados[chave]
        atendidas = df[df["Atendida"]]
        consumo[NOMES_ESTRATEGIAS[chave]] = atendidas.groupby("Mes")["Energia_kWh"].sum() / 1000.0
        custo[NOMES_ESTRATEGIAS[chave]] = atendidas.groupby("Mes")["Custo_R$"].sum()
        subset = df[comuns]
        comuns_df[NOMES_ESTRATEGIAS[chave]] = subset.groupby("Mes")["Energia_kWh"].sum() / 1000.0
    nao_atendidas_b = resultados["B"].loc[~resultados["B"]["Atendida"]].groupby("Mes").size()
    consumo["B_horas_nao_atendidas"] = nao_atendidas_b.reindex(consumo.index).fillna(0).astype(int)
    consumo.index.name = "Mes"
    custo.index.name = "Mes"
    comuns_df.index.name = "Mes"
    return consumo.reset_index(), custo.reset_index(), comuns_df.reset_index()


def tabela_operacao_chillers(resultados: dict, n_chillers: int = 3) -> pd.DataFrame:
    """Partidas, horas de funcionamento, PLR médio e faixa de operação de cada chiller."""
    linhas = []
    for chave in ORDEM:
        df = resultados[chave]
        for i in range(1, n_chillers + 1):
            ligado = df["Atendida"] & (df[f"Carga_C{i}_kWt"] > 0)
            plr = df.loc[ligado, f"PLR_C{i}"]
            linhas.append({
                "Estrategia": NOMES_ESTRATEGIAS[chave],
                "Chiller": f"Chiller {i}",
                "Partidas_no_ano": int(df[f"Partida_C{i}"].sum()),
                "Max_partidas_em_um_dia": int(df[f"Partidas_Dia_C{i}"].max()),
                "Horas_de_funcionamento": int(ligado.sum()),
                "PLR_medio": float(plr.mean()) if len(plr) else np.nan,
                "PLR_minimo": float(plr.min()) if len(plr) else np.nan,
                "PLR_p5": float(plr.quantile(0.05)) if len(plr) else np.nan,
                "PLR_p95": float(plr.quantile(0.95)) if len(plr) else np.nan,
                "PLR_maximo": float(plr.max()) if len(plr) else np.nan,
                "Energia_eletrica_MWh": float(df.loc[df["Atendida"], f"Pot_C{i}_kWe"].sum() / 1000.0),
                "Carga_termica_entregue_MWh": float(df.loc[df["Atendida"], f"Carga_C{i}_kWt"].sum() / 1000.0),
            })
    return pd.DataFrame(linhas)

# ============================================================
# EXPORTAÇÃO HORÁRIA PARA ANÁLISE DE HORÁRIO DE PONTA
# Função (não executa no import): recebe `resultados` e `n_chillers`
# como parâmetros e grava um CSV com 8.760 linhas.
# ============================================================
def exportar_horario_ponta(resultados: dict,
                           n_chillers: int = 3,
                           caminho_perfil: str = "Dados_CAG_8760h_Completo.xlsx",
                           caminho_saida: str = "saida_horaria.csv") -> pd.DataFrame:
    """Gera ``saida_horaria.csv`` com uma coluna de potência total por estratégia.

    Não altera nenhuma lógica de despacho; apenas lê os DataFrames já calculados em
    ``resultados`` e a série horária do professor (posto tarifário e tarifa).

    Parâmetros
    ----------
    resultados : dict
        Mapa chave -> DataFrame horário (chaves em ``ORDEM``).
    n_chillers : int
        Número de chillers (usado para somar ``Pot_C{i}_kWe``).
    caminho_perfil : str
        Caminho da planilha do professor com a aba ``Perfil_Horario_8760h``.
    caminho_saida : str
        Caminho do CSV a ser gravado.

    Retorna
    -------
    pd.DataFrame
        O próprio DataFrame exportado (8.760 linhas).
    """
    df_perfil = pd.read_excel(caminho_perfil, sheet_name="Perfil_Horario_8760h")
    saida = pd.DataFrame({
        "Data_Hora": df_perfil["Data_Hora"].values,
        "Posto_Tarifario": df_perfil["Posto_Tarifario"].values,
        "Tarifa_kWh": df_perfil["Tarifa_kWh"].values,
    })
    for chave in ORDEM:
        df = resultados[chave]
        cols_pot = [f"Pot_C{i}_kWe" for i in range(1, n_chillers + 1)]
        P_total = df[cols_pot].sum(axis=1)
        saida[f"P_{chave}_kW"] = P_total.values
        saida[f"Atendida_{chave}"] = df["Atendida"].values
    saida.to_csv(caminho_saida, index=False)
    print("saida_horaria.csv gerado:", len(saida), "linhas")
    return saida

def tabela_nao_atendimento(resultados: dict) -> pd.DataFrame:
    """Lista, por estratégia e por motivo, as horas não atendidas (transparência total)."""
    linhas = []
    for chave in ORDEM:
        df = resultados[chave]
        total = int((~df["Atendida"]).sum())
        if total == 0:
            linhas.append({"Estrategia": NOMES_ESTRATEGIAS[chave], "Motivo": "(nenhum)", "Horas": 0})
            continue
        contagem = df.loc[~df["Atendida"], "Motivo_Nao_Atendimento"].value_counts()
        for motivo, horas in contagem.items():
            linhas.append({"Estrategia": NOMES_ESTRATEGIAS[chave], "Motivo": motivo, "Horas": int(horas)})
    return pd.DataFrame(linhas)

# ETAPA 3 — LINHA DE BASE ENERGÉTICA (regressão linear multivariada, OLS)
def _ajustar_ols(y: pd.Series, x: pd.DataFrame):
    """Ajusta y = b0 + b1*x1 + b2*x2 por mínimos quadrados ordinários (statsmodels)."""
    return sm.OLS(y, sm.add_constant(x)).fit()

def _resumir_modelo(modelo, nomes_variaveis, unidades) -> dict:
    """Extrai do modelo statsmodels as quantidades pedidas no enunciado."""
    tabela = pd.DataFrame({
        "Termo": ["Intercepto (b0)"] + [f"{n} (b{i + 1})" for i, n in enumerate(nomes_variaveis)],
        "Coeficiente": modelo.params.to_numpy(),
        "Erro_padrao": modelo.bse.to_numpy(),
        "Estatistica_t": modelo.tvalues.to_numpy(),
        "P_valor": modelo.pvalues.to_numpy(),
        "IC95_inferior": modelo.conf_int()[0].to_numpy(),
        "IC95_superior": modelo.conf_int()[1].to_numpy(),
        "Unidade": unidades,
        "Significativo_5pct": ["Sim" if p < 0.05 else "Não" for p in modelo.pvalues.to_numpy()],
    })
    b = modelo.params.to_numpy()
    equacao = f"E_base = {b[0]:.4f} {b[1]:+.4f} x T_ext {b[2]:+.4f} x P_prod"
    residuos = modelo.resid
    dw = float(sm.stats.stattools.durbin_watson(residuos))
    estatisticas = {
        "n_observacoes": int(modelo.nobs),
        "R2": float(modelo.rsquared),
        "R2_ajustado": float(modelo.rsquared_adj),
        "Erro_padrao_da_regressao": float(np.sqrt(modelo.mse_resid)),
        "Estatistica_F": float(modelo.fvalue),
        "P_valor_F": float(modelo.f_pvalue),
        "Durbin_Watson": dw,
    }
    return {"equacao": equacao, "coeficientes": tabela, "estatisticas": estatisticas, "modelo": modelo}


def regressao_linha_base(res_a: pd.DataFrame) -> dict:
    """Linha de base energética: consumo da Estratégia A em função de T_ext e P_prod.
    E_base = b0 + b1 * T_ext + b2 * P_prod
    DOIS ajustes, ambos com unidades e intervalos temporais coerentes:
      * HORÁRIO (principal, n = nº de horas atendidas): E em kWh por hora; T_ext em °C (valor da
        hora); P_prod em t/h (valor da hora, equivalente a toneladas produzidas nessa hora).
      * DIÁRIO (complementar, n = 365): E em kWh por dia; T_ext = temperatura MÉDIA do dia (°C);
        P_prod = produção TOTAL do dia (t/dia).
    O ajuste diário suaviza o ruído horário e é o nível usual de M&V (IPMVP) em plantas industriais.
    """
    dados = res_a[res_a["Atendida"]]
    horario = _ajustar_ols(dados["Energia_kWh"], dados[["Temp_Externa_C", "Producao_ton_h"]])
    resumo_h = _resumir_modelo(
        horario, ["T_ext", "P_prod"], ["kWh/h", "kWh/(°C·h)", "kWh/(t/h·h) = kWh/t"])

    diario_base = dados.groupby("Dia_Ano").agg(
        E_kWh_dia=("Energia_kWh", "sum"),
        T_media=("Temp_Externa_C", "mean"),
        P_total_t_dia=("Producao_ton_h", "sum"),
        horas=("Energia_kWh", "size"),
    )
    diario_base = diario_base[diario_base["horas"] == 24]   # só dias completos
    diario = _ajustar_ols(diario_base["E_kWh_dia"], diario_base[["T_media", "P_total_t_dia"]])
    resumo_d = _resumir_modelo(
        diario, ["T_ext", "P_prod"], ["kWh/dia", "kWh/(°C·dia)", "kWh/t"])

    # Indicador de Desempenho Energético (IDE) real da base: kWh por tonelada produzida.
    ide_a = float(dados["Energia_kWh"].sum() / dados["Producao_ton_h"].sum())
    return {"horario": resumo_h, "diario": resumo_d, "IDE_A_kWh_por_t": ide_a,
            "dados_horarios": dados, "dias_completos": len(diario_base)}


def indicador_ide(resultados: dict) -> pd.DataFrame:
    """IDE = energia elétrica por tonelada produzida (kWh/t), por estratégia.
    A Estratégia B não entra com o ano inteiro (não atende 100%): o IDE dela é calculado só nas
    horas atendidas e marcado como não comparável.
    """
    linhas = []
    for chave in ORDEM:
        df = resultados[chave]
        ok = df[df["Atendida"]]
        linhas.append({
            "Estrategia": NOMES_ESTRATEGIAS[chave],
            "IDE_kWh_por_t": float(ok["Energia_kWh"].sum() / ok["Producao_ton_h"].sum()),
            "Base_de_calculo": "ano inteiro" if len(ok) == len(df) else f"somente {len(ok)} h atendidas (não comparável)",
        })
    return pd.DataFrame(linhas)

def economia_ajustada_pela_linha_de_base(regressao: dict, resultados: dict) -> pd.DataFrame:
    """Aplica a linha de base (modelo horário) às condições do período de reporte.
    Na lógica IPMVP, Economia ajustada = E_base_prevista(condições do período de reporte) - E_medida.
    Como aqui o período de reporte é o MESMO ano (mesmas T_ext e P_prod), a previsão do modelo
    deve ficar muito próxima do consumo real da Estratégia A; a diferença entre a previsão e o
    consumo de C e de D é a economia "normalizada".
    """
    modelo = regressao["horario"]["modelo"]
    dados = regressao["dados_horarios"]
    previsto_mwh = float(modelo.predict(sm.add_constant(dados[["Temp_Externa_C", "Producao_ton_h"]])).sum() / 1000.0)
    real_a = float(dados["Energia_kWh"].sum() / 1000.0)
    linhas = [{"Descricao": "Consumo previsto pela linha de base (MWh)", "Valor": previsto_mwh},
              {"Descricao": "Consumo real da Estratégia A (MWh)", "Valor": real_a},
              {"Descricao": "Erro da linha de base no ano (%)", "Valor": 100.0 * (previsto_mwh - real_a) / real_a}]
    for chave in ("C", "D"):
        df = resultados[chave]
        ok = df[df["Atendida"]]
        real = float(ok["Energia_kWh"].sum() / 1000.0)
        linhas.append({"Descricao": f"Economia ajustada da {NOMES_ESTRATEGIAS[chave]} = previsto - medido (MWh)",
                       "Valor": previsto_mwh - real})
        linhas.append({"Descricao": f"Economia ajustada da {NOMES_ESTRATEGIAS[chave]} (%)",
                       "Valor": 100.0 * (previsto_mwh - real) / previsto_mwh})
    return pd.DataFrame(linhas)

# ANÁLISE DE SENSIBILIDADE
def resumo_cenario(rotulo: str, resultados: dict, chaves=None) -> pd.DataFrame:
    """Resumo de um cenário. ``resultados`` mapeia chave -> DataFrame horário.

    ``chaves`` pode incluir variantes (ex.: 'D_sem_reotimizar'). Economias frente à A:
      * anuais (só se a estratégia atende 100% e a A também) e
      * em HORAS COMUNS (comparáveis para todas, inclusive a B).
    """
    chaves = chaves or list(resultados.keys())
    comuns = None
    for chave in chaves:
        atual = resultados[chave]["Atendida"].reset_index(drop=True)
        comuns = atual if comuns is None else (comuns & atual)
    comuns_np = comuns.to_numpy()
    a = resultados["A"]
    e_a, c_a = energia_mwh(a), custo_reais(a)
    e_a_c, c_a_c = energia_mwh(a, comuns_np), custo_reais(a, comuns_np)
    linhas = []
    for chave in chaves:
        df = resultados[chave]
        completa = bool(df["Atendida"].all()) and bool(a["Atendida"].all())
        e, c = energia_mwh(df), custo_reais(df)
        e_c, c_c = energia_mwh(df, comuns_np), custo_reais(df, comuns_np)
        nome = NOMES_ESTRATEGIAS.get(chave, chave.replace("_", " "))
        linhas.append({
            "Cenario": rotulo, "Estrategia": nome,
            "Horas_atendidas": int(df["Atendida"].sum()),
            "Consumo_MWh": e, "Custo_R$": c,
            "Economia_energetica_MWh": (e_a - e) if completa else np.nan,
            "Economia_energetica_pct": _percentual(e_a - e, e_a) if completa else np.nan,
            "Economia_financeira_R$": (c_a - c) if completa else np.nan,
            "Economia_financeira_pct": _percentual(c_a - c, c_a) if completa else np.nan,
            "Consumo_horas_comuns_MWh": e_c, "Custo_horas_comuns_R$": c_c,
            "Economia_horas_comuns_MWh": e_a_c - e_c,
            "Economia_horas_comuns_pct": _percentual(e_a_c - e_c, e_a_c),
            "Economia_fin_horas_comuns_R$": c_a_c - c_c,
            "Economia_fin_horas_comuns_pct": _percentual(c_a_c - c_c, c_a_c),
        })
    return pd.DataFrame(linhas)

def variacao_frente_ao_cenario_base(base: pd.DataFrame, cenario: pd.DataFrame) -> pd.DataFrame:
    """Variação de consumo e custo de cada estratégia em relação ao cenário original."""
    junto = cenario.merge(base[["Estrategia", "Consumo_MWh", "Custo_R$"]], on="Estrategia",
                          suffixes=("", "_base"), how="left")
    saida = pd.DataFrame({
        "Cenario": junto["Cenario"], "Estrategia": junto["Estrategia"],
        "Delta_consumo_MWh": junto["Consumo_MWh"] - junto["Consumo_MWh_base"],
        "Delta_consumo_pct": 100.0 * (junto["Consumo_MWh"] / junto["Consumo_MWh_base"] - 1.0),
        "Delta_custo_R$": junto["Custo_R$"] - junto["Custo_R$_base"],
        "Delta_custo_pct": 100.0 * (junto["Custo_R$"] / junto["Custo_R$_base"] - 1.0),
    })
    return saida

def operacao_chiller1(rotulo: str, resultados: dict, chaves) -> pd.DataFrame:
    """Como o Chiller 1 é usado em cada estratégia (útil no Cenário B, COP do C1 -10%)."""
    linhas = []
    for chave in chaves:
        df = resultados[chave]
        ligado = df["Atendida"] & (df["Carga_C1_kWt"] > 0)
        linhas.append({
            "Cenario": rotulo,
            "Estrategia": NOMES_ESTRATEGIAS.get(chave, chave.replace("_", " ")),
            "Horas_C1_ligado": int(ligado.sum()),
            "PLR_medio_C1": float(df.loc[ligado, "PLR_C1"].mean()),
            "Carga_termica_C1_MWh": float(df.loc[df["Atendida"], "Carga_C1_kWt"].sum() / 1000.0),
            "Energia_eletrica_C1_MWh": float(df.loc[df["Atendida"], "Pot_C1_kWe"].sum() / 1000.0),
            "Partidas_C1": int(df["Partida_C1"].sum()),
        })
    return pd.DataFrame(linhas)
