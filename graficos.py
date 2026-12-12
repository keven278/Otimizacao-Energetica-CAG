"""
graficos.py — Gráficos obrigatórios (Matplotlib). Todos usam DADOS DA SIMULAÇÃO; nada é fictício.

Convenção visual:
  * A, B, C e D têm sempre as mesmas cores em todos os gráficos.
  * A Estratégia B aparece HACHURADA nas comparações anuais, para lembrar que ela NÃO atende 100%
    da demanda (os valores dela referem-se só às horas atendidas).
"""

from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")  # gera arquivos PNG sem abrir janelas (funciona em qualquer ambiente)
import matplotlib.pyplot as plt
import numpy as np
from analise import ORDEM, NOMES_ESTRATEGIAS

CORES = {"A": "#7f7f7f", "B": "#d62728", "C": "#1f77b4", "D": "#2ca02c"}
CORES_CHILLER = ["#1f77b4", "#ff7f0e", "#2ca02c"]
NOMES_MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

def _salvar(figura, pasta: str, nome: str) -> str:
    """Salva a figura em ``pasta`` (criada se não existir) e CONFIRMA que o arquivo foi gravado."""
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, nome)
    figura.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(figura)
    if not os.path.isfile(caminho) or os.path.getsize(caminho) == 0:
        raise IOError(f"O gráfico não foi gravado corretamente: {caminho}")
    return caminho

def grafico_consumo_mensal(consumo_mensal, pasta: str) -> str:
    """Gráfico 1 — Consumo mensal (MWh/mês) das quatro estratégias."""
    figura, eixo = plt.subplots(figsize=(12, 5.5))
    largura = 0.2
    posicoes = np.arange(12)
    for k, chave in enumerate(ORDEM):
        barras = eixo.bar(posicoes + (k - 1.5) * largura,
                          consumo_mensal[NOMES_ESTRATEGIAS[chave]].to_numpy(), largura,
                          label=NOMES_ESTRATEGIAS[chave] + (" (só horas atendidas)" if chave == "B" else ""),
                          color=CORES[chave], hatch="//" if chave == "B" else None,
                          edgecolor="white" if chave != "B" else "black", linewidth=0.5)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels(NOMES_MESES)
    eixo.set_xlabel("Mês de 2026")
    eixo.set_ylabel("Consumo de energia elétrica (MWh/mês)")
    eixo.set_title("Consumo mensal de energia elétrica por estratégia de despacho")
    eixo.grid(axis="y", alpha=0.3)
    # Eixo secundário: horas não atendidas pela B em cada mês.
    eixo2 = eixo.twinx()
    eixo2.plot(posicoes, consumo_mensal["B_horas_nao_atendidas"].to_numpy(), "k--o", markersize=4,
               linewidth=1, label="Horas não atendidas pela B (eixo direito)")
    eixo2.set_ylabel("Horas não atendidas pela Estratégia B (h/mês)")
    h1, l1 = eixo.get_legend_handles_labels()
    h2, l2 = eixo2.get_legend_handles_labels()
    eixo.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    return _salvar(figura, pasta, "grafico_01_consumo_mensal.png")

def _barras_anuais(eixo, tabela, coluna, rotulo_y, formato, titulo, sufixo_b):
    posicoes = np.arange(len(ORDEM))
    valores = tabela[coluna].to_numpy()
    for k, chave in enumerate(ORDEM):
        eixo.bar(posicoes[k], valores[k], color=CORES[chave], hatch="//" if chave == "B" else None,
                 edgecolor="black" if chave == "B" else "white")
        eixo.text(posicoes[k], valores[k], formato(valores[k]), ha="center", va="bottom", fontsize=9)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels([NOMES_ESTRATEGIAS[c].replace(" - ", "\n") for c in ORDEM])
    eixo.set_ylabel(rotulo_y)
    eixo.set_title(titulo, fontsize=11)
    eixo.grid(axis="y", alpha=0.3)
    eixo.set_ylim(0, max(valores) * 1.15)

def grafico_comparacao_anual(tab_anual, tab_comuns, pasta: str, coluna: str, rotulo_y: str, formato,
                             titulo_geral: str, nome_arquivo: str) -> str:
    """Gráficos 2 e 3 — comparação anual de consumo ou de custo.
    Painel esquerdo: ano inteiro (a B é hachurada e NÃO é comparável).
    Painel direito : horas comuns às quatro estratégias (comparação justa).
    """
    figura, eixos = plt.subplots(1, 2, figsize=(13, 5.5))
    _barras_anuais(eixos[0], tab_anual, coluna, rotulo_y, formato,
                   "Ano completo (B = apenas horas atendidas, NÃO comparável)", " (só atendidas)")
    n_comuns = int(tab_comuns["Horas_comuns"].iloc[0])
    _barras_anuais(eixos[1], tab_comuns, coluna, rotulo_y, formato,
                   f"Horas comuns às 4 estratégias ({n_comuns} h) — comparação justa", "")
    figura.suptitle(titulo_geral, fontsize=13)
    return _salvar(figura, pasta, nome_arquivo)

def grafico_curvas_cop(modelo, pasta: str) -> str:
    """Gráfico 4 — Curvas COP x PLR dos três chillers (curvas originais do professor)."""
    plr = np.linspace(0.0, 1.0, 400)
    figura, eixo = plt.subplots(figsize=(9, 5.5))
    for i in range(modelo.n):
        eixo.plot(plr * 100, modelo.curva_cop(i, plr), color=CORES_CHILLER[i], linewidth=2,
                  label=f"Chiller {i + 1} ({modelo.parametros.capacidade_tr[i]:.0f} TR)")
        ponto = modelo.plr_otimo(i)
        eixo.plot(ponto * 100, modelo.curva_cop(i, np.array([ponto]))[0], "o", color=CORES_CHILLER[i])
        eixo.annotate(f"PLR ótimo {ponto * 100:.1f}%", (ponto * 100, modelo.curva_cop(i, np.array([ponto]))[0]),
                      textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    eixo.axvspan(0, modelo.plr_min * 100, color="red", alpha=0.10, label="Região proibida (PLR < 20%)")
    eixo.set_xlabel("Fator de carga parcial, PLR (%)")
    eixo.set_ylabel("Coeficiente de performance, COP (kWt/kWe)")
    eixo.set_title("Curvas COP × PLR dos três chillers")
    eixo.grid(alpha=0.3)
    eixo.legend(loc="lower right")
    return _salvar(figura, pasta, "grafico_04_curvas_cop_x_plr.png")

def grafico_faixas_operacao(modelo, resultados: dict, pasta: str) -> str:
    """Gráfico 5 — Curvas COP x PLR sobrepostas às faixas REAIS de operação de cada estratégia.
    Em cada painel: a curva de cada chiller; um trecho grosso sobre a curva entre os percentis
    5 e 95 do PLR em que o chiller realmente operou; e um marcador no PLR médio. Só entram horas
    atendidas.
    """
    plr = np.linspace(0.2, 1.0, 200)
    figura, eixos = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for eixo, chave in zip(eixos.ravel(), ORDEM):
        df = resultados[chave]
        for i in range(modelo.n):
            eixo.plot(plr * 100, modelo.curva_cop(i, plr), color=CORES_CHILLER[i], linewidth=1, alpha=0.6)
            ligado = df["Atendida"] & (df[f"Carga_C{i + 1}_kWt"] > 0)
            valores = df.loc[ligado, f"PLR_C{i + 1}"].to_numpy()
            if len(valores) == 0:
                continue
            p5, p95, media = np.percentile(valores, 5), np.percentile(valores, 95), valores.mean()
            faixa = np.linspace(p5, p95, 50)
            eixo.plot(faixa * 100, modelo.curva_cop(i, faixa), color=CORES_CHILLER[i], linewidth=6,
                      solid_capstyle="butt",
                      label=f"Chiller {i + 1}: faixa P5–P95 = {p5 * 100:.0f}–{p95 * 100:.0f}% "
                            f"({len(valores)} h)")
            eixo.plot(media * 100, modelo.curva_cop(i, np.array([media]))[0], "k^", markersize=8)
        eixo.set_title(NOMES_ESTRATEGIAS[chave] + ("  (só horas atendidas)" if chave == "B" else ""))
        eixo.grid(alpha=0.3)
        eixo.legend(fontsize=8, loc="lower right")
    for eixo in eixos[1, :]:
        eixo.set_xlabel("PLR (%)")
    for eixo in eixos[:, 0]:
        eixo.set_ylabel("COP (kWt/kWe)")
    figura.suptitle("Faixas reais de operação sobre as curvas COP × PLR  (traço grosso = P5–P95; ▲ = PLR médio)",
                    fontsize=13)
    return _salvar(figura, pasta, "grafico_05_faixas_operacao_por_estrategia.png")

def grafico_potencia(resultados: dict, comuns, pasta: str) -> str:
    """Gráfico 6 — Comparação da potência elétrica consumida (horas comuns às 4 estratégias).

    Painel esquerdo: curva de duração (potência horária ordenada). Painel direito: potência
    média e máxima. Usa só horas comuns para que a B possa ser comparada com justiça.
    """
    figura, eixos = plt.subplots(1, 2, figsize=(13, 5.5))
    comuns_np = np.asarray(comuns)
    medias, maximos = [], []
    for chave in ORDEM:
        serie = resultados[chave].loc[comuns_np, "Pot_Total_kWe"].to_numpy()
        ordenada = np.sort(serie)[::-1]
        eixos[0].plot(np.arange(1, len(ordenada) + 1), ordenada, color=CORES[chave],
                      label=NOMES_ESTRATEGIAS[chave], linewidth=1.8)
        medias.append(serie.mean())
        maximos.append(serie.max())
    eixos[0].set_xlabel("Horas (ordenadas da maior para a menor potência)")
    eixos[0].set_ylabel("Potência elétrica total da central (kWe)")
    eixos[0].set_title("Curva de duração da potência elétrica")
    eixos[0].grid(alpha=0.3)
    eixos[0].legend()
    posicoes = np.arange(len(ORDEM))
    eixos[1].bar(posicoes - 0.2, medias, 0.4, label="Potência média", color=[CORES[c] for c in ORDEM])
    eixos[1].bar(posicoes + 0.2, maximos, 0.4, label="Potência máxima", color=[CORES[c] for c in ORDEM], alpha=0.5,
                 hatch="..")
    for x, m, mx in zip(posicoes, medias, maximos):
        eixos[1].text(x - 0.2, m, f"{m:.0f}", ha="center", va="bottom", fontsize=8)
        eixos[1].text(x + 0.2, mx, f"{mx:.0f}", ha="center", va="bottom", fontsize=8)
    eixos[1].set_xticks(posicoes)
    eixos[1].set_xticklabels([NOMES_ESTRATEGIAS[c].replace(" - ", "\n") for c in ORDEM])
    eixos[1].set_ylabel("Potência elétrica (kWe)")
    eixos[1].set_title("Potência média (cheio) e máxima (pontilhado)")
    eixos[1].grid(axis="y", alpha=0.3)
    figura.suptitle(f"Comparação da potência elétrica — horas comuns às 4 estratégias ({int(comuns_np.sum())} h)",
                    fontsize=13)
    return _salvar(figura, pasta, "grafico_06_comparacao_potencia.png")

def grafico_sensibilidade(tabela_cenarios, pasta: str) -> str:
    """Gráfico extra — custo anual por estratégia nos três cenários (horas comuns às estratégias)."""
    cenarios = list(dict.fromkeys(tabela_cenarios["Cenario"]))
    figura, eixo = plt.subplots(figsize=(11, 5.5))
    estrategias = ["A - Sequencial", "B - Igualitária", "C - Proporcional", "D - Otimizada"]
    largura = 0.8 / len(cenarios)
    posicoes = np.arange(len(estrategias))
    for k, cenario in enumerate(cenarios):
        sub = tabela_cenarios[tabela_cenarios["Cenario"] == cenario].set_index("Estrategia")
        valores = [sub.loc[e, "Custo_horas_comuns_R$"] / 1e6 for e in estrategias]
        eixo.bar(posicoes + (k - (len(cenarios) - 1) / 2) * largura, valores, largura, label=cenario)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels([e.replace(" - ", "\n") for e in estrategias])
    eixo.set_ylabel("Custo anual nas horas comuns (R$ milhões)")
    eixo.set_title("Análise de sensibilidade — custo anual (horas comuns às 4 estratégias)")
    eixo.grid(axis="y", alpha=0.3)
    eixo.legend()
    return _salvar(figura, pasta, "grafico_07_sensibilidade_custos.png")
