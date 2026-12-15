"""
main.py — Executa o simulador completo da Central de Água Gelada (CAG).
Como executar (PyCharm ou terminal):   python main.py

Fluxo
-----
 0. Cria a pasta ``resultados/`` (na raiz do projeto) e arquiva resultados de execuções anteriores.
 1. Lê e valida os dados (sem corrigi-los; a planilha original só é LIDA, nunca escrita).
 2. Simula as quatro estratégias (A, B, C, D) nas 8.760 horas.
 3. Calcula indicadores anuais, mensais, de operação e as comparações (incluindo as horas comuns).
 4. Linha de base energética (regressão OLS) sobre a Estratégia A.
 5. Análise de sensibilidade: (A) tarifa +10%; (B) COP do Chiller 1 -10%.
 6. Gera gráficos (PNG), CSVs, relatório Excel e resumo de execução — TUDO dentro de ``resultados/``.
 7. Executa as validações automáticas.
 8. VERIFICA no disco que cada arquivo previsto existe e não está vazio (não basta ter impresso
    no terminal) e grava um manifesto com a lista dos arquivos gerados.

Onde ficam os arquivos
----------------------
Todos os caminhos são montados a partir da localização deste arquivo (``__file__``); portanto o
projeto funciona em qualquer computador/pasta. A pasta ``resultados/`` é criada com
``os.makedirs(..., exist_ok=True)``.

Padrão de nomes (arquivos SEMPRE com o mesmo nome a cada execução, pois o cálculo é determinístico):
    horario_estrategia_<A|B|C|D>_<nome>.csv   resultados das 8.760 horas de cada estratégia
    horario_ponta_4estrategias.csv            vetor horário de potência das 4 estratégias (análise de ponta)
    tabela_NN_<assunto>.csv                  tabelas anuais, mensais, operação, não atendimento
    regressao_NN_<assunto>.csv/.txt          linha de base energética (OLS)
    sensibilidade_NN_<assunto>.csv           análise de sensibilidade
    validacao_NN_<assunto>.csv               verificação dos dados, feriados, testes automáticos
    grafico_NN_<assunto>.png                 gráficos
    relatorio_resultados.xlsx                todas as tabelas em um único Excel
    resumo_execucao.txt / manifesto_arquivos.csv
Para NÃO sobrescrever resultados anteriores sem necessidade, no início de cada execução os
arquivos já existentes em ``resultados/`` são MOVIDOS para ``resultados/_anteriores/<data_hora>/``.

Formato dos CSV: separador ';', decimal ',' e codificação UTF-8 com BOM, para abrir corretamente
no Excel em português do Brasil.
"""

from __future__ import annotations
import hashlib
import os
import shutil
import sys
import time
from datetime import datetime
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import analise
import graficos
from analise import NOMES_ESTRATEGIAS, ORDEM
from dados import carregar_parametros, carregar_perfil, validar_perfil
from estrategias import (estrategia_a_sequencial, estrategia_b_igualitaria, estrategia_c_proporcional,
                         montar_resultado, recalcular_potencia_e_custo)
from modelo import ModeloCAG
from otimizacao import estrategia_d_otimizada
from testes import executar_validacoes

# CAMINHOS (sempre relativos à localização do projeto)
PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
CAMINHO_EXCEL = os.path.join(PASTA_PROJETO, "Dados_CAG_8760h_Completo.xlsx")
PASTA_RESULTADOS = os.path.join(PASTA_PROJETO, "resultados")
PASTA_ANTERIORES = os.path.join(PASTA_RESULTADOS, "_anteriores")
FATOR_AUMENTO_TARIFA = 1.10     # Cenário A: +10% nas tarifas de ponta e fora de ponta
FATOR_COP_CHILLER_1 = 0.90      # Cenário B: COP do Chiller 1 reduzido em 10%
N_CHILLERS = 3                  # número de chillers do projeto (usado na exportação horária)
NOMES_HORARIO = {
    "A": "horario_estrategia_A_sequencial.csv",
    "B": "horario_estrategia_B_igualitaria.csv",
    "C": "horario_estrategia_C_proporcional.csv",
    "D": "horario_estrategia_D_otimizada.csv",
}

# Registro de TUDO o que o programa grava: (caminho, descrição). Usado na verificação final.
ARQUIVOS_GERADOS: list = []
# PREPARAÇÃO DA PASTA DE RESULTADOS
def preparar_pasta_resultados() -> str:
    """Cria ``resultados/`` se não existir e arquiva o conteúdo de execuções anteriores.
    Arquivos soltos em ``resultados/`` (de uma execução anterior) são movidos para
    ``resultados/_anteriores/AAAAMMDD_HHMMSS/``. Assim nada é sobrescrito sem necessidade e
    a pasta principal contém sempre apenas os resultados da execução mais recente.
    Se algum arquivo estiver aberto em outro programa (ex.: Excel no Windows), o movimento
    dele falha: o aviso é impresso e a execução continua.
    """
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)               # <- criação da pasta
    existentes = [f for f in os.listdir(PASTA_RESULTADOS)
                  if os.path.isfile(os.path.join(PASTA_RESULTADOS, f))]
    if existentes:
        destino = os.path.join(PASTA_ANTERIORES, datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(destino, exist_ok=True)
        for nome in existentes:
            try:
                shutil.move(os.path.join(PASTA_RESULTADOS, nome), os.path.join(destino, nome))
            except OSError as erro:
                print(f"  AVISO: não foi possível arquivar '{nome}' ({erro}). Feche o arquivo se estiver aberto.")
        print(f"  {len(existentes)} arquivo(s) da execução anterior arquivado(s) em: {destino}")
    return PASTA_RESULTADOS

def hash_arquivo(caminho: str) -> str:
    """SHA-256 do arquivo: prova de que a planilha original não foi modificada."""
    resumo = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()

# FUNÇÕES DE SALVAMENTO (todas gravam dentro de resultados/ e registram o arquivo)
def salvar_csv(tabela: pd.DataFrame, nome: str, descricao: str) -> str:
    """Grava ``tabela`` em ``resultados/<nome>`` (CSV ';' + decimal ',' + UTF-8 BOM)."""
    caminho = os.path.join(PASTA_RESULTADOS, nome)
    if tabela is None or len(tabela) == 0:
        tabela = pd.DataFrame({"Informacao": ["(sem registros)"]})
    tabela.to_csv(caminho, index=False, encoding="utf-8-sig", sep=";", decimal=",")
    ARQUIVOS_GERADOS.append((caminho, descricao))
    return caminho

def salvar_texto(texto: str, nome: str, descricao: str) -> str:
    caminho = os.path.join(PASTA_RESULTADOS, nome)
    with open(caminho, "w", encoding="utf-8") as arquivo:
        arquivo.write(texto)
    ARQUIVOS_GERADOS.append((caminho, descricao))
    return caminho

def registrar_grafico(caminho: str, descricao: str) -> str:
    ARQUIVOS_GERADOS.append((caminho, descricao))
    return caminho

def formatar_planilha(escritor, nome_aba: str, dataframe: pd.DataFrame):
    """Formatação simples e legível: cabeçalho em negrito, larguras ajustadas, fonte Arial."""
    aba = escritor.sheets[nome_aba]
    fonte = Font(name="Arial", size=10)
    cabecalho = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    preenchimento = PatternFill("solid", fgColor="1F4E78")
    for linha in aba.iter_rows():
        for celula in linha:
            celula.font = fonte
    for celula in aba[1]:
        celula.font = cabecalho
        celula.fill = preenchimento
        celula.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for indice, coluna in enumerate(dataframe.columns, start=1):
        maior = max([len(str(coluna))] + [len(f"{v:,.2f}" if isinstance(v, float) else str(v))
                                          for v in dataframe[coluna].head(200)])
        aba.column_dimensions[get_column_letter(indice)].width = min(max(12, maior + 2), 60)
    aba.freeze_panes = "A2"

def salvar_excel(abas: dict, nome: str, descricao: str) -> str:
    """Grava várias tabelas, uma por aba, em ``resultados/<nome>`` (.xlsx)."""
    caminho = os.path.join(PASTA_RESULTADOS, nome)
    with pd.ExcelWriter(caminho, engine="openpyxl") as escritor:
        for nome_aba, tabela in abas.items():
            if tabela is None or len(tabela) == 0:
                tabela = pd.DataFrame({"Informacao": ["(sem registros)"]})
            tabela.to_excel(escritor, sheet_name=nome_aba[:31], index=False)
            formatar_planilha(escritor, nome_aba[:31], tabela)
    ARQUIVOS_GERADOS.append((caminho, descricao))
    return caminho

# SIMULAÇÃO
def simular_todas(parametros, perfil, modelo: ModeloCAG) -> dict:
    """Roda as quatro estratégias com um dado modelo e devolve {chave: DataFrame horário}."""
    demanda = perfil["Carga_Termica_kWt"].to_numpy()
    dias = perfil["Dia_Ano"].to_numpy()
    limite = parametros.max_partidas_dia
    resultados = {}
    for chave, funcao in (("A", estrategia_a_sequencial), ("B", estrategia_b_igualitaria),
                          ("C", estrategia_c_proporcional)):
        mascaras, cargas, atendida, motivo = funcao(modelo, demanda, dias, limite)
        resultados[chave] = montar_resultado(perfil, modelo, mascaras, cargas, atendida, motivo)
    mascaras, cargas, atendida, motivo, dias_ruins = estrategia_d_otimizada(modelo, demanda, dias, limite)
    if dias_ruins:
        print(f"  ATENÇÃO: a programação dinâmica não achou solução viável em {len(dias_ruins)} dias: {dias_ruins}")
    resultados["D"] = montar_resultado(perfil, modelo, mascaras, cargas, atendida, motivo)
    return resultados

def gerar_premissas() -> pd.DataFrame:
    """Decisões, hipóteses e limitações — vão para o Excel, para o CSV e para o relatório."""
    itens = [
        ("Dados", "Todos os dados e curvas do professor foram usados sem alteração. A planilha só é lida (o SHA-256 é conferido antes e depois da execução). O fator 1 TR = 3,51685 kWt é o da planilha (o PDF cita 3,517 de forma arredondada)."),
        ("Dados", "Os 11 feriados em dia útil classificados como 'Ponta' pela planilha foram MANTIDOS; apenas sinalizados na aba/arquivo de validação."),
        ("Estado inicial", "A planta está totalmente desligada em 01/01/2026 às 0h; ligar nessa hora conta como partida. O contador de partidas zera às 0h de cada dia; chiller ligado desde o dia anterior não conta partida nova."),
        ("Estratégia A (H1)", "Sequencial com reserva do PLR mínimo dos chillers seguintes: o chiller anterior pode ficar um pouco abaixo de 100% para que o seguinte entre com PLR >= 20%."),
        ("Estratégia B (H2)", "Definição LITERAL: divisão igual em kWt entre o MENOR número de chillers viáveis (desempate: menor capacidade total). Quando não há divisão igual viável a hora é registrada como NÃO ATENDIDA. Não se usa divisão limitada pela capacidade."),
        ("Estratégia B", "Os resultados da B referem-se SOMENTE às horas atendidas e não são diretamente comparáveis ao anual das demais. A comparação justa usa as horas comuns às quatro estratégias."),
        ("Estratégia C (H3)", "Maior número de chillers cujo PLR comum esteja em [20%, 100%] (na prática, os três). Se os três não forem viáveis, o menor conjunto viável."),
        ("Partidas (H4)", "Uma partida só ocorre se o chiller tem saldo no dia. Um chiller ligado que já usou (máx - 1) partidas é RETIDO ligado enquanto o PLR permitir (reserva de 1 partida), pois desligá-lo esgotaria o saldo em dias de carga oscilante. Sem alternativa válida, a hora é registrada como não atendida ('limite_partidas')."),
        ("Hora não atendida", "Nenhuma carga é despachada (potência = 0; a hora não entra nos totais de consumo e custo). O estado ligado/desligado anterior é preservado apenas para manter coerente a contagem de partidas."),
        ("Estratégia D", "Minimiza a potência elétrica total. Enumera os 7 conjuntos de chillers; para cada um, o Nelder-Mead adaptativo (Anexo I) otimiza a distribuição contínua (múltiplas partidas, pois P(Q) não é convexa); uma programação dinâmica por dia escolhe a sequência de conjuntos que minimiza a energia do dia respeitando 2 partidas/dia."),
        ("Estratégia D", "Para 2 chillers ligados o problema tem 1 variável (n = 1) e a fórmula do Anexo I dá delta = 0 (encolhimento degenerado); usou-se delta = 0,5 nesse caso. Os demais parâmetros seguem o Anexo I."),
        ("Estratégia D", "LIMITAÇÃO: otimização dia a dia, sem olhar o dia seguinte; o ótimo global do ano com acoplamento entre dias pode ser ligeiramente melhor. O Nelder-Mead é uma busca local: a ausência de mínimo melhor foi verificada por grade e SLSQP em amostras, não provada para todas as horas."),
        ("Estratégia D", "Como o objetivo é a POTÊNCIA (kWe), a tarifa não altera o despacho; ela só entra no custo. Por isso no Cenário A (tarifa +10%) o despacho permanece o mesmo."),
        ("Regressão", "E_base = b0 + b1 T_ext + b2 P_prod sobre o consumo da Estratégia A: ajuste horário (kWh/h, °C, t/h) e diário (kWh/dia, °C médio, t/dia). Resíduos podem ter autocorrelação serial (ver Durbin-Watson), o que reduz a confiabilidade dos p-valores clássicos."),
        ("Sensibilidade B", "COP do Chiller 1 multiplicado por 0,9 (coeficientes da curva intactos). A, B e C mantêm o despacho (suas regras não dependem do COP) e têm a potência recalculada; a D é REOTIMIZADA. Também se mostra a D 'sem reotimizar' para isolar o valor de reotimizar."),
    ]
    return pd.DataFrame(itens, columns=["Tema", "Decisao_ou_limitacao"])

# VERIFICAÇÃO FINAL DO QUE FOI GRAVADO
def verificar_exportacoes() -> pd.DataFrame:
    """Confere NO DISCO se cada arquivo registrado existe, está dentro de resultados/ e não está vazio."""
    linhas = []
    raiz = os.path.abspath(PASTA_RESULTADOS)
    for caminho, descricao in ARQUIVOS_GERADOS:
        existe = os.path.isfile(caminho)
        tamanho = os.path.getsize(caminho) if existe else 0
        dentro = os.path.abspath(caminho).startswith(raiz + os.sep)
        linhas.append({
            "Arquivo": os.path.relpath(caminho, PASTA_PROJETO).replace(os.sep, "/"),
            "Descricao": descricao,
            "Existe": existe, "Tamanho_KB": round(tamanho / 1024.0, 1),
            "Dentro_de_resultados": dentro,
            "Status": "OK" if (existe and tamanho > 0 and dentro) else "FALHA",
        })
    return pd.DataFrame(linhas)

def main() -> int:
    inicio = time.time()
    print("0) Preparando a pasta resultados/ ...")
    preparar_pasta_resultados()
    hash_antes = hash_arquivo(CAMINHO_EXCEL)

    # Dados
    print("1) Lendo e validando os dados...")
    parametros = carregar_parametros(CAMINHO_EXCEL)
    perfil = carregar_perfil(CAMINHO_EXCEL)
    verificacoes, feriados_ponta = validar_perfil(perfil, parametros)
    print(verificacoes.to_string(index=False))

    # Simulação das 4 estratégias
    print("\n2) Simulando as 4 estratégias (a D leva ~30 s)...")
    modelo = ModeloCAG(parametros)
    resultados = simular_todas(parametros, perfil, modelo)
    for chave in ORDEM:
        salvar_csv(resultados[chave], NOMES_HORARIO[chave],
                   f"Resultados horários (8.760 h) da Estratégia {NOMES_ESTRATEGIAS[chave]}")

    # >>> ANÁLISE DE HORÁRIO DE PONTA: exportação do vetor horário das 4 estratégias <<<
    # Gera resultados/horario_ponta_4estrategias.csv (8.760 linhas) com posto tarifário,
    # tarifa e potência total de cada estratégia. Não altera nenhuma lógica de despacho.
    print("\n2.1) Exportando vetor horário para análise de horário de ponta...")
    caminho_saida_ponta = os.path.join(PASTA_RESULTADOS, "horario_ponta_4estrategias.csv")
    analise.exportar_horario_ponta(
        resultados=resultados,
        n_chillers=N_CHILLERS,
        caminho_perfil=CAMINHO_EXCEL,
        caminho_saida=caminho_saida_ponta,
    )
    ARQUIVOS_GERADOS.append((caminho_saida_ponta,
                             "Vetor horário (8.760 h) de potência das 4 estratégias, com posto tarifário e tarifa (análise de horário de ponta)"))

    # Indicadores
    print("3) Calculando indicadores...")
    tab_anual = analise.tabela_anual(resultados)
    tab_b = analise.tabela_b_horas_atendidas(resultados["B"], resultados["A"])
    tab_comuns = analise.comparacao_horas_comuns(resultados)
    consumo_mensal, custo_mensal, consumo_mensal_comuns = analise.tabela_mensal(resultados)
    tab_operacao = analise.tabela_operacao_chillers(resultados)
    tab_nao_atendimento = analise.tabela_nao_atendimento(resultados)
    comuns = analise.mascara_horas_comuns(resultados)

    # Linha de base
    print("4) Ajustando a linha de base energética (OLS)...")
    regressao = analise.regressao_linha_base(resultados["A"])
    tab_ide = analise.indicador_ide(resultados)
    tab_economia_ajustada = analise.economia_ajustada_pela_linha_de_base(regressao, resultados)

    # Sensibilidade
    print("5) Análise de sensibilidade (reotimiza a D no cenário B, ~30 s)...")
    cenario_original = analise.resumo_cenario("Original", resultados)
    # Cenário A: tarifa +10% (o despacho não muda; só o custo).
    res_tarifa = {c: recalcular_potencia_e_custo(resultados[c], modelo, FATOR_AUMENTO_TARIFA) for c in ORDEM}
    cenario_tarifa = analise.resumo_cenario("A: tarifa +10%", res_tarifa)
    # Cenário B: COP do Chiller 1 -10%.
    modelo_degradado = ModeloCAG(parametros, fator_cop=(FATOR_COP_CHILLER_1, 1.0, 1.0))
    res_cop = {c: recalcular_potencia_e_custo(resultados[c], modelo_degradado) for c in ("A", "B", "C")}
    res_cop["D_sem_reotimizar"] = recalcular_potencia_e_custo(resultados["D"], modelo_degradado)
    demanda = perfil["Carga_Termica_kWt"].to_numpy()
    dias = perfil["Dia_Ano"].to_numpy()
    m, c, a, mo, _ = estrategia_d_otimizada(modelo_degradado, demanda, dias, parametros.max_partidas_dia)
    res_cop["D"] = montar_resultado(perfil, modelo_degradado, m, c, a, mo)
    chaves_cop = ["A", "B", "C", "D", "D_sem_reotimizar"]
    cenario_cop = analise.resumo_cenario("B: COP do Chiller 1 -10%", res_cop, chaves=chaves_cop)
    tab_sensibilidade = pd.concat([cenario_original, cenario_tarifa, cenario_cop], ignore_index=True)
    variacoes = pd.concat([
        analise.variacao_frente_ao_cenario_base(cenario_original, cenario_tarifa),
        analise.variacao_frente_ao_cenario_base(cenario_original, cenario_cop),
    ], ignore_index=True)
    operacao_c1 = pd.concat([
        analise.operacao_chiller1("Original", resultados, ORDEM),
        analise.operacao_chiller1("B: COP do Chiller 1 -10%", res_cop, chaves_cop),
    ], ignore_index=True)

    # Gráficos (todos gravados em resultados/)
    print("6) Gerando gráficos em resultados/ ...")
    registrar_grafico(graficos.grafico_consumo_mensal(consumo_mensal, PASTA_RESULTADOS),
                      "Gráfico 1 - consumo mensal (MWh/mês) das 4 estratégias")
    registrar_grafico(graficos.grafico_comparacao_anual(
        tab_anual, tab_comuns, PASTA_RESULTADOS, "Consumo_MWh", "Consumo anual (MWh/ano)",
        lambda v: f"{v:,.0f}", "Comparação do consumo anual de energia elétrica",
        "grafico_02_consumo_anual.png"), "Gráfico 2 - consumo anual (ano completo e horas comuns)")
    registrar_grafico(graficos.grafico_comparacao_anual(
        tab_anual, tab_comuns, PASTA_RESULTADOS, "Custo_R$", "Custo anual (R$/ano)",
        lambda v: f"R$ {v / 1e6:,.2f} mi", "Comparação do custo anual com energia elétrica",
        "grafico_03_custo_anual.png"), "Gráfico 3 - custo anual (ano completo e horas comuns)")
    registrar_grafico(graficos.grafico_curvas_cop(modelo, PASTA_RESULTADOS),
                      "Gráfico 4 - curvas COP x PLR dos 3 chillers")
    registrar_grafico(graficos.grafico_faixas_operacao(modelo, resultados, PASTA_RESULTADOS),
                      "Gráfico 5 - faixas reais de operação sobre as curvas COP x PLR")
    registrar_grafico(graficos.grafico_potencia(resultados, comuns, PASTA_RESULTADOS),
                      "Gráfico 6 - comparação da potência elétrica (horas comuns)")
    registrar_grafico(graficos.grafico_sensibilidade(tab_sensibilidade[tab_sensibilidade["Estrategia"].isin(
        [NOMES_ESTRATEGIAS[c] for c in ORDEM])], PASTA_RESULTADOS),
        "Gráfico 7 - custo anual nos cenários de sensibilidade")

    # Validações
    print("7) Executando validações automáticas...")
    validacoes = executar_validacoes(parametros, perfil, modelo, resultados, CAMINHO_EXCEL)

    # Tabelas, relatório e resumo
    print("8) Salvando tabelas, relatório Excel e resumo em resultados/ ...")
    coef_h = regressao["horario"]["coeficientes"]
    coef_d = regressao["diario"]["coeficientes"]
    est_h = pd.DataFrame(list(regressao["horario"]["estatisticas"].items()), columns=["Estatistica", "Valor"])
    est_d = pd.DataFrame(list(regressao["diario"]["estatisticas"].items()), columns=["Estatistica", "Valor"])
    premissas = gerar_premissas()

    salvar_csv(tab_anual, "tabela_01_comparativa_anual.csv", "Tabela comparativa anual (4 estratégias; B = só horas atendidas)")
    salvar_csv(tab_b, "tabela_02_estrategia_B_horas_atendidas.csv", "Estratégia B: horas atendidas/não atendidas, consumo e custo nas horas viáveis")
    salvar_csv(tab_comuns, "tabela_03_comparacao_horas_comuns.csv", "Comparação das 4 estratégias nas horas comuns")
    salvar_csv(consumo_mensal, "tabela_04_consumo_mensal_MWh.csv", "Consumo mensal (MWh/mês) por estratégia")
    salvar_csv(custo_mensal, "tabela_05_custo_mensal_reais.csv", "Custo mensal (R$/mês) por estratégia")
    salvar_csv(consumo_mensal_comuns, "tabela_06_consumo_mensal_horas_comuns_MWh.csv", "Consumo mensal (MWh) nas horas comuns")
    salvar_csv(tab_operacao, "tabela_07_operacao_chillers.csv", "Partidas, horas de funcionamento e PLR de cada chiller por estratégia")
    salvar_csv(tab_nao_atendimento, "tabela_08_horas_nao_atendidas.csv", "Horas não atendidas por estratégia e motivo")
    salvar_csv(coef_h, "regressao_01_horaria_coeficientes.csv", "Regressão horária: coeficientes, erro padrão, p-valores")
    salvar_csv(est_h, "regressao_02_horaria_estatisticas.csv", "Regressão horária: R2, R2 ajustado, erro padrão, F, Durbin-Watson")
    salvar_csv(coef_d, "regressao_03_diaria_coeficientes.csv", "Regressão diária: coeficientes, erro padrão, p-valores")
    salvar_csv(est_d, "regressao_04_diaria_estatisticas.csv", "Regressão diária: R2, R2 ajustado, erro padrão, F, Durbin-Watson")
    salvar_csv(tab_ide, "regressao_05_ide_por_estrategia.csv", "Indicador de desempenho energético (kWh/t) por estratégia")
    salvar_csv(tab_economia_ajustada, "regressao_06_economia_ajustada_linha_de_base.csv", "Economia ajustada pela linha de base (IPMVP)")
    texto_regressao = ("REGRESSÃO HORÁRIA (statsmodels OLS)\n" + regressao["horario"]["equacao"] + "\n\n"
                       + regressao["horario"]["modelo"].summary().as_text()
                       + "\n\nREGRESSÃO DIÁRIA (statsmodels OLS)\n" + regressao["diario"]["equacao"] + "\n\n"
                       + regressao["diario"]["modelo"].summary().as_text() + "\n")
    salvar_texto(texto_regressao, "regressao_07_resumo_statsmodels.txt", "Saída completa do statsmodels (horária e diária)")
    salvar_csv(tab_sensibilidade, "sensibilidade_01_resumo_cenarios.csv", "Sensibilidade: consumo, custo e economias por cenário")
    salvar_csv(variacoes, "sensibilidade_02_variacao_frente_ao_original.csv", "Sensibilidade: variação de consumo e custo frente ao cenário original")
    salvar_csv(operacao_c1, "sensibilidade_03_operacao_chiller1.csv", "Sensibilidade: uso do Chiller 1 nos cenários")
    salvar_csv(res_cop["D"], "sensibilidade_04_horario_cenarioB_D_reotimizada.csv", "Cenário B (COP Chiller 1 -10%): resultados horários da D reotimizada")
    salvar_csv(verificacoes, "validacao_01_verificacao_dos_dados.csv", "Verificação dos dados de entrada")
    salvar_csv(feriados_ponta, "validacao_02_feriados_classificados_como_ponta.csv", "Feriados em dia útil classificados como Ponta (sinalizados, não corrigidos)")
    salvar_csv(validacoes, "validacao_03_testes_automaticos.csv", "Resultado dos testes automáticos do simulador")
    salvar_csv(premissas, "premissas_e_limitacoes.csv", "Decisões, hipóteses e limitações")

    abas = {
        "Resumo_Anual": tab_anual, "B_Horas_Atendidas": tab_b, "Horas_Comuns": tab_comuns,
        "Consumo_Mensal_MWh": consumo_mensal, "Custo_Mensal_R$": custo_mensal,
        "Consumo_Mensal_Comuns": consumo_mensal_comuns, "Operacao_Chillers": tab_operacao,
        "Nao_Atendimento": tab_nao_atendimento, "Regr_Horaria_Coef": coef_h, "Regr_Horaria_Stats": est_h,
        "Regr_Diaria_Coef": coef_d, "Regr_Diaria_Stats": est_d, "IDE": tab_ide,
        "Economia_Ajustada": tab_economia_ajustada, "Sensibilidade": tab_sensibilidade,
        "Sens_Variacoes": variacoes, "Sens_Operacao_C1": operacao_c1,
        "Verificacao_Dados": verificacoes, "Feriados_em_Ponta": feriados_ponta,
        "Validacoes": validacoes, "Premissas": premissas,
    }
    salvar_excel(abas, "relatorio_resultados.xlsx", "Relatório Excel com todas as tabelas (indicadores mensais e anuais, regressão, sensibilidade)")

    hash_depois = hash_arquivo(CAMINHO_EXCEL)
    planilha_intacta = hash_antes == hash_depois
    falhas_testes = int((validacoes["Resultado"] == "FALHA").sum())
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    resumo = []
    resumo.append("RESUMO DA EXECUÇÃO - SIMULADOR DA CENTRAL DE ÁGUA GELADA (CAG)")
    resumo.append(f"Data/hora: {datetime.now():%d/%m/%Y %H:%M:%S}")
    resumo.append(f"Planilha original: {os.path.basename(CAMINHO_EXCEL)} | SHA-256 antes e depois "
                  f"{'IGUAIS (planilha NÃO foi modificada)' if planilha_intacta else 'DIFERENTES (ATENÇÃO!)'}")
    resumo.append(f"  {hash_depois}")
    resumo.append("\nTABELA COMPARATIVA ANUAL (B = apenas horas atendidas, NÃO comparável ao anual das demais)")
    resumo.append(tab_anual.drop(columns=["Observacao"]).round(2).to_string(index=False))
    resumo.append("\nESTRATÉGIA B - ATENDIMENTO E CONSUMO NAS HORAS VIÁVEIS")
    resumo.append(tab_b.round(2).to_string(index=False))
    resumo.append("\nCOMPARAÇÃO NAS HORAS COMUNS (as 4 estratégias atendem a demanda)")
    resumo.append(tab_comuns.round(2).to_string(index=False))
    resumo.append("\nLINHA DE BASE (ajuste horário): " + regressao["horario"]["equacao"])
    resumo.append(regressao["horario"]["coeficientes"].round(5).to_string(index=False))
    resumo.append(str({k: round(v, 4) for k, v in regressao["horario"]["estatisticas"].items()}))
    resumo.append("\nSENSIBILIDADE")
    resumo.append(tab_sensibilidade[["Cenario", "Estrategia", "Consumo_MWh", "Custo_R$",
                                     "Economia_fin_horas_comuns_R$", "Economia_fin_horas_comuns_pct"]].round(2).to_string(index=False))
    resumo.append(f"\nTESTES AUTOMÁTICOS: {int((validacoes['Resultado'] == 'OK').sum())} OK, "
                  f"{falhas_testes} FALHA(S), {int((validacoes['Resultado'] == 'INFORMATIVO').sum())} informativos "
                  "(detalhes em validacao_03_testes_automaticos.csv)")
    resumo.append(f"Tempo de execução até aqui: {time.time() - inicio:.1f} s")
    texto_resumo = "\n".join(resumo) + "\n"
    salvar_texto(texto_resumo, "resumo_execucao.txt", "Resumo textual da execução (tabelas principais, regressão, sensibilidade)")

    # 9) Manifesto e verificação no disco -----------------------------------------------
    manifesto = verificar_exportacoes()
    salvar_csv(manifesto, "manifesto_arquivos.csv", "Lista dos arquivos gerados nesta execução")
    manifesto = verificar_exportacoes()       # inclui o próprio manifesto
    falhas_arquivos = int((manifesto["Status"] != "OK").sum())

    print("\n" + "=" * 100)
    print(texto_resumo)
    print("=" * 100)
    print("TESTES AUTOMÁTICOS")
    print(validacoes.to_string(index=False))
    print("\nVERIFICAÇÃO DOS ARQUIVOS GRAVADOS EM resultados/ (conferidos no disco)")
    print(manifesto[["Arquivo", "Tamanho_KB", "Status"]].to_string(index=False))
    print(f"\nArquivos gravados: {len(manifesto)} | com falha: {falhas_arquivos}")
    print(f"Planilha original intacta: {planilha_intacta}")
    print(f"Falhas nos testes automáticos: {falhas_testes}")
    print(f"Tempo total: {time.time() - inicio:.1f} s")
    return 0 if (falhas_arquivos == 0 and falhas_testes == 0 and planilha_intacta) else 1

if __name__ == "__main__":
    sys.exit(main())
