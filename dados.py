"""
dados.py — Leitura, validação e preparação dos dados da Central de Água Gelada (CAG).

Responsabilidades deste módulo
------------------------------
1. Ler os PARÂMETROS da aba ``Curvas_COP`` (capacidades, coeficientes das curvas COP,
   PLR mínimo, limite de partidas, fator de conversão TR -> kWt e tarifas).
2. Ler o PERFIL HORÁRIO da aba ``Perfil_Horario_8760h`` (8.760 linhas).
3. Validar os dados SEM corrigi-los silenciosamente: valores ausentes, datas duplicadas,
   continuidade das horas, coerência do calendário, coerência da tarifa, demanda atendível
   pela capacidade instalada e divergências com o calendário de feriados.

Regra de ouro (exigência do trabalho): os dados originais do professor NÃO são alterados.
O DataFrame lido é preservado; qualquer coluna adicional é criada em uma CÓPIA.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
import openpyxl
import pandas as pd

NOME_ABA_PARAMETROS = "Curvas_COP"
NOME_ABA_PERFIL = "Perfil_Horario_8760h"

COLUNAS_ESPERADAS = [
    "Data_Hora", "Mes", "Dia_Ano", "Hora", "Dia_Semana", "Posto_Tarifario",
    "Tarifa_kWh", "Temp_Externa_C", "Producao_ton_h", "Carga_Termica_kWt",
]

# Nomes dos dias da semana na mesma grafia usada na planilha (segunda = 0 ... domingo = 6).
NOMES_DIAS_SEMANA = {
    0: "Segunda-feira", 1: "Terça-feira", 2: "Quarta-feira", 3: "Quinta-feira",
    4: "Sexta-feira", 5: "Sábado", 6: "Domingo",
}

# 1) PARÂMETROS DA CENTRAL
@dataclass
class ParametrosCAG:
    """Agrupa todos os parâmetros fornecidos na aba ``Curvas_COP``.
    Atributos (todos lidos da planilha, nada é inventado):
        plr_minimo          -- PLR mínimo de um chiller ligado (adimensional, 0,20).
        plr_maximo          -- PLR máximo (1,00). Não consta como célula na planilha; vem do
                               enunciado ("PLR máximo de 100%") e é fixado aqui.
        max_partidas_dia    -- máximo de partidas por dia por chiller (2).
        kwt_por_tr          -- fator de conversão (3,51685 kWt por TR; é o valor da planilha).
        tarifa_ponta        -- R$/kWh no horário de ponta.
        tarifa_fora_ponta   -- R$/kWh fora de ponta.
        nomes               -- nomes dos equipamentos.
        capacidade_tr       -- capacidades nominais em TR.
        capacidade_kwt      -- capacidades nominais em kWt (TR x fator).
        coef_a, coef_b, coef_c -- coeficientes de COP(PLR) = a*PLR^2 + b*PLR + c.
    """
    plr_minimo: float
    plr_maximo: float
    max_partidas_dia: int
    kwt_por_tr: float
    tarifa_ponta: float
    tarifa_fora_ponta: float
    nomes: list
    capacidade_tr: list
    capacidade_kwt: list
    coef_a: list
    coef_b: list
    coef_c: list

    @property
    def numero_chillers(self) -> int:
        return len(self.nomes)

    @property
    def capacidade_total_kwt(self) -> float:
        return float(sum(self.capacidade_kwt))


def carregar_parametros(caminho_excel: str) -> ParametrosCAG:
    """Lê a aba ``Curvas_COP`` e devolve um objeto :class:`ParametrosCAG`.
    Entrada : caminho do arquivo .xlsx.
    Saída   : ParametrosCAG preenchido com os valores da planilha.
    A leitura é feita por POSIÇÃO de célula (B5..B9 e linhas 13 a 15), mas cada posição é
    conferida pelo RÓTULO da coluna A. Se a planilha mudar de layout, o programa para com um
    erro claro em vez de ler o número errado.
    """
    pasta = openpyxl.load_workbook(caminho_excel, data_only=False)
    aba = pasta[NOME_ABA_PARAMETROS]

    def valor_com_rotulo(linha: int, trecho_rotulo: str) -> float:
        rotulo = str(aba.cell(row=linha, column=1).value)
        if trecho_rotulo.lower() not in rotulo.lower():
            raise ValueError(
                f"Layout inesperado na linha {linha} da aba {NOME_ABA_PARAMETROS}: "
                f"esperava '{trecho_rotulo}' e encontrei '{rotulo}'."
            )
        return float(aba.cell(row=linha, column=2).value)

    plr_minimo = valor_com_rotulo(5, "PLR_min")
    max_partidas = int(valor_com_rotulo(6, "Partidas"))
    kwt_por_tr = valor_com_rotulo(7, "Conversão")
    tarifa_ponta = valor_com_rotulo(8, "Ponta")
    tarifa_fora_ponta = valor_com_rotulo(9, "Fora de Ponta")

    nomes, cap_tr, cap_kwt, a, b, c = [], [], [], [], [], []
    for linha in (13, 14, 15):
        nome = str(aba.cell(row=linha, column=1).value)
        if not nome.startswith("Chiller"):
            raise ValueError(f"Linha {linha} deveria descrever um chiller, mas contém '{nome}'.")
        nomes.append(nome)
        capacidade_em_tr = float(aba.cell(row=linha, column=2).value)
        cap_tr.append(capacidade_em_tr)
        # Na planilha a coluna C é uma FÓRMULA (=B*fator). Recalculamos aqui o mesmo produto.
        cap_kwt.append(capacidade_em_tr * kwt_por_tr)
        a.append(float(aba.cell(row=linha, column=4).value))
        b.append(float(aba.cell(row=linha, column=5).value))
        c.append(float(aba.cell(row=linha, column=6).value))

    return ParametrosCAG(
        plr_minimo=plr_minimo, plr_maximo=1.0, max_partidas_dia=max_partidas,
        kwt_por_tr=kwt_por_tr, tarifa_ponta=tarifa_ponta, tarifa_fora_ponta=tarifa_fora_ponta,
        nomes=nomes, capacidade_tr=cap_tr, capacidade_kwt=cap_kwt,
        coef_a=a, coef_b=b, coef_c=c,
    )

# 2) PERFIL HORÁRIO
def carregar_perfil(caminho_excel: str) -> pd.DataFrame:
    """Lê a aba ``Perfil_Horario_8760h`` SEM alterar nenhum valor.
    Apenas acrescenta a coluna ``Data_Hora_dt`` (tipo datetime), usada nos cálculos de
    calendário. A coluna original ``Data_Hora`` (texto) permanece intacta.
    """
    perfil = pd.read_excel(caminho_excel, sheet_name=NOME_ABA_PERFIL)
    perfil["Data_Hora_dt"] = pd.to_datetime(perfil["Data_Hora"])
    return perfil

# 3) CALENDÁRIO DE FERIADOS (apenas para SINALIZAR divergências, nunca para corrigir)
def _pascoa(ano: int) -> date:
    """Domingo de Páscoa pelo algoritmo gregoriano anônimo (Meeus/Jones/Butcher)."""
    a = ano % 19
    b, c = divmod(ano, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes, dia = divmod(h + l - 7 * m + 114, 31)
    return date(ano, mes, dia + 1)


def feriados_nacionais(ano: int) -> dict:
    """Devolve {data: descrição} dos feriados nacionais (e do Carnaval, ponto facultativo).
    Usado SOMENTE para sinalizar que a planilha classificou como 'Ponta' dias que, pelo
    calendário, poderiam ser tratados como feriados. A classificação do professor é mantida.
    """
    pascoa = _pascoa(ano)
    return {
        date(ano, 1, 1): "Confraternização Universal",
        pascoa - timedelta(days=48): "Carnaval (segunda) - ponto facultativo",
        pascoa - timedelta(days=47): "Carnaval (terça) - ponto facultativo",
        pascoa - timedelta(days=2): "Sexta-feira Santa",
        date(ano, 4, 21): "Tiradentes",
        date(ano, 5, 1): "Dia do Trabalho",
        pascoa + timedelta(days=60): "Corpus Christi",
        date(ano, 9, 7): "Independência",
        date(ano, 10, 12): "Nossa Senhora Aparecida",
        date(ano, 11, 2): "Finados",
        date(ano, 11, 15): "Proclamação da República",
        date(ano, 12, 25): "Natal",
    }

# 4) VALIDAÇÃO DOS DADOS
def validar_perfil(perfil: pd.DataFrame, parametros: ParametrosCAG):
    """Executa as verificações exigidas no enunciado e devolve (tabela_verificacoes, feriados).
    Nenhum dado é corrigido. Cada verificação é registrada com resultado e detalhe.
    Retorna:
        verificacoes -- DataFrame com colunas ``Verificacao``, ``Resultado``, ``Detalhe``.
        feriados_ponta -- DataFrame com os feriados em dia útil classificados como Ponta.
    """
    registros = []
    def registrar(verificacao: str, passou: bool, detalhe: str, informativo: bool = False):
        if informativo:
            resultado = "INFORMATIVO" if not passou else "OK"
        else:
            resultado = "OK" if passou else "FALHA"
        registros.append({"Verificacao": verificacao, "Resultado": resultado, "Detalhe": detalhe})

    # Estrutura
    faltantes = [c for c in COLUNAS_ESPERADAS if c not in perfil.columns]
    registrar("Colunas esperadas presentes", not faltantes, "todas presentes" if not faltantes else f"faltam: {faltantes}")
    registrar("Número de observações = 8.760", len(perfil) == 8760, f"{len(perfil)} linhas")

    # Valores ausentes
    ausentes = int(perfil[COLUNAS_ESPERADAS].isna().sum().sum())
    registrar("Valores ausentes", ausentes == 0, f"{ausentes} células vazias")

    # Datas duplicadas
    duplicadas = int(perfil["Data_Hora_dt"].duplicated().sum())
    registrar("Datas duplicadas", duplicadas == 0, f"{duplicadas} duplicatas")

    # Continuidade das horas
    saltos = perfil["Data_Hora_dt"].diff().dropna()
    descontinuidades = int((saltos != pd.Timedelta(hours=1)).sum())
    registrar("Continuidade horária (passo de 1 h)", descontinuidades == 0, f"{descontinuidades} saltos diferentes de 1 h")
    anos = sorted(perfil["Data_Hora_dt"].dt.year.unique().tolist())
    registrar("Ano simulado = 2026", anos == [2026], f"anos encontrados: {anos}")

    # Coerência dos campos de calendário
    dt = perfil["Data_Hora_dt"]
    registrar("Mes coerente com Data_Hora", bool((dt.dt.month == perfil["Mes"]).all()), "")
    registrar("Dia_Ano coerente com Data_Hora", bool((dt.dt.dayofyear == perfil["Dia_Ano"]).all()), "")
    registrar("Hora coerente com Data_Hora", bool((dt.dt.hour == perfil["Hora"]).all()), "")
    registrar("Dia_Semana coerente com Data_Hora",
              bool((dt.dt.dayofweek.map(NOMES_DIAS_SEMANA) == perfil["Dia_Semana"]).all()), "")

    # Tarifas
    ponta_esperada = (dt.dt.dayofweek < 5) & (dt.dt.hour >= 18) & (dt.dt.hour < 21)
    posto_ok = (perfil["Posto_Tarifario"] == "Ponta") == ponta_esperada
    registrar("Posto tarifário = regra 'seg-sex, 18h-20h59'", bool(posto_ok.all()),
              f"{int((~posto_ok).sum())} divergências; {int(ponta_esperada.sum())} h de ponta")
    tarifa_esperada = np.where(perfil["Posto_Tarifario"] == "Ponta",
                               parametros.tarifa_ponta, parametros.tarifa_fora_ponta)
    tarifa_ok = np.isclose(perfil["Tarifa_kWh"].to_numpy(), tarifa_esperada)
    registrar("Tarifa_kWh coerente com Posto e com a aba Curvas_COP", bool(tarifa_ok.all()),
              f"{int((~tarifa_ok).sum())} divergências")

    # Demanda x capacidade instalada
    carga = perfil["Carga_Termica_kWt"]
    cap_total = parametros.capacidade_total_kwt
    acima = int((carga > cap_total).sum())
    registrar("Demanda <= capacidade instalada total", acima == 0,
              f"{acima} h acima de {cap_total:,.1f} kWt; carga máxima = {carga.max():,.2f} kWt "
              f"({carga.max() / parametros.kwt_por_tr:,.1f} TR)")
    registrar("Demanda > 0 em todas as horas", bool((carga > 0).all()),
              f"carga mínima = {carga.min():,.2f} kWt")
    registrar("Demanda >= carga mínima do menor chiller (PLR_min x C1)",
              bool((carga >= parametros.plr_minimo * min(parametros.capacidade_kwt)).all()), "")

    # Divergência com o calendário de feriados (INFORMATIVO)
    feriados = feriados_nacionais(2026)
    linhas = []
    for dia, descricao in sorted(feriados.items()):
        if dia.weekday() < 5:  # só importa se cair em dia útil
            selecao = (dt.dt.date == dia) & (perfil["Hora"] == 18)
            if selecao.any() and perfil.loc[selecao, "Posto_Tarifario"].iloc[0] == "Ponta":
                linhas.append({"Data": dia.isoformat(), "Dia_Semana": NOMES_DIAS_SEMANA[dia.weekday()],
                               "Feriado": descricao, "Classificacao_na_planilha": "Ponta (18h-21h)"})
    feriados_ponta = pd.DataFrame(linhas)
    registrar("Feriados em dia útil classificados como Ponta",
              len(linhas) == 0,
              f"{len(linhas)} datas (classificação do professor MANTIDA; apenas sinalizada)",
              informativo=True)
    return pd.DataFrame(registros), feriados_ponta
