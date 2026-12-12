"""
estrategias.py — Estratégias A (sequencial), B (igualitária) e C (proporcional) + utilitários.
Estrutura comum às três estratégias de regra fixa
-------------------------------------------------
Cada estratégia é descrita por DUAS funções pequenas:

  * ``distribuir(modelo, mascara, q)`` -> lista de 3 cargas (kWt) ou None
        Diz como a carga ``q`` é dividida entre os chillers do conjunto ``mascara`` segundo a
        lógica da estratégia. Devolve None se a lógica não consegue atender ``q`` com esse
        conjunto respeitando 20% <= PLR <= 100%.

  * ``ordem_de_preferencia(modelo, q)`` -> lista de máscaras
        Lista de conjuntos candidatos, do mais preferido ao menos preferido.

O simulador (``simular_regra``) percorre as 8.760 horas e, em cada hora, escolhe o PRIMEIRO
candidato que (i) a estratégia consegue distribuir e (ii) não exige uma partida além do limite
diário. Quando isso falha, a hora é registrada como NÃO ATENDIDA, com o motivo.

DECISÕES E HIPÓTESES ADOTADAS (documentadas conforme exigido)
-------------------------------------------------------------
H1 (Estratégia A) — Para que o chiller seguinte entre respeitando PLR >= 20%, o chiller
    anterior pode ficar um pouco abaixo de 100%. Sem isso, em 655 h (degrau C1->C2) e em 1.926 h
    (degrau C2->C3) a sobra seria menor que 20% do chiller seguinte e a regra "C1 a 100%" seria
    impossível. A distribuição é "encher em ordem, deixando reservado o mínimo dos seguintes".

H2 (Estratégia B) — Definição LITERAL do PDF: divisão IGUAL em kWt entre o MENOR número de
    chillers capazes de atender. Entre os conjuntos do menor tamanho viável escolhe-se o de
    MENOR capacidade total (desempate pelo número da máscara). Quando nenhum conjunto permite
    divisão igual dentro de [20%, 100%] (821 h), a demanda é registrada como NÃO ATENDIDA pela
    Estratégia B. NÃO se usa divisão limitada pela capacidade (decisão do usuário).

H3 (Estratégia C) — O PDF não diz quais chillers ficam ligados. Adota-se o MAIOR número de
    chillers cujo PLR comum Q / soma(C_ligados) esteja em [20%, 100%] (na prática, os três
    ligados em 8.466 h). Quando os três não são viáveis (carga baixa), usa-se o MENOR conjunto
    viável (menor número de chillers, desempate por menor capacidade).

H4 (Partidas, A/B/C) — Uma nova partida só é permitida se o chiller ainda tem saldo no dia.
    Se a regra preferida exigir uma partida sem saldo, o simulador tenta o PRÓXIMO conjunto da
    ordem de preferência (que tipicamente mantém ligado um chiller que já estava ligado). Se
    nenhum servir, a hora é registrada como NÃO ATENDIDA por 'limite_partidas'.

CONVENÇÃO PARA HORA NÃO ATENDIDA: nenhuma carga é despachada (carga = potência = 0, e a hora
NÃO entra nos totais de consumo/custo). O estado ligado/desligado dos chillers é preservado
do instante anterior apenas para que a contagem de partidas continue coerente.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from modelo import ModeloCAG
from otimizacao import indices_da_mascara, conjunto_e_viavel, TOLERANCIA_VIABILIDADE

TODAS_AS_MASCARAS = list(range(1, 8))

# Número de partidas diárias reservadas (ver comentário em ``simular_regra``).
RESERVA_PARTIDAS = 1

def _capacidade_do_conjunto(modelo: ModeloCAG, indices) -> float:
    return sum(modelo.cap[i] for i in indices)

def _popcount(valor: int) -> int:
    return bin(valor).count("1")

# ESTRATÉGIA A — SEQUENCIAL
def distribuir_sequencial(modelo: ModeloCAG, mascara: int, q: float):
    """Enche os chillers em ordem (menor índice primeiro), deixando reservado o PLR mínimo
    dos chillers seguintes (H1). O último chiller do conjunto recebe o restante.
    """
    indices = indices_da_mascara(mascara, modelo.n)
    if not conjunto_e_viavel(modelo, indices, q):
        return None
    minimos = {i: modelo.plr_min * modelo.cap[i] for i in indices}
    cargas = [0.0] * modelo.n
    restante = q
    for posicao, i in enumerate(indices):
        if posicao == len(indices) - 1:
            cargas[i] = restante
        else:
            reserva = sum(minimos[j] for j in indices[posicao + 1:])
            cargas[i] = min(modelo.cap[i] * modelo.plr_max, restante - reserva)
            restante -= cargas[i]
    return cargas

def preferencia_sequencial(modelo: ModeloCAG, q: float):
    """Conjunto principal: {1} se Q <= C1; {1,2} se Q <= C1+C2; senão {1,2,3}.
    Os demais conjuntos entram como alternativas (usadas só se as partidas bloquearem o
    principal), ordenados pela proximidade com o principal (menor diferença simétrica).
    """
    c1, c2 = modelo.cap[0], modelo.cap[1]
    if q <= c1:
        principal = 0b001
    elif q <= c1 + c2:
        principal = 0b011
    else:
        principal = 0b111
    outros = sorted((m for m in TODAS_AS_MASCARAS if m != principal),
                    key=lambda m: (_popcount(m ^ principal), m))
    return [principal] + outros

# ESTRATÉGIA B — IGUALITÁRIA
def distribuir_igual(modelo: ModeloCAG, mascara: int, q: float):
    """Divide Q em partes IGUAIS (kWt) entre os chillers ligados. Só é válida se cada parte
    cabe em [PLR_min x C_i, C_i] para TODOS os chillers do conjunto.
    """
    indices = indices_da_mascara(mascara, modelo.n)
    parte = q / len(indices)
    cargas = [0.0] * modelo.n
    for i in indices:
        minimo = modelo.plr_min * modelo.cap[i]
        maximo = modelo.plr_max * modelo.cap[i]
        if parte < minimo - TOLERANCIA_VIABILIDADE or parte > maximo + TOLERANCIA_VIABILIDADE:
            return None
        cargas[i] = parte
    return cargas

def preferencia_igual(modelo: ModeloCAG, q: float):
    """Conjuntos com divisão igual viável, do MENOR número de chillers para o maior;
    desempate por menor capacidade total (H2). Conjuntos inviáveis ficam de fora: se a lista
    ficar vazia, a hora é 'sem_arranjo_viavel'.
    """
    viaveis = [m for m in TODAS_AS_MASCARAS if distribuir_igual(modelo, m, q) is not None]
    viaveis.sort(key=lambda m: (_popcount(m),
                                _capacidade_do_conjunto(modelo, indices_da_mascara(m, modelo.n)), m))
    return viaveis

# ESTRATÉGIA C — PROPORCIONAL À CAPACIDADE
def distribuir_proporcional(modelo: ModeloCAG, mascara: int, q: float):
    """Todos os ligados trabalham com o MESMO PLR = Q / soma(C_ligados); Q_i = PLR x C_i."""
    indices = indices_da_mascara(mascara, modelo.n)
    plr = q / _capacidade_do_conjunto(modelo, indices)
    if plr < modelo.plr_min - TOLERANCIA_VIABILIDADE or plr > modelo.plr_max + TOLERANCIA_VIABILIDADE:
        return None
    cargas = [0.0] * modelo.n
    for i in indices:
        cargas[i] = plr * modelo.cap[i]
    return cargas

def preferencia_proporcional(modelo: ModeloCAG, q: float):
    """H3: maior número de chillers com PLR comum viável (desempate: maior capacidade).
    Se os três não são viáveis (carga baixa), o MENOR conjunto viável (desempate: menor capacidade).
    """
    viaveis = [m for m in TODAS_AS_MASCARAS if distribuir_proporcional(modelo, m, q) is not None]
    if 0b111 in viaveis:
        viaveis.sort(key=lambda m: (-_popcount(m),
                                    -_capacidade_do_conjunto(modelo, indices_da_mascara(m, modelo.n)), -m))
    else:
        viaveis.sort(key=lambda m: (_popcount(m),
                                    _capacidade_do_conjunto(modelo, indices_da_mascara(m, modelo.n)), m))
    return viaveis

# SIMULADOR GENÉRICO (controle de estado e de partidas)
def simular_regra(modelo: ModeloCAG, demanda_kwt, dia_do_ano, max_partidas,
                  funcao_distribuicao, funcao_preferencia):
    """Simula as 8.760 h de uma estratégia de regra fixa, controlando as partidas.
    Entradas
        demanda_kwt          : vetor com a carga térmica de cada hora (kWt).
        dia_do_ano           : vetor com o dia do ano (usado para zerar o contador de partidas).
        max_partidas         : limite de partidas por chiller por dia.
        funcao_distribuicao  : ``distribuir_*`` da estratégia.
        funcao_preferencia   : ``preferencia_*`` da estratégia.
    Saídas
        (mascaras, cargas, atendida, motivo)
        mascaras : (N,) máscara do conjunto ligado registrado em cada hora.
        cargas   : (N, 3) cargas térmicas (kWt).
        atendida : (N,) bool.
        motivo   : (N,) texto: '' | 'sem_arranjo_viavel' | 'limite_partidas'.
    """
    n_horas = len(demanda_kwt)
    n = modelo.n
    mascaras = np.zeros(n_horas, dtype=int)
    cargas = np.zeros((n_horas, n))
    atendida = np.ones(n_horas, dtype=bool)
    motivo = np.array([""] * n_horas, dtype=object)

    mascara_anterior = 0          # tudo desligado em 01/01 às 0h (hipótese de partida do ano)
    contadores = [0] * n          # partidas já usadas no dia corrente
    dia_corrente = None

    for h in range(n_horas):
        if dia_do_ano[h] != dia_corrente:     # virou o dia: zera as partidas disponíveis
            dia_corrente = dia_do_ano[h]
            contadores = [0] * n
        q = float(demanda_kwt[h])

        # H4 (retenção com reserva de partidas): um chiller LIGADO que já usou partidas demais
        # ("travado") não deve ser desligado pela regra, pois ficaria sem saldo para voltar a
        # ligar quando a carga subir de novo. Com RESERVA_PARTIDAS = 1, é travado o chiller ligado
        # que já gastou (max_partidas - 1) partidas no dia: desligá-lo deixaria no máximo 1 partida,
        # e a experiência (ver README) mostra que isso esgota o saldo em dias de carga oscilante.
        # Os conjuntos que mantêm ligados MAIS chillers travados passam à frente (ordenação ESTÁVEL:
        # em empate vale a preferência original da estratégia). Se manter um chiller ligado for
        # impossível (PLR < 20%), a regra recorre ao conjunto seguinte da lista.
        travados = sum(1 << i for i in range(n)
                       if ((mascara_anterior >> i) & 1)
                       and contadores[i] >= max_partidas - RESERVA_PARTIDAS)
        candidatos = sorted(funcao_preferencia(modelo, q),
                            key=lambda m: -_popcount(m & travados))

        escolhido = None
        existe_arranjo = False
        for mascara in candidatos:
            distribuicao = funcao_distribuicao(modelo, mascara, q)
            if distribuicao is None:
                continue
            existe_arranjo = True
            ligando = mascara & ~mascara_anterior
            if any(((ligando >> i) & 1) and contadores[i] >= max_partidas for i in range(n)):
                continue                      # H4: sem saldo de partidas para este conjunto
            escolhido = (mascara, distribuicao)
            break

        if escolhido is None:
            atendida[h] = False
            motivo[h] = "limite_partidas" if existe_arranjo else "sem_arranjo_viavel"
            mascaras[h] = mascara_anterior    # estado preservado (ver convenção no topo)
            continue

        mascara, distribuicao = escolhido
        for i in range(n):
            if ((mascara & ~mascara_anterior) >> i) & 1:
                contadores[i] += 1
        mascaras[h] = mascara
        cargas[h, :] = distribuicao
        mascara_anterior = mascara

    return mascaras, cargas, atendida, motivo

def estrategia_a_sequencial(modelo, demanda_kwt, dia_do_ano, max_partidas):
    return simular_regra(modelo, demanda_kwt, dia_do_ano, max_partidas,
                         distribuir_sequencial, preferencia_sequencial)

def estrategia_b_igualitaria(modelo, demanda_kwt, dia_do_ano, max_partidas):
    return simular_regra(modelo, demanda_kwt, dia_do_ano, max_partidas,
                         distribuir_igual, preferencia_igual)

def estrategia_c_proporcional(modelo, demanda_kwt, dia_do_ano, max_partidas):
    return simular_regra(modelo, demanda_kwt, dia_do_ano, max_partidas,
                         distribuir_proporcional, preferencia_proporcional)

# MONTAGEM DA TABELA HORÁRIA DE RESULTADOS
def montar_resultado(perfil: pd.DataFrame, modelo: ModeloCAG, mascaras, cargas, atendida, motivo,
                     fator_tarifa: float = 1.0) -> pd.DataFrame:
    """Converte o despacho (máscaras e cargas) na tabela horária completa.
    Cálculos feitos aqui:
        PLR_i = Q_i / C_i;  COP_i = curva(PLR_i) x fator;  P_i = Q_i / COP_i
        Energia_h (kWh) = P_total (kW) x 1 h
        Custo_h (R$)    = Energia_h x Tarifa_h x fator_tarifa     (tarifa HORÁRIA de cada linha)
    Partidas: Partida_Ci = 1 na hora em que o estado passa de 0 para 1; Partidas_Dia_Ci é o
    acumulado do dia.
    """
    n = modelo.n
    n_horas = len(perfil)
    estados = np.array([[(int(m) >> i) & 1 for i in range(n)] for m in mascaras])
    estado_anterior = np.vstack([np.zeros((1, n), dtype=int), estados[:-1]])
    partidas = (estados == 1) & (estado_anterior == 0)

    plr, cop, potencia = modelo.calcular_series(cargas)
    potencia_total = potencia.sum(axis=1)

    saida = perfil[["Data_Hora", "Mes", "Dia_Ano", "Hora", "Dia_Semana", "Posto_Tarifario",
                    "Tarifa_kWh", "Temp_Externa_C", "Producao_ton_h", "Carga_Termica_kWt"]].copy()
    for i in range(n):
        saida[f"Estado_C{i + 1}"] = estados[:, i]
    for i in range(n):
        saida[f"Carga_C{i + 1}_kWt"] = cargas[:, i]
    for i in range(n):
        saida[f"PLR_C{i + 1}"] = plr[:, i]
    for i in range(n):
        saida[f"COP_C{i + 1}"] = cop[:, i]
    for i in range(n):
        saida[f"Pot_C{i + 1}_kWe"] = potencia[:, i]
    saida["Pot_Total_kWe"] = potencia_total
    saida["Energia_kWh"] = potencia_total * 1.0
    saida["Custo_R$"] = saida["Energia_kWh"] * saida["Tarifa_kWh"] * fator_tarifa
    saida["Atendida"] = np.asarray(atendida, dtype=bool)
    saida["Motivo_Nao_Atendimento"] = np.asarray(motivo, dtype=object)
    for i in range(n):
        saida[f"Partida_C{i + 1}"] = partidas[:, i].astype(int)
    for i in range(n):
        saida[f"Partidas_Dia_C{i + 1}"] = (
            pd.Series(partidas[:, i].astype(int)).groupby(perfil["Dia_Ano"].to_numpy()).cumsum().to_numpy()
        )
    return saida

def recalcular_potencia_e_custo(resultado: pd.DataFrame, modelo: ModeloCAG,
                                fator_tarifa: float = 1.0) -> pd.DataFrame:
    """Recalcula potência, energia e custo MANTENDO o despacho (cargas) de um resultado.
    Usado na análise de sensibilidade: (i) tarifa +10% (só o custo muda) e (ii) COP do Chiller 1
    reduzido em 10% quando o despacho é mantido (sem reotimizar).
    """
    n = modelo.n
    cargas = resultado[[f"Carga_C{i + 1}_kWt" for i in range(n)]].to_numpy()
    plr, cop, potencia = modelo.calcular_series(cargas)
    novo = resultado.copy()
    for i in range(n):
        novo[f"PLR_C{i + 1}"] = plr[:, i]
        novo[f"COP_C{i + 1}"] = cop[:, i]
        novo[f"Pot_C{i + 1}_kWe"] = potencia[:, i]
    novo["Pot_Total_kWe"] = potencia.sum(axis=1)
    novo["Energia_kWh"] = novo["Pot_Total_kWe"] * 1.0
    novo["Custo_R$"] = novo["Energia_kWh"] * novo["Tarifa_kWh"] * fator_tarifa
    return novo
