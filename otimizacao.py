"""
otimizacao.py — Estratégia D (otimizada).

O problema de cada hora é MISTO: discreto (quais chillers ficam ligados) + contínuo (como a
carga é dividida entre os ligados). A solução tem TRÊS camadas:

CAMADA 1 — Enumeração (decisão DISCRETA)
    Com 3 chillers existem 2^3 - 1 = 7 conjuntos ligados não vazios (máscaras de bits):
        001={1}  010={2}  011={1,2}  100={3}  101={1,3}  110={2,3}  111={1,2,3}
    Para cada hora e cada conjunto, resolve-se a distribuição ótima de carga (camada 2).

CAMADA 2 — Nelder-Mead adaptativo (decisão CONTÍNUA)  [Anexo I do professor, Gao & Han 2012]
    Para um conjunto com k chillers ligados, as variáveis são os PLR dos k-1 primeiros; o PLR do
    último é obtido pela restrição de balanço térmico  Q1 + Q2 + ... = Q_demanda. Assim a
    igualdade é satisfeita EXATAMENTE (não precisa de penalidade) e o espaço de busca tem
    dimensão n = k-1. As restrições de caixa 0,20 <= PLR <= 1,00 são tratadas por RECORTE (clip)
    nas variáveis livres e por PENALIDADE no chiller dependente. Como o ótimo costuma ficar na
    fronteira, o algoritmo roda k vezes alternando qual chiller é o dependente.
    k = 1 não tem grau de liberdade: a carga é toda do único chiller.

CAMADA 3 — Programação dinâmica DIÁRIA (restrição de PARTIDAS)
    O limite de 2 partidas/dia/chiller acopla as horas do dia: ligar um chiller agora consome
    uma "partida" que não estará disponível mais tarde. Por isso o dia (24 h) é otimizado como
    um todo por programação dinâmica, com estado = (conjunto ligado, partidas já usadas por cada
    chiller). Minimiza-se a ENERGIA do dia, isto é, a soma das potências horárias, que é a
    função objetivo do enunciado (potência elétrica total) estendida às 24 horas acopladas.

LIMITAÇÃO DOCUMENTADA: o dia é otimizado dado o estado em que o dia anterior terminou
(otimização "dia a dia", sem olhar o dia seguinte). Isso é uma decisão gulosa entre dias, que
pode custar uma pequena parcela de energia frente a um ótimo global do ano inteiro.
"""

from __future__ import annotations
import itertools
import math
import numpy as np
from modelo import ModeloCAG
TOLERANCIA_VIABILIDADE = 1e-9
INFINITO = float("inf")

# NELDER-MEAD COM PARÂMETROS ADAPTATIVOS (Anexo I)
def parametros_adaptativos(n: int):
    """Parâmetros de Gao & Han (2012) para um problema de dimensão ``n`` (equação (1) do Anexo I).
        alfa  = 1            (reflexão)
        beta  = 1 + 2/n      (expansão)
        gama  = 3/4 - 1/(2n) (contração)
        delta = 1 - 1/n      (encolhimento)
    Dependência da dimensão: em dimensões altas o NM clássico (1, 2, 0.5, 0.5) tende a
    degenerar o simplex; os valores adaptativos reduzem esse efeito.
    CASO ESPECIAL DOCUMENTADO: para n = 1, a fórmula dá delta = 0, e o passo de encolhimento
    faria todos os vértices colapsarem no melhor (o simplex perderia o tamanho e o algoritmo
    pararia sem convergir de fato). Quando n = 1 usamos delta = 0,5 (valor do NM clássico).
    Os demais parâmetros seguem exatamente o Anexo I.
    """
    alfa = 1.0
    beta = 1.0 + 2.0 / n
    gama = 0.75 - 1.0 / (2.0 * n)
    delta = 1.0 - 1.0 / n
    if n == 1:
        delta = 0.5
    return alfa, beta, gama, delta

def nelder_mead_adaptativo(funcao, x0, passo_inicial=0.05, tolerancia=1e-10, k_max=2000):
    """Nelder-Mead com parâmetros adaptativos — implementação fiel ao Algoritmo 1 do Anexo I.
    Entradas
        funcao          : f: R^n -> R, função a MINIMIZAR.
        x0              : ponto inicial (lista de n floats).
        passo_inicial   : tamanho do passo usado para montar o simplex inicial
                          (x0 e x0 + passo*e_i, i = 1..n; linha 3 do algoritmo).
        tolerancia      : critério de parada (diâmetro do simplex OU dispersão de f).
        k_max           : número máximo de iterações.
    Saídas
        (x_otimo, f_otimo, iteracoes, avaliacoes_de_f)
    Correspondência com as linhas do Anexo I (indicadas nos comentários):
        2     parâmetros adaptativos            6     ordenação dos vértices
        7     centroide dos n melhores          8     reflexão
        9-10  aceitar reflexão                  11-17 expansão
        18-23 contração externa/interna         24-26 aceitar contração
        27-31 encolhimento (shrink)             34    critério de parada
    """
    n = len(x0)
    alfa, beta, gama, delta = parametros_adaptativos(n)  # linha 2
    avaliacoes = 0

    def f(x):
        nonlocal avaliacoes
        avaliacoes += 1
        return funcao(x)

    # linha 3: simplex inicial com n+1 vértices
    simplex = [list(x0)]
    for i in range(n):
        vertice = list(x0)
        vertice[i] += passo_inicial
        simplex.append(vertice)
    valores = [f(v) for v in simplex]

    iteracoes = 0
    while iteracoes < k_max:  # linha 5
        # linha 6: ordena do melhor (menor f) ao pior
        ordem = sorted(range(n + 1), key=lambda i: valores[i])
        simplex = [simplex[i] for i in ordem]
        valores = [valores[i] for i in ordem]

        # linha 7: centroide dos n melhores vértices (exclui o pior, o último)
        centroide = [sum(simplex[j][d] for j in range(n)) / n for d in range(n)]
        pior = simplex[n]

        # linha 8: reflexão
        x_r = [centroide[d] + alfa * (centroide[d] - pior[d]) for d in range(n)]
        f_r = f(x_r)

        # f_n (n-ésimo melhor) é o 2º PIOR valor do simplex; em Python (índice 0) é valores[n-1].
        if valores[0] <= f_r < valores[n - 1]:
            # linhas 9-10: reflexão aceita (f1 <= fr < f_n)
            simplex[n], valores[n] = x_r, f_r
        elif f_r < valores[0]:
            # linhas 11-17: expansão
            x_e = [centroide[d] + beta * (x_r[d] - centroide[d]) for d in range(n)]
            f_e = f(x_e)
            if f_e < f_r:
                simplex[n], valores[n] = x_e, f_e
            else:
                simplex[n], valores[n] = x_r, f_r
        else:
            # linhas 18-23: contração externa (fr < f_{n+1}) ou interna
            if f_r < valores[n]:
                x_c = [centroide[d] + gama * (x_r[d] - centroide[d]) for d in range(n)]
            else:
                x_c = [centroide[d] - gama * (centroide[d] - pior[d]) for d in range(n)]
            f_c = f(x_c)
            if f_c < valores[n]:
                # linhas 25-26: contração aceita
                simplex[n], valores[n] = x_c, f_c
            else:
                # linhas 27-31: encolhimento em direção ao melhor vértice
                melhor = simplex[0]
                for i in range(1, n + 1):
                    simplex[i] = [melhor[d] + delta * (simplex[i][d] - melhor[d]) for d in range(n)]
                    valores[i] = f(simplex[i])

        iteracoes += 1  # linha 33

        # linha 34: parada por diâmetro do simplex ou por dispersão dos valores de f
        f_melhor = min(valores)
        dispersao_f = max(abs(v - f_melhor) for v in valores)
        melhor_v = simplex[valores.index(f_melhor)]
        diametro = max(
            max(abs(simplex[i][d] - melhor_v[d]) for d in range(n)) for i in range(n + 1)
        )
        if diametro <= tolerancia or dispersao_f <= tolerancia:
            break

    indice_melhor = valores.index(min(valores))  # linha 38
    return simplex[indice_melhor], valores[indice_melhor], iteracoes, avaliacoes

# DISTRIBUIÇÃO ÓTIMA DE CARGA PARA UM CONJUNTO DE CHILLERS LIGADOS
def indices_da_mascara(mascara: int, n: int = 3):
    """Converte a máscara de bits (ex.: 0b101) na lista de chillers ligados (ex.: [0, 2])."""
    return [i for i in range(n) if (mascara >> i) & 1]


def conjunto_e_viavel(modelo: ModeloCAG, indices, carga_demandada: float) -> bool:
    """Um conjunto só pode atender Q se  soma(PLR_min * C_i) <= Q <= soma(C_i)."""
    minimo = sum(modelo.plr_min * modelo.cap[i] for i in indices)
    maximo = sum(modelo.plr_max * modelo.cap[i] for i in indices)
    return minimo - TOLERANCIA_VIABILIDADE <= carga_demandada <= maximo + TOLERANCIA_VIABILIDADE


def _nelder_mead_com_ordem(modelo: ModeloCAG, ordem, carga_demandada: float, x_inicial=None):
    """Uma execução do Nelder-Mead para um conjunto de chillers listados em ``ordem``.
    As variáveis livres são os PLR dos k-1 PRIMEIROS chillers de ``ordem``; o último é o
    chiller "dependente", cujo PLR sai do balanço térmico. Tratamento das restrições:
      * PLR dos chillers LIVRES: recortados (clip) em [0,20; 1,00] dentro da função objetivo.
        Isso é exato e permite ao simplex "deslizar" sobre a fronteira.
      * PLR do chiller DEPENDENTE: penalidade proporcional à violação (1e5 + 1e6 x violação).
    Retorna (potencia, cargas) ou (inf, None).
    """
    k = len(ordem)
    capacidades = [modelo.cap[i] for i in ordem]
    plr_min, plr_max = modelo.plr_min, modelo.plr_max

    def plrs_completos(x):
        """x = PLR (já recortados) dos k-1 primeiros; o último sai do balanço Q1+...+Qk = Q."""
        carga_parcial = sum(x[j] * capacidades[j] for j in range(k - 1))
        return list(x) + [(carga_demandada - carga_parcial) / capacidades[k - 1]]

    def recortar(x):
        return [min(max(v, plr_min), plr_max) for v in x]

    def objetivo(x):
        xr = recortar(x)
        plrs = plrs_completos(xr)
        ultimo = plrs[-1]
        if ultimo < plr_min or ultimo > plr_max:
            violacao = (plr_min - ultimo) if ultimo < plr_min else (ultimo - plr_max)
            return 1.0e5 + 1.0e6 * violacao
        potencia = sum(modelo.potencia(ordem[j], plrs[j] * capacidades[j]) for j in range(k))
        # Termo minúsculo que desempata pontos fora da caixa (evita platôs perfeitamente planos).
        return potencia + 1e-9 * sum(abs(a - b) for a, b in zip(x, xr))

    if x_inicial is None:   # padrão: PLR comum, que é um ponto viável quando o conjunto é viável
        x_inicial = [carga_demandada / sum(capacidades)] * (k - 1)
    x_otimo, _, _, _ = nelder_mead_adaptativo(objetivo, list(x_inicial))

    plrs = plrs_completos(recortar(x_otimo))
    cargas_ligadas = [plrs[j] * capacidades[j] for j in range(k - 1)]
    cargas_ligadas.append(carga_demandada - sum(cargas_ligadas))   # fecha o balanço exatamente
    plr_ultimo = cargas_ligadas[-1] / capacidades[-1]
    if plr_ultimo < plr_min - 1e-7 or plr_ultimo > plr_max + 1e-7:
        return INFINITO, None
    cargas = [0.0] * modelo.n
    for j, i in enumerate(ordem):
        cargas[i] = cargas_ligadas[j]
    return modelo.potencia_total(cargas), cargas


def _melhor_vertice(modelo: ModeloCAG, indices, carga_demandada: float):
    """Avalia os VÉRTICES da região viável e devolve o melhor: (potencia, cargas, ordem).
    Um vértice tem k-1 chillers em um limite (20% ou 100%) e o chiller restante ("dependente")
    fecha o balanço térmico. Há no máximo k x 2^(k-1) = 12 candidatos para k = 3.
    Retorna (inf, None, None) se nenhum vértice for viável.
    """
    k = len(indices)
    melhor = (INFINITO, None, None)
    for posicao_dependente in range(k):
        dependente = indices[posicao_dependente]
        outros = [i for i in indices if i != dependente]
        for limites in itertools.product((modelo.plr_min, modelo.plr_max), repeat=k - 1):
            cargas = [0.0] * modelo.n
            for i, plr in zip(outros, limites):
                cargas[i] = plr * modelo.cap[i]
            cargas[dependente] = carga_demandada - sum(cargas)
            plr_dep = cargas[dependente] / modelo.cap[dependente]
            if plr_dep < modelo.plr_min - 1e-9 or plr_dep > modelo.plr_max + 1e-9:
                continue
            potencia = modelo.potencia_total(cargas)
            if potencia < melhor[0]:
                melhor = (potencia, cargas, outros + [dependente])
    return melhor


def otimizar_distribuicao(modelo: ModeloCAG, indices, carga_demandada: float):
    """Distribui ``carga_demandada`` entre os chillers ``indices`` minimizando P_total.
    Retorna (potencia_total_kwe, cargas) onde ``cargas`` é uma lista de 3 valores em kWt
    (zero para os desligados). Se o conjunto for inviável, retorna (inf, None).
    Fluxo:
      1) conjunto inviável -> (inf, None).
      2) k = 1             -> carga integral no único chiller (sem grau de liberdade).
      3) k >= 2            -> Nelder-Mead nas k-1 variáveis livres, com MÚLTIPLAS PARTIDAS:
           (a) k execuções partindo do PLR comum, alternando (rotação da lista) QUAL chiller é o
               "dependente". O ótimo costuma ficar na fronteira (chiller em 20% ou 100%) e, em
               alguma rotação, esses chillers aparecem como variáveis livres recortadas
               (tratamento exato) enquanto o dependente é interior;
           (b) uma execução partindo do melhor VÉRTICE da região viável.
         Por que várias partidas? A função P_i(Q) = Q / COP(Q/C_i) NÃO é convexa em toda a faixa
         (a baixa carga o COP cai rápido), então o problema pode ter mínimos locais, p. ex. um
         ponto interior e um canto da região viável com potências ligeiramente diferentes. Uma
         única partida do Nelder-Mead poderia ficar presa no mínimo local. O resultado final é o
         melhor entre todas as execuções (e é validado nos testes contra uma busca em grade e
         contra o SLSQP do SciPy).
    """
    if not conjunto_e_viavel(modelo, indices, carga_demandada):
        return INFINITO, None

    k = len(indices)
    if k == 1:
        i = indices[0]
        cargas = [0.0] * modelo.n
        cargas[i] = carga_demandada
        return modelo.potencia(i, carga_demandada), cargas

    melhor_potencia, melhores_cargas = INFINITO, None

    def considerar(potencia, cargas):
        nonlocal melhor_potencia, melhores_cargas
        if cargas is not None and potencia < melhor_potencia:
            melhor_potencia, melhores_cargas = potencia, cargas

    # partidas pelo PLR comum, alternando o chiller dependente
    for rotacao in range(k):
        ordem = list(indices[rotacao:]) + list(indices[:rotacao])
        considerar(*_nelder_mead_com_ordem(modelo, ordem, carga_demandada))

    # partida pelo melhor vértice da região viável
    potencia_v, cargas_v, ordem_v = _melhor_vertice(modelo, indices, carga_demandada)
    if cargas_v is not None:
        considerar(potencia_v, cargas_v)   # o próprio vértice já é uma solução viável
        x_vertice = [cargas_v[i] / modelo.cap[i] for i in ordem_v[:-1]]
        considerar(*_nelder_mead_com_ordem(modelo, ordem_v, carga_demandada, x_inicial=x_vertice))
    return melhor_potencia, melhores_cargas

def tabela_potencias_otimas(modelo: ModeloCAG, demanda_kwt):
    """Resolve a distribuição ótima para TODOS os conjuntos em TODAS as horas.
    Saída:
        potencia[h, m]   -- potência ótima (kWe) do conjunto de máscara m na hora h (inf = inviável)
        cargas[h, m, :]  -- cargas térmicas correspondentes (kWt)
    O índice m vai de 0 a 7; m = 0 (tudo desligado) é sempre inviável, pois a demanda é positiva.
    """
    n_horas = len(demanda_kwt)
    potencia = np.full((n_horas, 8), INFINITO)
    cargas = np.zeros((n_horas, 8, modelo.n))
    for h, q in enumerate(demanda_kwt):
        for mascara in range(1, 8):
            indices = indices_da_mascara(mascara, modelo.n)
            p, c = otimizar_distribuicao(modelo, indices, float(q))
            if c is not None:
                potencia[h, mascara] = p
                cargas[h, mascara, :] = c
    return potencia, cargas

# PROGRAMAÇÃO DINÂMICA DIÁRIA COM LIMITE DE PARTIDAS
def _podar_dominados(estados: dict) -> dict:
    """Remove estados dominados.
    Um estado (conjunto, contadores, custo) é DOMINADO por outro de mesmo conjunto se este tem
    custo <= e contadores de partidas <= (elemento a elemento): o dominante tem mais saldo de
    partidas e custo menor, então o dominado nunca leva a um resultado melhor. A poda mantém o
    resultado EXATO e reduz muito o número de estados.
    """
    por_mascara = {}
    for (mascara, contadores), (custo, anterior) in estados.items():
        por_mascara.setdefault(mascara, []).append((custo, contadores, anterior))
    podado = {}
    for mascara, lista in por_mascara.items():
        lista.sort(key=lambda t: (t[0], sum(t[1])))
        mantidos = []
        for custo, contadores, anterior in lista:
            dominado = any(
                all(m[1][i] <= contadores[i] for i in range(len(contadores))) for m in mantidos
            )
            if not dominado:
                mantidos.append((custo, contadores, anterior))
                podado[(mascara, contadores)] = (custo, anterior)
    return podado

def despacho_otimizado_por_dia(potencia, dia_do_ano, max_partidas, n_chillers=3):
    """Escolhe, para cada hora, o conjunto ligado que minimiza a energia do dia.
    Entradas
        potencia   : matriz (N, 8) com a potência ótima de cada conjunto (inf = inviável).
        dia_do_ano : vetor (N,) com o dia do ano de cada hora (1..365), em ordem cronológica.
        max_partidas : limite de partidas por chiller por dia (2).
    Saídas
        mascaras   : vetor (N,) com a máscara escolhida em cada hora.
        dias_sem_solucao : lista de dias em que a PD não achou caminho viável.
    Regras de contagem de partidas (iguais às do enunciado):
      * Partida = transição desligado -> ligado entre horas consecutivas.
      * Permanecer ligado NÃO é nova partida.
      * O contador zera à 0h de cada dia; um chiller ligado desde o dia anterior não conta partida.
      * Estado inicial do ano: tudo desligado (01/01 às 0h); ligar nessa hora conta como partida.
    """
    n_horas = potencia.shape[0]
    mascaras = np.zeros(n_horas, dtype=int)
    mascara_anterior = 0  # estado da planta ao final do dia anterior
    dias_sem_solucao = []

    inicio = 0
    while inicio < n_horas:
        fim = inicio
        while fim < n_horas and dia_do_ano[fim] == dia_do_ano[inicio]:
            fim += 1
        horas_do_dia = range(inicio, fim)

        # avanço (forward) da PD
        atual = {(mascara_anterior, (0,) * n_chillers): (0.0, None)}
        camadas = []
        viavel = True
        for h in horas_do_dia:
            novo = {}
            for (m_ant, cont), (custo, _) in atual.items():
                for m in range(1, 2 ** n_chillers):
                    p = potencia[h, m]
                    if p == INFINITO:
                        continue
                    ligando = m & ~m_ant  # bits que passam de 0 para 1 = partidas
                    novos_cont = list(cont)
                    excedeu = False
                    for i in range(n_chillers):
                        if (ligando >> i) & 1:
                            novos_cont[i] += 1
                            if novos_cont[i] > max_partidas:
                                excedeu = True
                                break
                    if excedeu:
                        continue
                    chave = (m, tuple(novos_cont))
                    custo_novo = custo + p
                    if chave not in novo or custo_novo < novo[chave][0]:
                        novo[chave] = (custo_novo, (m_ant, cont))
            if not novo:
                viavel = False
                break
            atual = _podar_dominados(novo)
            camadas.append(atual)

        if viavel:
            # retrocesso (backtracking)
            chave_final = min(atual, key=lambda k: atual[k][0])
            sequencia = []
            chave = chave_final
            for camada in reversed(camadas):
                sequencia.append(chave[0])
                chave = camada[chave][1]
            sequencia.reverse()
            mascaras[inicio:fim] = sequencia
        else:
            # Fallback (não esperado): escolhe o conjunto de menor potência em cada hora,
            # IGNORANDO o limite de partidas, e registra o dia para que os testes denunciem.
            dias_sem_solucao.append(int(dia_do_ano[inicio]))
            for h in horas_do_dia:
                mascaras[h] = int(np.argmin(potencia[h]))
        mascara_anterior = int(mascaras[fim - 1])
        inicio = fim
    return mascaras, dias_sem_solucao

def estrategia_d_otimizada(modelo: ModeloCAG, demanda_kwt, dia_do_ano, max_partidas):
    """Executa a Estratégia D completa.
    Retorna (mascaras, cargas, atendida, motivo, dias_sem_solucao), no mesmo formato que as
    demais estratégias (ver estrategias.py).
    """
    potencia, cargas_por_conjunto = tabela_potencias_otimas(modelo, demanda_kwt)
    mascaras, dias_sem_solucao = despacho_otimizado_por_dia(potencia, np.asarray(dia_do_ano), max_partidas)
    n_horas = len(demanda_kwt)
    cargas = np.zeros((n_horas, modelo.n))
    atendida = np.ones(n_horas, dtype=bool)
    motivo = np.array([""] * n_horas, dtype=object)
    for h in range(n_horas):
        m = mascaras[h]
        if potencia[h, m] == INFINITO:
            atendida[h] = False
            motivo[h] = "sem_arranjo_viavel"
            continue
        cargas[h, :] = cargas_por_conjunto[h, m, :]
    return mascaras, cargas, atendida, motivo, dias_sem_solucao
