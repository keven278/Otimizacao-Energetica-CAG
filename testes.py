"""
testes.py — Validação e testes automáticos do simulador.

Duas formas de uso
------------------
1. Pelo ``main.py``: ao final da simulação, ``executar_validacoes`` roda todas as verificações
   sobre os resultados já calculados e devolve uma tabela (OK / FALHA / INFORMATIVO).
2. Isoladamente:  ``python testes.py``  (ou ``python -m unittest testes -v``). Nesse caso o
   arquivo refaz a simulação completa (leva cerca de 20 s) e roda as mesmas verificações como
   testes ``unittest``.

O que é verificado (exigências da seção 13 do enunciado)
--------------------------------------------------------
  * Cálculos de COP e potência contra exemplos feitos à mão.
  * Soma das cargas dos chillers = demanda, em todas as horas atendidas.
  * Nenhum chiller ligado abaixo de 20% ou acima de 100% de PLR.
  * Chillers desligados com carga e potência zero.
  * Nenhum chiller com mais de 2 partidas em um dia (contagem refeita de forma independente).
  * Custo = potência x tarifa horária correta (tarifa recalculada pelo calendário).
  * Ausência de valores negativos ou COP inválido.
  * Estratégia B: divisão igual entre ligados; 821 h sem solução conferidas por um cálculo
    independente. Estratégia C: mesmo PLR entre ligados.
  * Estratégia D: o Nelder-Mead não é pior que uma busca em grade nem que o SLSQP do SciPy.
  * Comparação entre as estratégias (sem "declarar" a D melhor: o resultado é só relatado).
"""
from __future__ import annotations
import itertools
import os
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from dados import carregar_parametros, carregar_perfil
from modelo import ModeloCAG
from otimizacao import otimizar_distribuicao, indices_da_mascara
from analise import ORDEM, NOMES_ESTRATEGIAS, energia_mwh, mascara_horas_comuns

CAMINHO_PADRAO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dados_CAG_8760h_Completo.xlsx")

def _registrar(lista, teste, passou, detalhe="", informativo=False):
    if informativo:
        resultado = "INFORMATIVO"
    else:
        resultado = "OK" if passou else "FALHA"
    lista.append({"Teste": teste, "Resultado": resultado, "Detalhe": detalhe})

def _partidas_por_dia_independente(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Recontagem INDEPENDENTE de partidas a partir apenas da coluna Estado_Ci."""
    saida = {}
    for i in range(1, n + 1):
        estado = df[f"Estado_C{i}"].to_numpy()
        anterior = np.concatenate([[0], estado[:-1]])
        partida = ((estado == 1) & (anterior == 0)).astype(int)
        saida[f"C{i}"] = pd.Series(partida).groupby(df["Dia_Ano"].to_numpy()).sum()
    return pd.DataFrame(saida)

def executar_validacoes(parametros, perfil, modelo: ModeloCAG, resultados: dict,
                        caminho_excel: str = CAMINHO_PADRAO) -> pd.DataFrame:
    """Roda todas as verificações e devolve um DataFrame (Teste, Resultado, Detalhe)."""
    r = []
    n = modelo.n
    cap = np.array(parametros.capacidade_kwt)

    # Exemplos manuais
    # Chiller 1 a PLR 0,5: COP = -3,2*0,25 + 4,8*0,5 + 3,6 = -0,8 + 2,4 + 3,6 = 5,2
    cop_manual = -3.2 * 0.25 + 4.8 * 0.5 + 3.6
    _registrar(r, "COP do Chiller 1 em PLR=0,5 (à mão: 5,2)", abs(modelo.cop(0, 0.5) - cop_manual) < 1e-12,
               f"calculado = {modelo.cop(0, 0.5):.6f}")
    # Potência: Q = 0,5 x 1055,055 = 527,5275 kWt; P = 527,5275 / 5,2 = 101,4476 kWe
    p_manual = 0.5 * 300 * 3.51685 / 5.2
    _registrar(r, "Potência do Chiller 1 em PLR=0,5 (à mão: 101,4476 kWe)",
               abs(modelo.potencia(0, 0.5 * cap[0]) - p_manual) < 1e-9,
               f"calculado = {modelo.potencia(0, 0.5 * cap[0]):.6f} kWe")
    # Chiller 3 a PLR 0,8: COP = -4,2*0,64 + 6,7*0,8 + 3,8 = 6,472
    _registrar(r, "COP do Chiller 3 em PLR=0,8 (à mão: 6,472)", abs(modelo.cop(2, 0.8) - 6.472) < 1e-12,
               f"calculado = {modelo.cop(2, 0.8):.6f}")
    _registrar(r, "Capacidades em kWt = TR x 3,51685",
               np.allclose(cap, np.array([300, 500, 700]) * 3.51685), f"{np.round(cap, 3).tolist()} kWt")

    # Conferência com a tabela de desempenho da planilha (se houver valores salvos)
    try:
        import openpyxl
        aba = openpyxl.load_workbook(caminho_excel, data_only=True)["Curvas_COP"]
        comparados, maior_erro = 0, 0.0
        for linha in range(20, 37):
            plr = aba.cell(row=linha, column=1).value
            for i in range(n):
                cop_planilha = aba.cell(row=linha, column=3 + 3 * i).value
                if cop_planilha is not None:
                    maior_erro = max(maior_erro, abs(modelo.cop(i, plr) - float(cop_planilha)))
                    comparados += 1
        if comparados:
            _registrar(r, "COP do modelo = COP da tabela de desempenho da planilha",
                       maior_erro < 1e-9, f"{comparados} valores comparados; maior erro = {maior_erro:.2e}")
        else:
            _registrar(r, "COP do modelo x tabela da planilha", True,
                       "planilha sem valores calculados salvos (apenas fórmulas); comparação não aplicável",
                       informativo=True)
    except Exception as erro:  # a conferência é opcional; não deve derrubar os demais testes
        _registrar(r, "COP do modelo x tabela da planilha", True, f"não executado ({erro})", informativo=True)

    # Propriedades gerais de cada estratégia
    tarifa_esperada = np.where(perfil["Posto_Tarifario"] == "Ponta",
                               parametros.tarifa_ponta, parametros.tarifa_fora_ponta)
    for chave in ORDEM:
        df = resultados[chave]
        rotulo = NOMES_ESTRATEGIAS[chave]
        ok = df[df["Atendida"]]

        cargas = ok[[f"Carga_C{i + 1}_kWt" for i in range(n)]].to_numpy()
        erro_balanco = np.abs(cargas.sum(axis=1) - ok["Carga_Termica_kWt"].to_numpy()).max()
        _registrar(r, f"[{rotulo}] soma das cargas dos chillers = demanda", erro_balanco < 1e-6,
                   f"maior erro = {erro_balanco:.2e} kWt em {len(ok)} h atendidas")

        plr = ok[[f"PLR_C{i + 1}" for i in range(n)]].to_numpy()
        ligados = cargas > 0
        plr_ligados = plr[ligados]
        _registrar(r, f"[{rotulo}] PLR dos ligados entre 20% e 100%",
                   bool(plr_ligados.min() >= parametros.plr_minimo - 1e-7 and plr_ligados.max() <= 1.0 + 1e-7),
                   f"PLR mín = {plr_ligados.min():.6f}; máx = {plr_ligados.max():.6f}")

        estados = ok[[f"Estado_C{i + 1}" for i in range(n)]].to_numpy()
        coerente = bool(np.all((estados == 1) == ligados))
        pot = ok[[f"Pot_C{i + 1}_kWe" for i in range(n)]].to_numpy()
        _registrar(r, f"[{rotulo}] desligado => carga = 0 e potência = 0; ligado => carga > 0",
                   coerente and bool(np.all(pot[~ligados] == 0.0)), "")

        partidas = _partidas_por_dia_independente(df, n)
        _registrar(r, f"[{rotulo}] no máximo {parametros.max_partidas_dia} partidas/dia por chiller (recontagem independente)",
                   bool(partidas.max().max() <= parametros.max_partidas_dia),
                   f"máximo por dia: {partidas.max().to_dict()}")
        total_independente = int(partidas.sum().sum())
        total_coluna = int(sum(df[f"Partida_C{i + 1}"].sum() for i in range(n)))
        _registrar(r, f"[{rotulo}] coluna Partida_Ci coincide com a recontagem independente",
                   total_independente == total_coluna, f"{total_coluna} partidas no ano")

        _registrar(r, f"[{rotulo}] tarifa horária correta (recalculada pelo calendário)",
                   bool(np.allclose(df["Tarifa_kWh"].to_numpy(), tarifa_esperada)), "")
        custo_recalculado = (df["Pot_Total_kWe"] * 1.0 * tarifa_esperada).sum()
        _registrar(r, f"[{rotulo}] custo anual = soma(potência x tarifa horária x 1 h)",
                   abs(custo_recalculado - df["Custo_R$"].sum()) < 1e-6,
                   f"R$ {df['Custo_R$'].sum():,.2f}")

        cop_ligados = ok[[f"COP_C{i + 1}" for i in range(n)]].to_numpy()[ligados]
        _registrar(r, f"[{rotulo}] sem valores negativos, NaN ou COP inválido",
                   bool((pot >= 0).all() and np.isfinite(pot).all() and (cop_ligados > 0).all()
                        and (df["Energia_kWh"] >= 0).all()),
                   f"COP mín = {cop_ligados.min():.3f}")

    # Verificações específicas -
    # B: divisão igual e contagem independente das horas sem solução.
    b = resultados["B"]
    b_ok = b[b["Atendida"]]
    cargas_b = b_ok[[f"Carga_C{i + 1}_kWt" for i in range(n)]].to_numpy()
    dispersao = max((linha[linha > 0].max() - linha[linha > 0].min()) for linha in cargas_b)
    _registrar(r, "[B] cargas IGUAIS (em kWt) entre os chillers ligados", dispersao < 1e-6,
               f"maior diferença = {dispersao:.2e} kWt")

    def existe_divisao_igual(q):
        for k in (1, 2, 3):
            for combinacao in itertools.combinations(range(n), k):
                parte = q / k
                if all(parametros.plr_minimo * cap[i] <= parte <= cap[i] for i in combinacao):
                    return True
        return False
    q = perfil["Carga_Termica_kWt"].to_numpy()
    sem_solucao = int(sum(not existe_divisao_igual(v) for v in q))
    _registrar(r, "[B] horas sem divisão igual viável = horas não atendidas por 'sem_arranjo_viavel'",
               sem_solucao == int((b["Motivo_Nao_Atendimento"] == "sem_arranjo_viavel").sum()),
               f"cálculo independente = {sem_solucao} h; carga mínima nessas horas = "
               f"{b.loc[b['Motivo_Nao_Atendimento'] == 'sem_arranjo_viavel', 'Carga_Termica_kWt'].min():.2f} kWt")
    _registrar(r, "[B] horas não atendidas por limite de partidas", True,
               f"{int((b['Motivo_Nao_Atendimento'] == 'limite_partidas').sum())} h", informativo=True)

    # C: mesmo PLR entre os ligados.
    c_ok = resultados["C"][resultados["C"]["Atendida"]]
    plr_c = c_ok[[f"PLR_C{i + 1}" for i in range(n)]].to_numpy()
    dispersao_c = np.nanmax(np.nanmax(plr_c, axis=1) - np.nanmin(plr_c, axis=1))
    _registrar(r, "[C] mesmo PLR entre os chillers ligados", dispersao_c < 1e-9, f"maior diferença = {dispersao_c:.2e}")

    # A, C, D devem atender todas as horas; B tem a limitação conhecida.
    for chave in ("A", "C", "D"):
        _registrar(r, f"[{NOMES_ESTRATEGIAS[chave]}] atende 100% das 8.760 h",
                   bool(resultados[chave]["Atendida"].all()),
                   f"{int((~resultados[chave]['Atendida']).sum())} h não atendidas")

    # Otimizador: Nelder-Mead x grade x SLSQP
    gerador = np.random.default_rng(2026)
    horas_amostra = gerador.choice(len(q), size=12, replace=False)
    pior_vs_grade, pior_vs_slsqp = -np.inf, -np.inf
    for h in horas_amostra:
        demanda = float(q[h])
        for mascara in (0b011, 0b101, 0b110, 0b111):
            indices = indices_da_mascara(mascara, n)
            p_nm, cargas_nm = otimizar_distribuicao(modelo, indices, demanda)
            if cargas_nm is None:
                continue
            # (a) grade: varre PLR dos k-1 primeiros em passo de 0,01 e fecha o último pelo balanço
            melhor_grade = np.inf
            grade = np.arange(parametros.plr_minimo, 1.0 + 1e-9, 0.01)
            for combinacao in itertools.product(grade, repeat=len(indices) - 1):
                carga_parcial = sum(x * cap[indices[j]] for j, x in enumerate(combinacao))
                plr_ultimo = (demanda - carga_parcial) / cap[indices[-1]]
                if not (parametros.plr_minimo - 1e-12 <= plr_ultimo <= 1.0 + 1e-12):
                    continue
                cargas_teste = [0.0] * n
                for j, x in enumerate(combinacao):
                    cargas_teste[indices[j]] = x * cap[indices[j]]
                cargas_teste[indices[-1]] = plr_ultimo * cap[indices[-1]]
                melhor_grade = min(melhor_grade, modelo.potencia_total(cargas_teste))
            if np.isfinite(melhor_grade):
                pior_vs_grade = max(pior_vs_grade, p_nm - melhor_grade)
            # (b) SLSQP do SciPy com restrição de igualdade e limites
            x0 = np.array([demanda / sum(cap[i] for i in indices)] * len(indices))
            restricao = {"type": "eq", "fun": lambda x, ind=indices, d=demanda: sum(x[j] * cap[ind[j]] for j in range(len(ind))) - d}
            resposta = minimize(lambda x, ind=indices: sum(modelo.potencia(ind[j], x[j] * cap[ind[j]]) for j in range(len(ind))),
                                x0, method="SLSQP", bounds=[(parametros.plr_minimo, 1.0)] * len(indices),
                                constraints=[restricao], options={"ftol": 1e-12, "maxiter": 500})
            if resposta.success:
                pior_vs_slsqp = max(pior_vs_slsqp, p_nm - resposta.fun)
    _registrar(r, "[D] Nelder-Mead não é pior que a busca em grade (passo 1% de PLR)",
               pior_vs_grade <= 1e-6, f"maior (P_NM - P_grade) = {pior_vs_grade:.2e} kWe em 12 horas x 4 conjuntos")
    _registrar(r, "[D] Nelder-Mead não é pior que o SLSQP do SciPy (tolerância 0,01 kWe)",
               pior_vs_slsqp <= 1e-2, f"maior (P_NM - P_SLSQP) = {pior_vs_slsqp:.2e} kWe "
               "(valor negativo = NM achou potência menor que o SLSQP)")

    # Comparação entre estratégias (RELATADA, não assumida)
    comuns = mascara_horas_comuns(resultados).to_numpy()
    consumos = {c: energia_mwh(resultados[c], comuns) for c in ORDEM}
    menor = min(consumos, key=consumos.get)
    _registrar(r, "Estratégia de menor consumo nas horas comuns (resultado, não pressuposto)",
               True, f"{NOMES_ESTRATEGIAS[menor]} com {consumos[menor]:,.1f} MWh; todas: "
               + "; ".join(f"{c}={v:,.1f}" for c, v in consumos.items()), informativo=True)
    _registrar(r, "D consome menos que A, B e C nas horas comuns (resultado da simulação)", True,
               "VERIFICADO pelos resultados" if menor == "D" else "NÃO verificado: ver tabela de comparação",
               informativo=True)
    return pd.DataFrame(r)

# Execução isolada: transforma cada verificação em um teste unittest.
class TestesSimulador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from estrategias import (estrategia_a_sequencial, estrategia_b_igualitaria,
                                 estrategia_c_proporcional, montar_resultado)
        from otimizacao import estrategia_d_otimizada
        cls.parametros = carregar_parametros(CAMINHO_PADRAO)
        cls.perfil = carregar_perfil(CAMINHO_PADRAO)
        cls.modelo = ModeloCAG(cls.parametros)
        demanda = cls.perfil["Carga_Termica_kWt"].to_numpy()
        dias = cls.perfil["Dia_Ano"].to_numpy()
        limite = cls.parametros.max_partidas_dia
        cls.resultados = {}
        for chave, funcao in (("A", estrategia_a_sequencial), ("B", estrategia_b_igualitaria),
                              ("C", estrategia_c_proporcional)):
            m, c, a, mo = funcao(cls.modelo, demanda, dias, limite)
            cls.resultados[chave] = montar_resultado(cls.perfil, cls.modelo, m, c, a, mo)
        m, c, a, mo, _ = estrategia_d_otimizada(cls.modelo, demanda, dias, limite)
        cls.resultados["D"] = montar_resultado(cls.perfil, cls.modelo, m, c, a, mo)
        cls.tabela = executar_validacoes(cls.parametros, cls.perfil, cls.modelo, cls.resultados)

    def test_nenhuma_falha(self):
        falhas = self.tabela[self.tabela["Resultado"] == "FALHA"]
        self.assertTrue(falhas.empty, msg="\n" + falhas.to_string())

if __name__ == "__main__":
    unittest.main(verbosity=2)
