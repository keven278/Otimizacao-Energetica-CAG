"""
modelo.py — Modelo termodinâmico dos chillers (COP, PLR e potência elétrica).
Equações utilizadas (fornecidas pelo professor):

    PLR_i   = Q_i / C_i                      (fator de carga parcial; C_i = capacidade nominal em kWt)
    COP_i   = a_i * PLR_i^2 + b_i * PLR_i + c_i
    P_i     = Q_i / COP_i                    (potência elétrica em kWe)
Por que P = Q / COP?
    O COP é a razão entre o calor retirado no evaporador (Q, kWt) e a potência elétrica
    consumida pelo compressor e auxiliares (P, kWe): COP = Q / P. Isolando P obtém-se a
    equação acima. Quanto maior o COP, menos eletricidade é necessária para retirar o mesmo calor.
Como a curva COP(PLR) é um polinômio de grau 2 com a < 0 (parábola voltada para baixo), cada
chiller possui um PLR ótimo, em -b/(2a), onde o COP é máximo. A estratégia otimizada explora
exatamente isso: distribuir a carga para que cada máquina trabalhe o mais perto possível da sua
faixa de maior rendimento.
Convenção de unidades: potência em kWe; carga térmica em kWt; energia em kWh (como o passo de
tempo é de 1 hora, kWh = kW x 1 h).
"""

from __future__ import annotations
import numpy as np
from dados import ParametrosCAG
class ModeloCAG:
    """Calcula COP e potência elétrica dos três chillers.
    Parâmetros
    parametros : ParametrosCAG
        Dados lidos da planilha (capacidades, coeficientes, limites).
    fator_cop : sequência de 3 floats, opcional
        Multiplicador aplicado ao COP calculado de cada chiller. O padrão é (1, 1, 1), isto é,
        a curva original do professor. Para o Cenário B da análise de sensibilidade (degradação
        de 10% no COP do Chiller 1) usa-se (0.9, 1, 1). Os coeficientes da curva NÃO são
        alterados: só o valor calculado do COP é reduzido, como pede o enunciado.
    """
    def __init__(self, parametros: ParametrosCAG, fator_cop=(1.0, 1.0, 1.0)):
        self.parametros = parametros
        self.n = parametros.numero_chillers
        self.plr_min = parametros.plr_minimo
        self.plr_max = parametros.plr_maximo
        self.cap = [float(x) for x in parametros.capacidade_kwt]
        self.a = [float(x) for x in parametros.coef_a]
        self.b = [float(x) for x in parametros.coef_b]
        self.c = [float(x) for x in parametros.coef_c]
        self.fator_cop = [float(x) for x in fator_cop]

    # Versões ESCALARES (floats puros do Python): usadas dentro do otimizador, onde a função
    # objetivo é chamada milhares de vezes por hora simulada. Evitam o custo do NumPy.
    def cop(self, indice: int, plr: float) -> float:
        """COP do chiller ``indice`` (0, 1 ou 2) para um dado PLR (escalar)."""
        return (self.a[indice] * plr * plr + self.b[indice] * plr + self.c[indice]) * self.fator_cop[indice]

    def potencia(self, indice: int, carga_kwt: float) -> float:
        """Potência elétrica (kWe) do chiller ``indice`` para uma carga térmica ``carga_kwt``.

        Se a carga é zero (equipamento desligado) a potência é exatamente zero.
        """
        if carga_kwt <= 0.0:
            return 0.0
        plr = carga_kwt / self.cap[indice]
        return carga_kwt / self.cop(indice, plr)

    def potencia_total(self, cargas) -> float:
        """Soma P1 + P2 + P3 para uma tripla de cargas térmicas (kWt)."""
        return sum(self.potencia(i, cargas[i]) for i in range(self.n))

    # Versão VETORIZADA (NumPy): usada para calcular as séries horárias completas.
    def calcular_series(self, cargas: np.ndarray):
        """Calcula PLR, COP e potência para uma matriz de cargas (N horas x 3 chillers).
        Entrada : ``cargas`` com shape (N, 3), em kWt. Zero = equipamento desligado.
        Saída   : tupla (plr, cop, potencia), cada uma com shape (N, 3).
                  Para equipamentos desligados, PLR e COP valem NaN (não se aplicam) e a
                  potência vale 0.
        """
        cargas = np.asarray(cargas, dtype=float)
        capacidades = np.array(self.cap)
        a, b, c = np.array(self.a), np.array(self.b), np.array(self.c)
        fator = np.array(self.fator_cop)

        ligado = cargas > 0.0
        plr = np.where(ligado, cargas / capacidades, np.nan)
        cop = (a * plr ** 2 + b * plr + c) * fator
        potencia = np.where(ligado, cargas / np.where(ligado, cop, 1.0), 0.0)
        return plr, cop, potencia

    def curva_cop(self, indice: int, plr: np.ndarray) -> np.ndarray:
        """COP vetorizado em função do PLR (usado nos gráficos)."""
        plr = np.asarray(plr, dtype=float)
        return (self.a[indice] * plr ** 2 + self.b[indice] * plr + self.c[indice]) * self.fator_cop[indice]

    def plr_otimo(self, indice: int) -> float:
        """PLR em que o COP é máximo: derivada nula -> PLR* = -b / (2a)."""
        return -self.b[indice] / (2.0 * self.a[indice])
