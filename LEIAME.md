# Otimização Energética e Despacho de uma Central de Água Gelada (CAG)
Física Geral II — UNIFESSPA — Engenharia da Computação

## Estrutura do projeto
```
Trabalho_Fisica_Geral_II/
├── main.py            coordena tudo: cria resultados/, roda os módulos, salva e verifica os arquivos
├── dados.py           leitura e validação da planilha (sem corrigir dados)
├── modelo.py          COP, PLR e potência elétrica dos chillers
├── estrategias.py     estratégias A, B, C + controle de partidas + montagem das tabelas horárias
├── otimizacao.py      estratégia D: Nelder-Mead (Anexo I) + enumeração + programação dinâmica diária
├── analise.py         indicadores, horas comuns, regressão OLS (linha de base), sensibilidade
├── graficos.py        gráficos (Matplotlib)
├── testes.py          validações/testes automáticos
├── requirements.txt
├── Dados_CAG_8760h_Completo.xlsx   (somente leitura; nunca é modificada)
└── resultados/        criada automaticamente na raiz do projeto
```

## Como executar no PyCharm
1. Abra a pasta do projeto (File > Open) e configure um interpretador Python 3.10+ (de preferência uma venv).
2. Instale as dependências: terminal do PyCharm -> `pip install -r requirements.txt`.
3. Clique com o botão direito em `main.py` > Run 'main'. Leva cerca de 1 minuto.
4. Os resultados aparecem em `resultados/` (clique com o botão direito na pasta do projeto > Reload from Disk, se necessário).
5. Testes isolados (opcional): `python testes.py` (~25 s).

O programa devolve código de saída 0 somente se: todos os arquivos previstos foram gravados em `resultados/`,
os testes automáticos não tiveram falhas e a planilha original continua idêntica (SHA-256 conferido).

## Regras de saída
* Pasta `resultados/` criada com `os.makedirs(..., exist_ok=True)`; todos os caminhos partem de `__file__`.
* A cada execução, arquivos de execuções anteriores são movidos para `resultados/_anteriores/AAAAMMDD_HHMMSS/`.
* CSV: separador `;`, decimal `,`, UTF-8 com BOM (abre direto no Excel em português).
* Nomes padronizados: `horario_estrategia_*`, `tabela_NN_*`, `regressao_NN_*`, `sensibilidade_NN_*`,
  `validacao_NN_*`, `grafico_NN_*`, `relatorio_resultados.xlsx`, `resumo_execucao.txt`, `manifesto_arquivos.csv`.
* `manifesto_arquivos.csv` lista cada arquivo gerado, com tamanho e status conferido no disco.
