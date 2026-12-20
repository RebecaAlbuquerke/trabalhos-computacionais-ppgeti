# TC1 de Processos Estocásticos — `tutorial_processo_ARp`

**Simulação de processos AR(2), estimação pelo método de Yule-Walker e detecção de ruído impulsivo**
Rebeca Albuquerque Cirilo — Matrícula 610806 — PPGETI/UFC

## Estrutura

```text
tc1-tutorial_processo_ARp/
├── paper/   tc1_processos_estocasticos_Rebeca_Albuquerque.pdf
├── code/    tc1_processo_ARp.ipynb
└── data/    x_treino.csv, x_teste.csv, resultados.json (gerados pelo notebook)
```

## Como executar
* **Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RebecaAlbuquerke/trabalhos-computacionais-ppgeti/blob/main/processos-estocasticos/tc1-tutorial_processo_ARp/code/tc1_processo_ARp.ipynb)
  Abra o notebook pelo botão acima e escolha *Runtime > Run all*.
* **Localmente:** `cd code && python tc1_processo_ARp.py` (Python 3.9+, numpy, scipy, matplotlib, statsmodels).

Nenhum arquivo precisa ser enviado: todos os dados são gerados pelo código com semente fixa (`SEED = 2026`).
Ao rodar dentro de `code/`, as figuras vão para `paper/figs/` e os dados para `data/`.
Em qualquer outra pasta (por exemplo, no Colab), elas vão para `./figs` e `./data`.
O tempo de execução é de cerca de 10 s.

## Configuração e principais resultados

AR(2) com a1 = 0,3, a2 = 0,6, σ²ν = 0,15 e N = 10 000 (exemplo do slide 53 de *Estimação de Parâmetros*).

| Item | Resultado |
|---|---|
| T2 — média e variância amostrais | 0,0119 e 0,5278 (teórica 0,5357) |
| T3 — r(1), r(2) | 0,742 e 0,821 (teóricos 0,750 e 0,825) |
| T4 — normalidade (D'Agostino) | p = 0,35 (não rejeita) |
| T5 — Yule-Walker â1, â2 | 0,2955 e 0,6019 (IC 95% ±0,016) |
| T6 — resíduos | variância 0,1512; Ljung-Box p = 0,34; R² = 0,714 |
| T7 — detector simples (K = 3) | detecção 99,9%; alarme falso 2,0%; precisão 33,5% |
| T7 — detector com substituição | detecção 100%; alarme falso 0,34%; precisão 75,1% |

Os valores da T7 são médias de 100 rodadas de Monte Carlo.

## Uso de IA

Conforme a orientação do professor sobre o uso de IA nos TCs, informo abaixo a ferramenta utilizada e para quais fins.

**Ferramenta:** Claude (Anthropic), modelo Claude Opus 5.5.

**1. Formatação e correção do texto**
- Adequação do artigo ao template IEEE (IEEEtran).
- Auxílio e revisão da escrita do artigo.
- Revisão final do artigo, na qual a IA apontou os erros abaixo, que foram corrigidos:
  - **T5 (erro conceitual):** o texto dizia que o fator (1 − τ/N) da Eq. (38) "puxa os coeficientes para zero". Isso não vale para â₁, que fica acima do valor real (0,3033 contra 0,3). O que diminui é a soma â₁ + â₂ (0,896 contra 0,9), o que aproxima o polo dominante da origem. A frase foi reescrita.
  - **T7 (curva ROC):** o texto dizia que o detector com substituição só detecta todos os impulsos a partir de uma taxa de alarme falso de cerca de 3×10⁻³. Pela figura, ele continua detectando 100% até cerca de 10⁻⁴ (K ≈ 4), enquanto o detector simples nunca fica abaixo de cerca de 10⁻², porque os ecos crescem junto com o impulso. Foi acrescentado que, com substituição, K = 4 seria um ponto de operação melhor que K = 3.
  - **T7 (variante literal):** a variância de e(t) no instante do impulso tinha sido calculada com o σₓ teórico (13,8), mas os impulsos usam o desvio-padrão do teste (0,7035). O valor correto é 12,8, o que dá probabilidade de detecção de 0,744 em vez de 0,753. A conclusão não muda, pois continua próxima dos 0,750 medidos.
  - **Conclusão:** "erro abaixo de 1,5%" passou para "no máximo 1,5%", já que o erro de â₁ é de 1,51%.
  - **T7 (taxa de falsos positivos):** o enunciado pede essa taxa separada da taxa de alarme falso, e o artigo só trazia a precisão. Foi acrescentado que a fração de alarmes falsos é o complemento da precisão: 66,5% no detector simples e 24,9% no detector com substituição.

**2. Equações, tabelas e figuras**
- Auxílio na criação das tabelas em LaTeX.
- Sugestão de usar as figuras em PDF (vetorial) em vez de PNG no artigo, o que melhorou a qualidade das imagens.

Obs: As figuras de resultados são gráficos gerados pelo próprio código do notebook e não se basearam em figuras de outros artigos.

**3. Bibliografia**
- Auxílio na organização das referências bibliográficas em LaTeX.

**4. Código**
- Melhoria visual do notebook e auxílio na organização das funções e do código.