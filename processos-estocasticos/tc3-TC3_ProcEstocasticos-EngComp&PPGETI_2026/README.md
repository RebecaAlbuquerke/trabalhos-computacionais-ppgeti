# TC3 de Processos Estocásticos — `TC3_ProcEstocasticos-EngComp&PPGETI_2026`

**FAC, DEP e filtragem de um sinal periódico contaminado por ruído branco gaussiano**
Rebeca Albuquerque Cirilo — Matrícula 610806 — PPGETI/UFC

## Estrutura

```text
tc3-TC3_ProcEstocasticos-EngComp&PPGETI_2026/
├── paper/   tc3_processos_estocasticos_Rebeca_Albuquerque.pdf
├── code/    tc3_processos_estocasticos.ipynb
└── data/    tc3_x_sem_ruido.wav, tc3_x_com_ruido.wav, tc3_x_filtrado_media_movel_L5.wav,
             tc3_x_filtrado_media_movel_deslocada_L3.wav e resultados_tc3.json
```

## Como executar

* **Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RebecaAlbuquerke/trabalhos-computacionais-ppgeti/blob/main/processos-estocasticos/tc3-TC3_ProcEstocasticos-EngComp%26PPGETI_2026/code/tc3_processos_estocasticos.ipynb)
  Abra o notebook pelo botão acima e escolha *Runtime > Run all*.
* **Localmente:** abra `code/tc3_processos_estocasticos.ipynb` no Jupyter (Python 3.9+, numpy, scipy, matplotlib).

Nenhum arquivo precisa ser enviado: o sinal e o ruído são gerados pelo próprio notebook com semente fixa (`SEED = 42`).
As figuras e os áudios gerados vão para `./resultados/`.

## Configuração e principais resultados

Sinal x(t) = sin(10ωt)·sin(ωt), com F0 = 440 Hz, Fs = 10 kHz e T = 3 s, contaminado por ruído branco gaussiano de variância σ² = 0,01.

| Item | Resultado |
|---|---|
| Q1.1 — sinal no tempo | portadora de 4400 Hz dentro da envoltória ±\|sin ωt\| |
| Q1.2 — FAC | período estimado de 2,2727 ms (440,00 Hz); erro máximo em relação à teórica de 6,5×10⁻⁵ |
| Q1.3 e Q1.4 — DEP | duas raias, em 3960 Hz (9F0) e 4840 Hz (11F0), cada uma com potência 0,125 |
| Q2.1 — sinal ruidoso | SNR de entrada de 13,94 dB (teórica 13,98 dB) |
| Q2.3 — passa-baixa (MM centrada, L = 5) | SNR de 13,94 → 0,72 dB |
| Q2.3 — MM deslocada por (−1)ⁿ, L = 3 | SNR de 13,94 → 16,43 dB |
| Q2.4 — FAC e DEP do sinal ruidoso | FAC muda só no lag zero (0,250 → 0,260); DEP ganha piso de −57,1 dB/Hz, com as raias nas mesmas frequências |

**Áudios (Questões 2.2 e 2.3):** `tc3_x_sem_ruido.wav`, `tc3_x_com_ruido.wav`, `tc3_x_filtrado_media_movel_L5.wav` e `tc3_x_filtrado_media_movel_deslocada_L3.wav`. Todos usam o mesmo fator de escala (0,729), o que mantém o volume relativo entre eles.

## Uso de IA

Conforme a orientação do professor sobre o uso de IA nos TCs, informo abaixo a ferramenta utilizada e para quais fins.

**Ferramenta:** Claude (Anthropic), modelo Claude Opus 5.5.

**1. Formatação e correção do texto**
- Adequação do artigo ao template IEEE (IEEEtran).
- Auxílio e revisão da escrita do artigo.
- Revisão final do artigo, na qual a IA apontou os erros abaixo, que foram corrigidos:
  - **Q2.3 (contradição sobre a suavização exponencial):** o resumo, a seção de filtragem e a conclusão diziam que todos os filtros passa-baixa reduzem a SNR, mas a Tabela I mostrava a suavização exponencial com 13,96 dB (+0,01 dB). O texto passou a dizer que as médias móveis e a mediana reduzem a SNR, e que a exponencial só não piora porque o melhor α fica próximo de 1, praticamente sem filtrar.
  - **Q2.3 (α = 0,98 no limite da grade):** a grade de α tinha passo de 0,02, então 0,98 era o último valor antes de α = 1. Com uma grade mais fina, o melhor valor fica em α ≈ 0,99, com SNR de 13,99 dB (+0,05 dB). Isso foi acrescentado ao texto, e a conclusão não muda.
  - **Q2.4 (flutuação da FAC do sinal ruidoso):** o texto dizia que o desvio (9×10⁻⁵) e o máximo (3×10⁻⁴) de ΔR eram compatíveis com a flutuação esperada (≈ 4×10⁻⁴), mas eles são cerca de 4 vezes menores. Em 2000 realizações do ruído, o desvio fica em torno de 3,4×10⁻⁴, e a semente 42 está entre as 3% de menor flutuação. O texto passou a dizer que esta realização teve flutuação menor que o usual.
  - **Q2.3 (MM deslocada com L ≥ 5):** o texto dizia que o filtro "passa a cortar" a componente de 3960 Hz, mas com L = 5 ela é só atenuada (|H| = 0,62), e a SNR fica em 11,0 dB. A frase foi corrigida.
  - **Conclusão:** "previu todas as SNRs" foi trocado por "previu as SNRs dos filtros lineares de fase zero", já que a previsão pela Eq. (5) só foi comparada para a MM centrada e a deslocada.

**2. Equações, tabelas e figuras**
- Auxílio na criação das tabelas em LaTeX.
- Sugestão de usar as figuras em PDF (vetorial) em vez de PNG no artigo, o que melhorou a qualidade das imagens.

Obs: As figuras de resultados são gráficos gerados pelo próprio código do notebook e não se basearam em figuras de outros artigos.

**3. Bibliografia**
- Auxílio na organização das referências bibliográficas em LaTeX.

**4. Código**
- Melhoria visual do notebook e auxílio na organização das funções e do código.
- Inclusão de duas células de verificação no notebook (busca de α em grade mais fina e Monte Carlo da flutuação da FAC), para que os números citados na revisão saiam do próprio código.
