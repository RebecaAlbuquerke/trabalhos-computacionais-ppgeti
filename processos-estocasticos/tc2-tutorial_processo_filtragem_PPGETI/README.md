# TC2 de Processos Estocásticos — `tutorial_processo_filtragem_PPGETI`

**Filtragem passa-baixa de sinais de voz com ruído branco gaussiano: suavização exponencial e médias móveis**
Rebeca Albuquerque Cirilo — Matrícula 610806 — PPGETI/UFC

## Estrutura

```text
tc2-tutorial_processo_filtragem_PPGETI/
├── paper/   tc2_processos_estocasticos_Rebeca_Albuquerque.pdf
├── code/    tc2_filtragem.ipynb
└── data/    audio_original.ogg (gravação do WhatsApp), audio.wav (PCM 16 bits, 48 kHz, mono),
             resultados.json e audios_gerados/ (original, ruidoso e filtrados, para audição)
```

## Como executar

* **Google Colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RebecaAlbuquerke/trabalhos-computacionais-ppgeti/blob/main/processos-estocasticos/tc2-tutorial_processo_filtragem_PPGETI/code/tc2_filtragem.ipynb)
  Abra o notebook pelo botão acima e escolha *Runtime > Run all*.
* **Localmente:** abra `code/tc2_filtragem.ipynb` no Jupyter (Python 3.9+, numpy, scipy, matplotlib).

Nenhum arquivo precisa ser enviado: o áudio é carregado automaticamente, nesta ordem: arquivo local, URL raw do GitHub e, por último, uma cópia OGG embutida no próprio notebook (decodificada com `ffmpeg`). As três formas dão resultados idênticos. O ruído é gerado com semente fixa (`SEED = 42`).

## Configuração e principais resultados

Sinal de voz de 7,35 s (48 kHz, mono) com ruído branco gaussiano de variância σ² = 0,5, o que dá SNR de entrada de −13,96 dB. Os hiperparâmetros foram escolhidos pela SNR dos 2 s iniciais do sinal.

| Item | Resultado |
|---|---|
| T1 — sinal gravado | 7,354 s; 48 kHz; 16 bits (WAV); mono; potência média 0,0201 |
| T2 — sinal ruidoso | SNR de entrada −13,96 dB (σ² = 0,5) |
| T3 — suavização exponencial | α* = 0,0485; SNR 0,40 dB no sinal completo (ganho de 14,36 dB) |
| T4 — média móvel causal (impl. 1) | L* = 31; SNR −0,43 dB (ganho de 13,53 dB) |
| T4 — média móvel centrada (impl. 2) | L* = 49; SNR 2,31 dB (ganho de 16,27 dB), não causal |
| T5 — robustez (α* fixo) | SNR de saída de 0,32 dB (σ² = 0,5) a −1,90 dB (σ² = 1); reotimizar α recupera no máximo 0,93 dB |

Os valores da T5 são médias de 30 rodadas de Monte Carlo.

## Uso de IA

Conforme a orientação do professor sobre o uso de IA nos TCs, informo abaixo a ferramenta utilizada e para quais fins.

**Ferramenta:** Claude (Anthropic), modelo Claude Opus 5.5.

**1. Formatação e correção do texto**
- Adequação do artigo ao template IEEE (IEEEtran).
- Auxílio e revisão da escrita do artigo.

**2. Equações, tabelas e figuras**
- Auxílio na criação das tabelas em LaTeX.

Obs: As figuras de resultados são gráficos gerados pelo próprio código do notebook e não se basearam em figuras de outros artigos.

**3. Bibliografia**
- Auxílio na organização das referências bibliográficas em LaTeX.

**4. Código**
- Melhoria visual do notebook e auxílio na organização das funções e do código.