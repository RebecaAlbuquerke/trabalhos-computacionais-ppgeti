# %% [markdown]
# # TC1 de Processos Estocásticos — `TIP7100`
# **Simulação de processos AR(p) e estimação de parâmetros pelo método de Yule-Walker**
#
# Rebeca Albuquerque Cirilo — Matrícula 610806 — PPGETI/UFC
#
# Professor Dr. Guilherme de Alencar Barreto
#
# * Notebook 100% autocontido: todos os dados são **gerados** pelo próprio código
#   (não há upload manual). A semente `SEED` torna tudo reprodutível.
# * Ao rodar no Colab, figuras vão para `./figs` e dados para `./data`.
#   Dentro do repositório (pasta `code/`), vão para `../paper/figs` e `../data`.
#
# Tarefas: T1 geração · T2 média/variância · T3 FAC · T4 histograma/normalidade ·
# T5 Yule-Walker · T6 resíduos · T7 detecção de anomalias.

# %%
# ---------------------------------------------------------------
# 0. Configuração do ambiente
# ---------------------------------------------------------------
import sys, subprocess, json
from pathlib import Path

try:
    import statsmodels  # noqa: F401
except ImportError:  # instala apenas se faltar (Colab já traz statsmodels)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "statsmodels"], check=True)

import numpy as np
from scipy import signal, stats, linalg
import matplotlib
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import yule_walker
from statsmodels.stats.diagnostic import acorr_ljungbox

np.set_printoptions(precision=4, suppress=True)

# Pastas de saída (repositório x execução isolada)
BASE = Path.cwd()
if BASE.name == "code" and (BASE.parent / "paper").is_dir():
    FIG_DIR, DATA_DIR = BASE.parent / "paper" / "figs", BASE.parent / "data"
else:
    FIG_DIR, DATA_DIR = BASE / "figs", BASE / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Estilo das figuras: largura de coluna IEEE (3,5 in), traços finos, grade discreta
C_AZUL, C_LARANJA, C_VERDE, C_CINZA, C_VERMELHO = "#257de0", "#f47230", "#00b894", "#666666", "#dc3c3d"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.0,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 110,
})
COL1, COL2 = 3.5, 7.16  # larguras (in) de 1 e 2 colunas no IEEEtran

def salva(fig, nome):
    fig.savefig(FIG_DIR / f"{nome}.pdf")
    fig.savefig(FIG_DIR / f"{nome}.png")

# %%
# ---------------------------------------------------------------
# 1. Parâmetros experimentais (iguais ao exemplo do slide 53 de "Estimação")
# ---------------------------------------------------------------
SEED = 2026                       # semente global (documentada)
A_TRUE = np.array([0.3, 0.6])     # a1, a2
S2_NU = 0.15                      # variância do ruído branco gaussiano nu(t)
N = 10_000                        # tamanho da realização (N > 1000)
P = 2                             # ordem do modelo
N_WARMUP = N                      # transitório descartado (gera 2N, descarta N)
TAU_MAX = 50                      # lag máximo da FAC
K_LIMIAR = 3.0                    # limiar de detecção: |e(t)| > K * sigma_e
N_OUT = 100                       # número de outliers na realização de teste
FATOR_OUT = 5.0                   # magnitude mínima: 5 x desvio-padrão amostral
M_MC_EST = 500                    # rodadas de Monte Carlo (estimadores)
M_MC_DET = 100                    # rodadas de Monte Carlo (detecção)

rng = np.random.default_rng(SEED)                 # fluxo principal (T1..T7)
rng_mc_est = np.random.default_rng([SEED, 1])     # fluxo independente p/ MC dos estimadores
rng_mc_det = np.random.default_rng([SEED, 2])     # fluxo independente p/ MC da detecção

# %%
# ---------------------------------------------------------------
# 2. Funções (porte das rotinas MATLAB/Octave)
# ---------------------------------------------------------------
def raizes_polinomio_caracteristico(a):
    """Raízes de Phi(B) = 1 - a1 B - ... - ap B^p (np.roots usa grau decrescente)."""
    a = np.asarray(a, float)
    return np.roots(np.r_[-a[::-1], 1.0])

def eh_estacionario_ar2(a):
    a1, a2 = a
    return (abs(a1) < 1 - a2) and (abs(a2) < 1)

def fac_teorica_ar2(a, s2, taumax):
    """FCAC teórica do AR(2) via equação de Yule-Walker e variância do processo."""
    a1, a2 = a
    rho = np.zeros(taumax + 1)
    rho[0], rho[1] = 1.0, a1 / (1 - a2)
    for t in range(2, taumax + 1):
        rho[t] = a1 * rho[t - 1] + a2 * rho[t - 2]
    var_x = s2 / (1 - a1 * rho[1] - a2 * rho[2])
    return rho, var_x

def gera_ar(a, s2, n, rng, n_warmup=None):
    """Realização de um AR(p) via filtro IIR 1/Phi(z) (equivale a filter(1,[1 -a],nu) do MATLAB).
    Gera n + n_warmup amostras e descarta o transitório inicial (slide 53)."""
    n_warmup = n if n_warmup is None else n_warmup
    nu = np.sqrt(s2) * rng.standard_normal(n + n_warmup)
    x = signal.lfilter([1.0], np.r_[1.0, -np.asarray(a, float)], nu)
    return x[n_warmup:], nu[n_warmup:]

def fac(x, taumax, normalizada=True, viesada=True):
    """FAC amostral vetorizada (Eqs. 36/38 dos slides de Estimação).
    viesada=True  -> soma / N            ;  viesada=False -> soma / (N - tau)
    normalizada   -> divide por x'x/N (r(0) = 1 no caso viesado: Eq. 38; Eq. 41 no não viesado)"""
    x = np.asarray(x, float)
    n = len(x)
    taus = np.arange(taumax + 1)
    somas = np.array([x[: n - t] @ x[t:] for t in taus])
    R = somas / (n if viesada else (n - taus))
    if normalizada:
        R = R / (x @ x / n)
    return R

def yule_walker_fac(r, p):
    """Resolve R a = r (Eq. 33): R Toeplitz com r(0..p-1), vetor r(1..p)."""
    R = linalg.toeplitz(r[:p])
    rv = r[1 : p + 1]
    return np.linalg.solve(R, rv), R, rv

def matriz_regressores(x, p):
    """Linhas [x(t-1) ... x(t-p)] para t = p..N-1 (índices 0-based)."""
    n = len(x)
    return np.column_stack([x[p - j - 1 : n - j - 1] for j in range(p)])

def preditor_ar(x, a):
    """Predição um passo à frente x_hat(t) = sum a_j x(t-j) e resíduo e(t), t = p..N-1."""
    p = len(a)
    xhat = matriz_regressores(x, p) @ a
    return xhat, x[p:] - xhat

def ols_ar(x, p):
    X = matriz_regressores(x, p)
    return np.linalg.lstsq(X, x[p:], rcond=None)[0]

# %% [markdown]
# ### Validação do porte (Python x rotinas MATLAB)
# Compara a geração por `lfilter` com o laço explícito do slide 53 e a FAC vetorizada
# com os laços literais de `myfac1.m` e `myfac3.m`.

# %%
def myfac1_literal(y, TAU):          # porte linha a linha de myfac1.m
    n = len(y); out = np.zeros(TAU + 1)
    for tau in range(TAU + 1):
        soma = 0.0
        for t in range(n - tau):
            soma += y[t] * y[t + tau]
        out[tau] = soma / (n - tau)
    return out

def myfac3_literal(y, TAU):          # myfac3.m: myfac2 / var(y) (var do Octave: N-1, sem média)
    return myfac1_literal(y, TAU) / np.var(y, ddof=1)

_rng_val = np.random.default_rng(0)
_nu = np.sqrt(S2_NU) * _rng_val.standard_normal(3000)
_x_loop = np.zeros_like(_nu)
for n_ in range(len(_nu)):           # laço do slide 53 (condição inicial nula)
    _x_loop[n_] = _nu[n_] + sum(A_TRUE[j] * _x_loop[n_ - j - 1] for j in range(P) if n_ - j - 1 >= 0)
_x_filt = signal.lfilter([1.0], np.r_[1.0, -A_TRUE], _nu)
print("max |laço - lfilter|           =", np.max(np.abs(_x_loop - _x_filt)))
print("max |myfac1 - fac vetorizada|  =", np.max(np.abs(myfac1_literal(_x_filt, 20) - fac(_x_filt, 20, normalizada=False, viesada=False))))
print("max |myfac3 - fac(N-tau)/var|  =", np.max(np.abs(myfac3_literal(_x_filt, 20) - fac(_x_filt, 20, False, False) / np.var(_x_filt, ddof=1))))

# %% [markdown]
# ## Tarefa 1 — Geração de uma realização AR(2)

# %%
raizes = raizes_polinomio_caracteristico(A_TRUE)
rho_teo, var_x_teo = fac_teorica_ar2(A_TRUE, S2_NU, TAU_MAX)
print(f"a = {A_TRUE},  sigma_nu^2 = {S2_NU},  N = {N}")
print("Estacionário (|a1| < 1 - a2 e |a2| < 1)?", eh_estacionario_ar2(A_TRUE))
print("Raízes de Phi(B):", raizes, " |B| =", np.abs(raizes), " -> polos z = 1/B:", 1 / raizes)
print(f"Teoria: rho(1) = {rho_teo[1]:.4f}, rho(2) = {rho_teo[2]:.4f}, sigma_x^2 = {var_x_teo:.4f}")

x, nu = gera_ar(A_TRUE, S2_NU, N, rng, N_WARMUP)

fig, ax = plt.subplots(2, 1, figsize=(COL1, 3.3), gridspec_kw={"height_ratios": [1.3, 1]})
ax[0].plot(np.arange(1, 1001), x[:1000], color=C_AZUL, lw=0.7)
ax[0].set_xlabel("Instante de tempo $t$ (amostras)")
ax[0].set_ylabel("Amplitude $x(t)$")
ax[0].set_title("(a) Primeiras 1000 amostras (plot: aparência de sinal contínuo)")
ax[0].set_xlim(0, 1000)
t100 = np.arange(1, 101)
ml, sl, bl = ax[1].stem(t100, x[:100], basefmt=" ")
plt.setp(sl, color=C_AZUL, lw=0.7); plt.setp(ml, color=C_AZUL, ms=2.5)
ax[1].axhline(0, color=C_CINZA, lw=0.5)
ax[1].set_xlabel("Instante de tempo $t$ (amostras)")
ax[1].set_ylabel("Amplitude $x(t)$")
ax[1].set_title("(b) Primeiras 100 amostras (stem: sinal de tempo discreto)")
fig.tight_layout(); salva(fig, "fig1_realizacao"); plt.show()

# %% [markdown]
# ## Tarefa 2 — Média e variância amostrais

# %%
mu_hat = x.mean()
var_hat = x.var(ddof=1)
# Erro-padrão da média de um processo correlacionado: Var(x_barra) ~ S(0)/N,
# com variância de longo prazo S(0) = sigma_nu^2 / (1 - a1 - a2)^2  (soma das autocovariâncias)
lrv = S2_NU / (1 - A_TRUE.sum()) ** 2
ep_media = np.sqrt(lrv / N)
ep_media_iid = np.sqrt(var_x_teo / N)
N_eff = N * var_x_teo / lrv
print(f"Média amostral     mu_hat     = {mu_hat:.4f}   (teórica 0)")
print(f"Variância amostral sigma2_hat = {var_hat:.4f}   (teórica {var_x_teo:.4f}; erro rel. {100*(var_hat/var_x_teo-1):+.2f}%)")
print(f"Erro-padrão da média: correlacionado = {ep_media:.4f}  x  i.i.d. = {ep_media_iid:.4f}  (N_eff ~ {N_eff:.0f})")
print(f"|mu_hat| / EP = {abs(mu_hat)/ep_media:.2f}  (compatível com média nula se < 1.96)")

# %% [markdown]
# ## Tarefa 3 — FAC não normalizada e normalizada

# %%
Rx = fac(x, TAU_MAX, normalizada=False, viesada=True)        # denominador N (pedido no enunciado)
r_b = fac(x, TAU_MAX, normalizada=True, viesada=True)        # Eq. (38): r(0) = 1
r_ub = fac(x, TAU_MAX, normalizada=True, viesada=False)      # Eq. (41) ~ myfac3 do slide 55
taus = np.arange(TAU_MAX + 1)
print("Rx(0..5)  =", Rx[:6])
print("r_b(0..5) =", r_b[:6])
print("r_ub(0..5)=", r_ub[:6])
print("teórica   =", rho_teo[:6])
print(f"Diferença máx. |r_b - rho| (tau<=50) = {np.max(np.abs(r_b-rho_teo)):.4f};"
      f" |r_ub - rho| = {np.max(np.abs(r_ub-rho_teo)):.4f}")
tau_e = np.argmax(rho_teo < np.exp(-1))
print(f"Lag em que rho teórica cai abaixo de 1/e: {tau_e}")

fig, ax = plt.subplots(2, 1, figsize=(COL1, 3.4), sharex=True)
ml, sl, bl = ax[0].stem(taus, Rx, basefmt=" ")
plt.setp(sl, color=C_AZUL, lw=0.8); plt.setp(ml, color=C_AZUL, ms=2.5)
ax[0].axhline(0, color=C_CINZA, lw=0.5)
ax[0].set_ylabel(r"$\hat{R}_x(\tau)$")
ax[0].set_title("(a) FAC não normalizada (denominador $N$)")
ml, sl, bl = ax[1].stem(taus, r_b, basefmt=" ", label="Eq. (38), viesada")
plt.setp(sl, color=C_AZUL, lw=0.8); plt.setp(ml, color=C_AZUL, ms=2.5)
ax[1].plot(taus, r_ub, "s", mfc="none", mec=C_LARANJA, ms=3, mew=0.7, label="não viesada (Eq. 41)")
ax[1].plot(taus, rho_teo, "-", color=C_CINZA, lw=0.9, label=r"teórica $\rho(\tau)$")
ax[1].axhline(0, color=C_CINZA, lw=0.5)
ax[1].set_xlabel(r"Lag $\tau$ (amostras)")
ax[1].set_ylabel(r"$r(\tau)$")
ax[1].set_title("(b) FAC normalizada (FCAC)")
ax[1].legend(loc="upper right", frameon=False)
fig.tight_layout(); salva(fig, "fig2_fac"); plt.show()

# %% [markdown]
# ## Tarefa 4 — Histograma das amplitudes e normalidade

# %%
assim = stats.skew(x); curt = stats.kurtosis(x)   # curtose em excesso (0 p/ gaussiana)
k2, p_k2 = stats.normaltest(x)
jb, p_jb = stats.jarque_bera(x)
# Os testes supõem amostras i.i.d.; com N_eff ~ N_eff amostras independentes as estatísticas
# de assimetria/curtose têm variância maior. Teste repetido com subamostragem (1 a cada 50).
x_sub = x[::50]
k2s, p_k2s = stats.normaltest(x_sub)
print(f"Assimetria = {assim:.4f}, curtose em excesso = {curt:.4f}")
print(f"D'Agostino K2 = {k2:.3f} (p = {p_k2:.3f});  Jarque-Bera = {jb:.3f} (p = {p_jb:.3f})")
print(f"D'Agostino na subamostra (n={len(x_sub)}): K2 = {k2s:.3f} (p = {p_k2s:.3f})")

fig, ax = plt.subplots(1, 2, figsize=(COL1, 1.75))
ax[0].hist(x, bins=50, density=True, color=C_AZUL, alpha=0.55, edgecolor="white", lw=0.3)
g = np.linspace(x.min(), x.max(), 300)
ax[0].plot(g, stats.norm.pdf(g, mu_hat, np.sqrt(var_hat)), color=C_LARANJA, lw=1.1, label=r"$\mathcal{N}(\hat\mu,\hat\sigma_x^2)$")
ax[0].plot(g, stats.norm.pdf(g, 0, np.sqrt(var_x_teo)), "--", color=C_CINZA, lw=0.9, label=r"$\mathcal{N}(0,\sigma_x^2)$ teórica")
ax[0].set_xlabel("Amplitude $x(t)$"); ax[0].set_ylabel("Densidade")
ax[0].set_ylim(0, 0.9)
ax[0].set_title("(a) Histograma"); ax[0].legend(frameon=False, fontsize=5.5, loc="upper left")
(osm, osr), (sl_, ic_, _) = stats.probplot(x, dist="norm")
ax[1].plot(osm, osr, ".", color=C_AZUL, ms=1.2, rasterized=True)
ax[1].plot(osm, sl_ * osm + ic_, color=C_LARANJA, lw=0.9)
ax[1].set_xlabel("Quantis teóricos $\\mathcal{N}(0,1)$"); ax[1].set_ylabel("Quantis amostrais")
ax[1].set_title("(b) QQ-plot")
fig.tight_layout(); salva(fig, "fig3_histograma"); plt.show()

# %% [markdown]
# ## Tarefa 5 — Estimação por Yule-Walker

# %%
a_yw, Rmat, rvec = yule_walker_fac(r_b, P)                  # Eq. (38) -> R definida positiva
a_yw_ub, _, _ = yule_walker_fac(r_ub, P)                    # variante não viesada (slide 55)
import warnings
with warnings.catch_warnings():   # compatível com versões antigas e novas do statsmodels
    warnings.simplefilter("ignore", FutureWarning)
    a_sm, sig_sm = yule_walker(x, order=P, method="mle", demean=False)[:2]   # conferência
a_ols = ols_ar(x, P)
s2_nu_hat = Rx[0] * (1 - a_yw @ rvec)                       # sigma_nu^2 = R(0)(1 - a' r)
Gamma = linalg.toeplitz(Rx[:P])
ep_yw = np.sqrt(np.diag(s2_nu_hat * np.linalg.inv(Gamma) / N))   # Cov assintótica = sigma^2 Gamma^-1 / N
print("R =\n", Rmat, "\nr =", rvec)
print("a_YW (Eq. 38)          =", a_yw, " +- 1.96*EP =", 1.96 * ep_yw)
print("a_YW (não viesada)     =", a_yw_ub)
print("a_YW statsmodels (mle) =", a_sm, "  |dif| =", np.max(np.abs(a_sm - a_yw)))
print("a_OLS                  =", a_ols)
print(f"sigma_nu^2 estimada = {s2_nu_hat:.4f} (real {S2_NU});  statsmodels: {sig_sm**2:.4f}")
print("Erro relativo YW (%)  =", 100 * (a_yw - A_TRUE) / A_TRUE)
print("Raízes de Phi_hat(B)  =", raizes_polinomio_caracteristico(a_yw))
print("aryule (convenção de sinal do Octave) = [1", *(-a_yw), "]")

# %% [markdown]
# ### Monte Carlo: viés e dispersão dos estimadores (N = 1000 e N = 10000)

# %%
mc_est = {}
for n_mc in (1000, 10000):
    est = {"YW (38)": [], "YW (41)": [], "OLS": []}
    for _ in range(M_MC_EST):
        xm, _ = gera_ar(A_TRUE, S2_NU, n_mc, rng_mc_est)
        est["YW (38)"].append(yule_walker_fac(fac(xm, P), P)[0])
        est["YW (41)"].append(yule_walker_fac(fac(xm, P, viesada=False), P)[0])
        est["OLS"].append(ols_ar(xm, P))
    for k_, v in est.items():
        v = np.array(v)
        mc_est[(n_mc, k_)] = (v.mean(0), v.std(0, ddof=1))
print(f"{'N':>6} {'estimador':>9} | {'média a1':>8} {'dp a1':>7} | {'média a2':>8} {'dp a2':>7}")
for (n_mc, k_), (m, s) in mc_est.items():
    print(f"{n_mc:>6} {k_:>9} | {m[0]:8.4f} {s[0]:7.4f} | {m[1]:8.4f} {s[1]:7.4f}")
# dp assintótico teórico: sqrt(diag(sigma^2 Gamma^-1)/N), com Gamma = sigma_x^2 * Toeplitz(rho)
Gam_teo = var_x_teo * linalg.toeplitz(rho_teo[:P])
for n_mc in (1000, 10000):
    print(f"dp assintótico teórico (N={n_mc}):", np.sqrt(np.diag(S2_NU * np.linalg.inv(Gam_teo)) / n_mc))

# %% [markdown]
# ## Tarefa 6 — Análise dos resíduos (dados de treino)

# %%
xhat, e = preditor_ar(x, a_yw)                  # t = 3..N (índices 2..N-1)
sigma_e = e.std(ddof=1)
r_e = fac(e, TAU_MAX)
banda = 1.96 / np.sqrt(len(e))
frac_fora = np.mean(np.abs(r_e[1:]) > banda)
lb = acorr_ljungbox(e, lags=[10, 20], model_df=P, return_df=True)
k2e, p_k2e = stats.normaltest(e)
jbe, p_jbe = stats.jarque_bera(e)
R2 = 1 - e.var() / x[P:].var()
R2_teo = 1 - S2_NU / var_x_teo
corr_xxhat = np.corrcoef(x[P:], xhat)[0, 1]
print(f"Resíduos: média = {e.mean():.5f}, variância = {e.var(ddof=1):.4f} (sigma_nu^2 = {S2_NU}), sigma_e = {sigma_e:.4f}")
print(f"Assimetria = {stats.skew(e):.4f}, curtose excesso = {stats.kurtosis(e):.4f}")
print(f"D'Agostino p = {p_k2e:.3f};  Jarque-Bera p = {p_jbe:.3f}")
print(f"FAC dos resíduos: r_e(1) = {r_e[1]:.4f}, r_e(2) = {r_e[2]:.4f}, max|r_e(tau>=1)| = {np.max(np.abs(r_e[1:])):.4f}")
print(f"Banda 95% = +-{banda:.4f}; fração de lags 1..50 fora = {frac_fora:.3f} ({int(round(frac_fora*TAU_MAX))}/{TAU_MAX})")
print("Ljung-Box:\n", lb)
print(f"R^2 = {R2:.4f} (teórico 1 - sigma_nu^2/sigma_x^2 = {R2_teo:.4f}); corr(x, xhat) = {corr_xxhat:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.0))
ax[0].hist(e, bins=50, density=True, color=C_AZUL, alpha=0.55, edgecolor="white", lw=0.3)
ge = np.linspace(e.min(), e.max(), 300)
ax[0].plot(ge, stats.norm.pdf(ge, e.mean(), sigma_e), color=C_LARANJA, lw=1.1, label=r"$\mathcal{N}(\bar e,\hat\sigma_e^2)$")
ax[0].plot(ge, stats.norm.pdf(ge, 0, np.sqrt(S2_NU)), "--", color=C_CINZA, lw=0.9, label=r"$\mathcal{N}(0,\sigma_\nu^2)$")
ax[0].set_xlabel("Resíduo $e(t)$"); ax[0].set_ylabel("Densidade")
ax[0].set_ylim(0, 1.35)
ax[0].set_title("(a) Histograma dos resíduos"); ax[0].legend(frameon=False, fontsize=6, loc="upper left")
ml, sl, bl = ax[1].stem(taus[1:], r_e[1:], basefmt=" ")
plt.setp(sl, color=C_AZUL, lw=0.8); plt.setp(ml, color=C_AZUL, ms=2.5)
ax[1].axhspan(-banda, banda, color=C_LARANJA, alpha=0.18, lw=0, label=r"$\pm 1{,}96/\sqrt{N}$")
ax[1].axhline(0, color=C_CINZA, lw=0.5)
ax[1].set_xlabel(r"Lag $\tau$ (amostras)"); ax[1].set_ylabel(r"$r_e(\tau)$")
ax[1].set_title(r"(b) FAC dos resíduos ($\tau \geq 1$; $r_e(0)=1$)"); ax[1].legend(frameon=False, fontsize=6, loc="upper right")
ax[1].set_ylim(-0.05, 0.05)
ax[2].plot(x[P:], xhat, ".", color=C_AZUL, ms=1.0, alpha=0.35, rasterized=True)
lim = np.array([x.min(), x.max()])
ax[2].plot(lim, lim, color=C_LARANJA, lw=0.9, label=r"$\hat x = x$")
ax[2].set_xlabel("Valor medido $x(t)$"); ax[2].set_ylabel(r"Valor predito $\hat x(t)$")
ax[2].set_title(f"(c) Medido x predito ($R^2$ = {R2:.3f})"); ax[2].legend(frameon=False, fontsize=6, loc="upper left")
ax[2].set_aspect("equal", adjustable="box")
fig.tight_layout(); salva(fig, "fig4_residuos"); plt.show()

# %% [markdown]
# ## Tarefa 7 — Detecção de anomalias (ruído impulsivo) em dados de teste
# * Outliers: 100 posições sorteadas (t >= 3), valores gerados por `5*std(x)*randn`
#   **condicionados** a |valor| > 5·std (exigência do texto). Variante "literal": sem condicionamento.
# * Detector simples: alarme se |e(t)| > K·sigma_e (sigma_e dos resíduos de treino, K = 3).
# * Detector com substituição: ao detectar, troca x(t) por x̂(t) antes das próximas predições.

# %%
def insere_outliers(x, n_out, rng, p, modo="texto", fator=FATOR_OUT):
    xo = x.copy()
    sd = np.std(x, ddof=1)
    pos = np.sort(rng.choice(np.arange(p, len(x)), n_out, replace=False))
    vals = np.empty(n_out)
    for i in range(n_out):
        while True:
            v = fator * sd * rng.standard_normal()      # outlier = 5*std(x)*randn
            if modo == "literal" or abs(v) > fator * sd:
                break
        vals[i] = v
    xo[pos] = vals
    rot = np.zeros(len(x), bool); rot[pos] = True
    return xo, rot, sd

def detecta_simples(x, a, limiar):
    p = len(a)
    _, e_ = preditor_ar(x, a)
    flag = np.zeros(len(x), bool); flag[p:] = np.abs(e_) > limiar
    res = np.zeros(len(x)); res[p:] = e_
    return flag, res

def detecta_substituicao(x, a, limiar):
    p = len(a); xl = x.astype(float).copy()
    flag = np.zeros(len(x), bool); res = np.zeros(len(x))
    for t in range(p, len(x)):
        xh = a @ xl[t - p : t][::-1]
        res[t] = xl[t] - xh
        if abs(res[t]) > limiar:
            flag[t] = True; xl[t] = xh
    return flag, res

def metricas(flag, rot, p):
    f, y = flag[p:], rot[p:]
    TP = int(np.sum(f & y)); FP = int(np.sum(f & ~y)); FN = int(np.sum(~f & y)); TN = int(np.sum(~f & ~y))
    eco = np.zeros_like(rot)
    for k in range(1, p + 1):
        idx = np.flatnonzero(rot) + k; eco[idx[idx < len(rot)]] = True
    eco &= ~rot
    return dict(TP=TP, FP=FP, FN=FN, TN=TN,
                acuracia=(TP + TN) / len(y), deteccao=TP / (TP + FN),
                alarme_falso=FP / (FP + TN), precisao=TP / (TP + FP) if TP + FP else np.nan,
                FP_eco=int(np.sum(flag & eco)))

limiar = K_LIMIAR * sigma_e
x_teste_limpo, _ = gera_ar(A_TRUE, S2_NU, N, rng, N_WARMUP)
x_teste, rot, sd_teste = insere_outliers(x_teste_limpo, N_OUT, rng, P, modo="texto")
print(f"sigma_e (treino) = {sigma_e:.4f};  limiar = {K_LIMIAR}*sigma_e = {limiar:.4f};  std(x_teste) = {sd_teste:.4f}")
print(f"Magnitudes dos outliers: min = {np.min(np.abs(x_teste[rot])):.3f}, mediana = {np.median(np.abs(x_teste[rot])):.3f}")

# Linha de base: detector aplicado à realização de teste SEM outliers
fl0, _ = detecta_simples(x_teste_limpo, a_yw, limiar)
fpr0 = fl0[P:].mean()
print(f"Sem outliers: taxa de alarme falso = {fpr0:.4f} (teórica 2*Q(3) = {2*stats.norm.sf(K_LIMIAR):.4f})")

flag_s, res_s = detecta_simples(x_teste, a_yw, limiar)
flag_r, res_r = detecta_substituicao(x_teste, a_yw, limiar)
m_s, m_r = metricas(flag_s, rot, P), metricas(flag_r, rot, P)
for nome, m in (("Simples", m_s), ("Com substituição", m_r)):
    print(f"{nome:>17}: TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']} | acurácia={m['acuracia']:.4f} "
          f"detecção={m['deteccao']:.3f} alarme falso={m['alarme_falso']:.4f} precisão={m['precisao']:.3f} "
          f"| FP em t+1/t+2 de outlier = {m['FP_eco']}")

# Variante literal (sem condicionar |v| > 5 std), mesma realização limpa
rng_lit = np.random.default_rng([SEED, 3])
x_teste_lit, rot_lit, _ = insere_outliers(x_teste_limpo, N_OUT, rng_lit, P, modo="literal")
m_sl = metricas(detecta_simples(x_teste_lit, a_yw, limiar)[0], rot_lit, P)
m_rl = metricas(detecta_substituicao(x_teste_lit, a_yw, limiar)[0], rot_lit, P)
print(f"Literal / simples : detecção={m_sl['deteccao']:.3f} alarme falso={m_sl['alarme_falso']:.4f} precisão={m_sl['precisao']:.3f}")
print(f"Literal / substit.: detecção={m_rl['deteccao']:.3f} alarme falso={m_rl['alarme_falso']:.4f} precisão={m_rl['precisao']:.3f}")
print(f"Fração dos outliers literais com |v| < 5 std: {np.mean(np.abs(x_teste_lit[rot_lit]) < FATOR_OUT*sd_teste):.2f}")

# %%
# Curvas ROC (varredura de K) e Monte Carlo (K = 3)
K_grid = np.r_[np.linspace(0.5, 3, 11), np.linspace(3.5, 12, 18)]
roc = {}
for nome, (xt, rt) in {"texto": (x_teste, rot), "literal": (x_teste_lit, rot_lit)}.items():
    for det_nome, det in (("simples", detecta_simples), ("substituicao", detecta_substituicao)):
        pts = [metricas(det(xt, a_yw, k * sigma_e)[0], rt, P) for k in K_grid]
        roc[(nome, det_nome)] = (np.array([q["alarme_falso"] for q in pts]), np.array([q["deteccao"] for q in pts]))

mc_det = {}
for modo in ("texto", "literal"):
    acc = {"simples": [], "substituicao": []}
    for _ in range(M_MC_DET):
        xl_, _ = gera_ar(A_TRUE, S2_NU, N, rng_mc_det, N_WARMUP)
        xo_, ro_, _ = insere_outliers(xl_, N_OUT, rng_mc_det, P, modo=modo)
        acc["simples"].append(metricas(detecta_simples(xo_, a_yw, limiar)[0], ro_, P))
        acc["substituicao"].append(metricas(detecta_substituicao(xo_, a_yw, limiar)[0], ro_, P))
    for det_nome, lst in acc.items():
        mc_det[(modo, det_nome)] = {k: (np.mean([q[k] for q in lst]), np.std([q[k] for q in lst], ddof=1))
                                    for k in ("acuracia", "deteccao", "alarme_falso", "precisao", "FP_eco")}
print(f"Monte Carlo ({M_MC_DET} rodadas, K = {K_LIMIAR}): média ± dp")
for (modo, det_nome), d in mc_det.items():
    print(f"{modo:>8}/{det_nome:<12} acurácia={d['acuracia'][0]:.4f}±{d['acuracia'][1]:.4f} "
          f"detecção={d['deteccao'][0]:.3f}±{d['deteccao'][1]:.3f} alarme falso={d['alarme_falso'][0]:.4f}±{d['alarme_falso'][1]:.4f} "
          f"precisão={d['precisao'][0]:.3f}±{d['precisao'][1]:.3f} FP_eco={d['FP_eco'][0]:.1f}")

# %%
# Figura da Tarefa 7
i0 = np.flatnonzero(rot)[np.argmax(np.flatnonzero(rot) > 300)] - 40   # janela com outliers
jan = np.arange(i0, i0 + 160)
fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.7), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
ax[0].plot(jan + 1, x_teste[jan], color=C_AZUL, lw=0.7, label="$x(t)$ com outliers")
ax[0].plot(jan + 1, x_teste_limpo[jan], color=C_CINZA, lw=0.6, alpha=0.7, label="$x(t)$ original")
oj = jan[rot[jan]]
ax[0].plot(oj + 1, x_teste[oj], "o", mfc="none", mec=C_VERMELHO, ms=4, mew=0.8, label="outlier inserido")
ax[0].set_xlabel("Instante de tempo $t$"); ax[0].set_ylabel("Amplitude")
ax[0].set_title("(a) Trecho da realização de teste"); ax[0].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
ax[1].plot(jan + 1, res_s[jan], color=C_AZUL, lw=0.7, label="$e(t)$ (detector simples)")
ax[1].axhline(limiar, color=C_LARANJA, lw=0.8, ls="--", label=r"$\pm 3\hat\sigma_e$")
ax[1].axhline(-limiar, color=C_LARANJA, lw=0.8, ls="--")
fp_j = jan[flag_s[jan] & ~rot[jan]]
ax[1].plot(oj + 1, res_s[oj], "o", mfc="none", mec=C_VERMELHO, ms=4, mew=0.8, label="alarme correto")
ax[1].plot(fp_j + 1, res_s[fp_j], "x", color=C_CINZA, ms=4, mew=0.9, label="alarme falso (eco)")
ax[1].set_xlabel("Instante de tempo $t$"); ax[1].set_ylabel("Resíduo de predição")
ax[1].set_title("(b) Resíduo e limiar de detecção"); ax[1].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
for (modo, det_nome), cor, ls in ((("texto", "simples"), C_AZUL, "-"), (("texto", "substituicao"), C_LARANJA, "-"),
                                   (("literal", "simples"), C_AZUL, ":"), (("literal", "substituicao"), C_LARANJA, ":")):
    fpr_, tpr_ = roc[(modo, det_nome)]
    lab = f"{'simples' if det_nome=='simples' else 'c/ substituição'} ({modo})"
    ok = fpr_ > 0   # pontos com FPR = 0 não aparecem em escala log
    ax[2].plot(fpr_[ok], tpr_[ok], ls=ls, color=cor, lw=1.0, label=lab)
    k3 = np.argmin(np.abs(K_grid - 3))
    ax[2].plot(fpr_[k3], tpr_[k3], "o", color=cor, ms=3)
ax[2].set_xscale("log"); ax[2].set_xlim(1e-4, 1)
ax[2].set_xlabel("Taxa de alarme falso (log)"); ax[2].set_ylabel("Taxa de detecção")
ax[2].set_title("(c) Curvas ROC (varredura de $K$)"); ax[2].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.45, -0.42), ncol=1)
fig.tight_layout(); salva(fig, "fig5_deteccao"); plt.show()

# %%
# ---------------------------------------------------------------
# Exporta dados e resultados (reprodutibilidade)
# ---------------------------------------------------------------
np.savetxt(DATA_DIR / "x_treino.csv", np.c_[np.arange(1, N + 1), x], delimiter=",",
           header="t,x", comments="", fmt=["%d", "%.10f"])
np.savetxt(DATA_DIR / "x_teste.csv", np.c_[np.arange(1, N + 1), x_teste_limpo, x_teste, rot.astype(int)],
           delimiter=",", header="t,x_limpo,x_com_outliers,rotulo_outlier", comments="", fmt=["%d", "%.10f", "%.10f", "%d"])
resultados = {
    "parametros": dict(seed=SEED, a=A_TRUE.tolist(), s2_nu=S2_NU, N=N, tau_max=TAU_MAX, K=K_LIMIAR),
    "teoria": dict(rho1=rho_teo[1], rho2=rho_teo[2], var_x=var_x_teo, raizes=np.abs(raizes).tolist()),
    "T2": dict(media=mu_hat, variancia=var_hat, ep_media=ep_media),
    "T3": dict(r_b=r_b[:6].tolist(), r_ub=r_ub[:6].tolist(), Rx=Rx[:6].tolist()),
    "T4": dict(assimetria=assim, curtose=curt, p_dagostino=p_k2, p_jb=p_jb),
    "T5": dict(a_yw=a_yw.tolist(), a_yw_ub=a_yw_ub.tolist(), a_ols=a_ols.tolist(), ic95=(1.96 * ep_yw).tolist(),
               s2_nu_hat=s2_nu_hat,
               mc={f"{k[0]}|{k[1]}": dict(media=v[0].tolist(), dp=v[1].tolist()) for k, v in mc_est.items()}),
    "T6": dict(var_e=e.var(ddof=1), r_e1=r_e[1], frac_fora=frac_fora, lb_p=lb["lb_pvalue"].tolist(),
               p_dagostino=p_k2e, R2=R2),
    "T7": dict(limiar=limiar, simples=m_s, substituicao=m_r, literal_simples=m_sl, literal_substituicao=m_rl,
               fpr_sem_outlier=fpr0,
               mc={f"{k[0]}|{k[1]}": {m: list(v) for m, v in d.items()} for k, d in mc_det.items()}),
}
with open(DATA_DIR / "resultados.json", "w") as f:
    json.dump(resultados, f, indent=2, default=float)
print("Arquivos salvos em:", DATA_DIR.resolve(), "e", FIG_DIR.resolve())
